"""Katman 4 — Katmanlı (Tier-Based) Risk-Ağırlıklı Arama-Kurtarma Rota Planlama ve Görselleştirme Ajanı.

Algoritma (Katmanlı Karar Destek Kuralları):
1. Seçilen binaları risk/öncelik katmanlarına ayırır:
   - Katman 1 (Acil Müdahale / Öncelikli): P_i >= intervention_threshold (varsayılan 0.70)
   - Katman 2 (Orta Riskli / İkincil Kontrol): medium_threshold <= P_i < intervention_threshold
     (yalnızca `include_medium=True` ise dahil edilir)
   - Katman 3 (Hasarsız / Düşük Riskli): P_i < medium_threshold
     (yalnızca `include_low=True` ise dahil edilir)
2. Rota optimizasyonunu tek karışık havuz yerine **katman sırasına göre ardışık** çalıştırır:
   - Önce başlangıç üssünden (depot) Katman 1 hedefleri arasında
     C(i, j) = d_ij / (R_j + ε) maliyetli Risk-Ağırlıklı En Yakın Komşu + 2-opt uygular.
   - 2-opt iyileştirmesi yalnızca katman içi geçişleri optimize eder; katman sınırını bozmaz.
   - Katman 2 seçiliyse Katman 1'in bittiği son noktadan başlar; Katman 3 seçiliyse
     bir önceki katmanın bittiği son noktadan devam eder.
   - `return_to_depot=True` ise en son aktif katman tamamlandıktan sonra başlangıç üssüne
     dönüş segmenti eklenir.
3. Çıktılar:
   - `data/outputs/rescue_route.json`: Katman (`tier`) bilgili sıralı duraklar ve metrikler
   - `data/outputs/route_map.png`: Katman renkli rota haritası görselleştirmesi
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

EPSILON: float = 1e-6
EARTH_RADIUS_KM: float = 6371.0088

TIER_LABELS_TR: Dict[int, str] = {
    1: "Katman 1 — Acil Müdahale (Öncelikli)",
    2: "Katman 2 — Orta Riskli (İkincil Kontrol)",
    3: "Katman 3 — Hasarsız / Düşük Riskli",
}

TIER_COLORS: Dict[int, str] = {
    1: "#e53935",
    2: "#fb8c00",
    3: "#22c55e",
}


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """İki 2B nokta arasındaki Öklid mesafesini hesaplar."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def haversine_distance_km(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """İki (lat, lon) noktası arasındaki Haversine mesafesini km cinsinden hesaplar."""
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def compute_distance(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    coord_mode: str = "euclidean",
) -> float:
    """Seçilen koordinat moduna göre iki nokta arasındaki mesafeyi döndürür."""
    if coord_mode == "haversine":
        return haversine_distance_km(p1, p2)
    return euclidean_distance(p1, p2)


def build_distance_matrix(
    points: Sequence[Tuple[float, float]],
    coord_mode: str = "euclidean",
) -> np.ndarray:
    """Tüm düğüm çiftleri için simetrik mesafe matrisi oluşturur (indeks 0 = başlangıç noktası)."""
    n = len(points)
    matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = compute_distance(points[i], points[j], coord_mode=coord_mode)
            matrix[i, j] = d
            matrix[j, i] = d
    return matrix


def tour_distance(
    route_indices: Sequence[int],
    dist_matrix: np.ndarray,
    return_to_depot: bool = False,
) -> float:
    """Verilen düğüm sırasının toplam mesafesini hesaplar."""
    if len(route_indices) < 2:
        return 0.0
    total = sum(
        float(dist_matrix[route_indices[k], route_indices[k + 1]])
        for k in range(len(route_indices) - 1)
    )
    if return_to_depot and len(route_indices) > 1:
        total += float(dist_matrix[route_indices[-1], route_indices[0]])
    return total


def risk_weighted_nearest_neighbor(
    dist_matrix: np.ndarray,
    risks: Sequence[float],
    epsilon: float = EPSILON,
) -> List[int]:
    """Maliyet fonksiyonu C(i, j) = d_ij / (R_j + ε) ile başlangıç rotası oluşturur.

    İndeks 0 başlangıç noktası (depot veya önceki katmanın son durağı),
    1..n-1 ise bu katmandaki hedef bina düğümleridir.
    """
    n = len(dist_matrix)
    if n <= 1:
        return [0]

    unvisited = set(range(1, n))
    route = [0]
    current = 0

    while unvisited:
        next_node = min(
            unvisited,
            key=lambda j: dist_matrix[current, j] / (max(0.0, float(risks[j])) + epsilon),
        )
        route.append(next_node)
        unvisited.remove(next_node)
        current = next_node

    return route


def two_opt_improve(
    route: Sequence[int],
    dist_matrix: np.ndarray,
    return_to_depot: bool = False,
    max_iterations: int = 1000,
) -> List[int]:
    """2-opt yerel arama ile başlangıç düğümü (indeks 0) sabit kalarak katman içi mesafeyi kısaltır."""
    best = list(route)
    n = len(best)
    if n < 4 or n > 250:
        return best
    if n > 100:
        max_iterations = min(max_iterations, 25)

    best_dist = tour_distance(best, dist_matrix, return_to_depot=return_to_depot)
    improved = True
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                candidate = best[:i] + best[i : k + 1][::-1] + best[k + 1 :]
                cand_dist = tour_distance(
                    candidate, dist_matrix, return_to_depot=return_to_depot
                )
                if cand_dist + 1e-9 < best_dist:
                    best = candidate
                    best_dist = cand_dist
                    improved = True
                    break
            if improved:
                break

    return best


def assign_priority_tier(
    damage_prob: float,
    intervention_threshold: float = 0.70,
    medium_threshold: float = 0.45,
) -> int:
    """Hasar olasılığına göre bina öncelik katmanını (1=Acil, 2=Orta, 3=Düşük) döndürür."""
    p = float(damage_prob)
    if p >= intervention_threshold:
        return 1
    if p >= medium_threshold:
        return 2
    return 3


def select_tiered_candidates(
    risk_df: pd.DataFrame,
    critical_only: bool = True,
    intervention_threshold: float = 0.70,
    medium_threshold: float = 0.45,
    include_medium: bool = False,
    include_low: bool = False,
    max_stops: Optional[int] = None,
) -> Tuple[pd.DataFrame, str]:
    """Seçilen katman kurallarına göre aday binaları ayırır ve öncelik sırasıyla filtreler."""
    if risk_df.empty:
        return risk_df.copy(), "NONE"

    df = risk_df.copy()
    eff_medium = min(medium_threshold, max(0.0, intervention_threshold - 1e-6))

    if "damage_prob" in df.columns:
        df["priority_tier"] = df["damage_prob"].apply(
            lambda p: assign_priority_tier(
                float(p),
                intervention_threshold=intervention_threshold,
                medium_threshold=eff_medium,
            )
        )
    elif "is_intervention_candidate" in df.columns:
        df["priority_tier"] = df["is_intervention_candidate"].astype(bool).map(
            {True: 1, False: 3}
        )
    else:
        df["priority_tier"] = 1

    enabled_tiers = {1}
    if include_medium:
        enabled_tiers.add(2)
    if include_low:
        enabled_tiers.add(3)

    candidates = df[df["priority_tier"].isin(enabled_tiers)].copy()
    if candidates.empty:
        return candidates, "NONE"

    scope = "ALL_REGIONS"
    if critical_only and "region_priority" in candidates.columns:
        critical_df = candidates[candidates["region_priority"] == "CRITICAL"]
        if not critical_df.empty:
            candidates = critical_df.copy()
            scope = "CRITICAL_REGIONS_ONLY"
        else:
            logger.info(
                "CRITICAL öncelikli bölge bulunamadı; tüm bölgelerdeki aktif adaylar rotaya alınıyor."
            )

    # max_stops kesmesi her zaman önce Katman 1, sonra Katman 2, en son Katman 3 koruyacak şekilde yapılır
    candidates = candidates.sort_values(
        by=["priority_tier", "risk_score"],
        ascending=[True, False],
    ).reset_index(drop=True)

    if max_stops is not None and max_stops > 0 and len(candidates) > max_stops:
        candidates = candidates.head(max_stops).reset_index(drop=True)

    return candidates, scope


def build_route_graph(
    stops: Sequence[Dict],
    depot: Tuple[float, float],
    return_to_depot: bool = False,
    return_distance: float = 0.0,
) -> nx.DiGraph:
    """Planlanan katmanlı kurtarma rotasını NetworkX yönlü grafı (DiGraph) olarak oluşturur."""
    graph = nx.DiGraph()
    graph.add_node("DEPOT", x=depot[0], y=depot[1], risk_score=0.0, order=0, tier=0)

    prev_id = "DEPOT"
    for stop in stops:
        node_id = str(stop["building_id"])
        graph.add_node(
            node_id,
            x=stop["center_x"],
            y=stop["center_y"],
            risk_score=stop["risk_score"],
            damage_prob=stop["damage_prob"],
            order=stop["order"],
            tier=stop["tier"],
        )
        graph.add_edge(prev_id, node_id, weight=stop["step_distance"])
        prev_id = node_id

    if return_to_depot and stops:
        graph.add_edge(prev_id, "DEPOT", weight=round(float(return_distance), 2))

    return graph


TIER_SHORT_LABELS_TR: Dict[int, str] = {
    1: "Acil Müdahale",
    2: "Orta Riskli",
    3: "Düşük Riskli",
}


TIER_STAGE_HEADERS_TR: Dict[int, str] = {
    1: "1. Aşama — Acil Müdahale Hedefleri (Öncelikli)",
    2: "2. Aşama — Orta Riskli İkincil Kontrol",
    3: "3. Aşama — Düşük Riskli Tarama",
}


def format_route_narrative(route_payload: Dict) -> str:
    """Rota çıktısını arama-kurtarma ekibi için sözel, kopyalanabilir güzergah metnine dönüştürür."""
    stops = route_payload.get("stops", [])
    unit = "km" if route_payload.get("distance_unit") == "km" else "br"
    tier_counts = route_payload.get("tier_counts", {})
    if not stops:
        return "Mevcut eşik değerleriyle planlanacak müdahale durağı bulunamadı."

    active_stages = [
        f"K{t} ({tier_counts.get(str(t), 0)})"
        for t in (1, 2, 3)
        if int(tier_counts.get(str(t), 0)) > 0
    ]
    stage_summary = " -> ".join(active_stages) if active_stages else "-"

    lines: List[str] = [
        "=== OPTİMİZE EDİLMİŞ ARAMA-KURTARMA ROTA GÜZERGAHI ===",
        f"Toplam Durak Sayısı : {len(stops)}",
        f"Katman Geçiş Özeti  : {stage_summary}",
        f"Toplam Tahmini Mesafe: {route_payload.get('optimized_distance', 0):.1f} {unit} "
        f"(2-opt Kazanım: %{route_payload.get('distance_saved_pct', 0):.1f})",
        "",
    ]

    prev_label = "Kurtarma Ekibi Başlangıç Üssü (★)"
    current_tier: Optional[int] = None

    for stop in stops:
        tier = int(stop.get("tier", 1))
        if tier != current_tier:
            if current_tier is not None:
                lines.append("")
            lines.append(f"--- {TIER_STAGE_HEADERS_TR.get(tier, f'Katman {tier}')} ---")
            current_tier = tier

        order = int(stop["order"])
        short_tier = TIER_SHORT_LABELS_TR.get(tier, f"Katman {tier}")
        b_id = str(stop.get("building_id", f"Bina-{order}"))
        short_id = b_id.split("_")[-1]
        curr_label = f"Durak #{order} ({short_id})"
        lines.append(
            f"Adım {order}: {prev_label} -> {curr_label} "
            f"| Öncelik: {short_tier} "
            f"| Risk Skoru (R_i): {float(stop['risk_score']):.2f} "
            f"| Segment Mesafesi: {float(stop['step_distance']):.1f} {unit}"
        )
        prev_label = curr_label

    if route_payload.get("return_to_depot") and stops:
        lines.append("")
        lines.append(
            f"Dönüş: {prev_label} -> Kurtarma Ekibi Başlangıç Üssü (★) "
            f"| Öncelik: Üsse Dönüş "
            f"| Segment Mesafesi: {float(route_payload.get('return_distance', 0.0)):.1f} {unit}"
        )

    return "\n".join(lines)


def plot_rescue_route(
    all_buildings_df: pd.DataFrame,
    stops: Sequence[Dict],
    depot: Tuple[float, float],
    output_path: Path,
    initial_distance: float,
    optimized_distance: float,
    distance_unit: str = "px",
    return_to_depot: bool = False,
) -> None:
    """Katman bazlı sade renklerle binaları ve optimize kurtarma rotasını PNG harita olarak çizer."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))

    routed_ids = {str(s["building_id"]) for s in stops}
    unrouted = all_buildings_df[~all_buildings_df["building_id"].astype(str).isin(routed_ids)]
    if not unrouted.empty:
        ax.scatter(
            unrouted["center_x"],
            unrouted["center_y"],
            s=28,
            c="#b0bec5",
            alpha=0.45,
            label="Rota Dışı Binalar",
            zorder=1,
        )

    if stops:
        # Rota segmentlerini katmana göre sade ve net renklendirerek çiz
        prev_x, prev_y = depot[0], depot[1]
        for idx, stop in enumerate(stops):
            tier = int(stop.get("tier", 1))
            seg_color = {1: "#1565c0", 2: "#ef6c00", 3: "#2e7d32"}.get(tier, "#1565c0")
            seg_style = {1: "-", 2: "--", 3: ":"}.get(tier, "-")
            seg_lw = {1: 1.9, 2: 1.3, 3: 0.9}.get(tier, 1.5)
            seg_alpha = {1: 0.88, 2: 0.62, 3: 0.38}.get(tier, 0.7)
            ax.plot(
                [prev_x, stop["center_x"]],
                [prev_y, stop["center_y"]],
                color=seg_color,
                linewidth=seg_lw,
                linestyle=seg_style,
                alpha=seg_alpha,
                zorder=3,
            )
            # Yalnızca Katman 1'de seyrek yön oku göster
            if tier == 1 and idx % 2 == 0:
                ax.annotate(
                    "",
                    xy=(stop["center_x"], stop["center_y"]),
                    xytext=(prev_x, prev_y),
                    arrowprops=dict(arrowstyle="->", color=seg_color, lw=1.0, shrinkA=6, shrinkB=9),
                    zorder=3,
                )
            prev_x, prev_y = stop["center_x"], stop["center_y"]

        if return_to_depot:
            ax.plot(
                [prev_x, depot[0]],
                [prev_y, depot[1]],
                color="#607d8b",
                linewidth=1.1,
                linestyle="--",
                alpha=0.55,
                label="Üsse Dönüş",
                zorder=2,
            )

        for tier in (1, 2, 3):
            tier_stops = [s for s in stops if int(s.get("tier", 1)) == tier]
            if not tier_stops:
                continue
            ax.scatter(
                [s["center_x"] for s in tier_stops],
                [s["center_y"] for s in tier_stops],
                s=105 if tier == 1 else (80 if tier == 2 else 60),
                c=TIER_COLORS[tier],
                edgecolors="#212121",
                linewidths=0.8,
                label=TIER_LABELS_TR[tier],
                zorder=5 if tier == 1 else 4,
            )

        for stop in stops:
            ax.annotate(
                str(stop["order"]),
                xy=(stop["center_x"], stop["center_y"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color="#1a1a1a",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
                zorder=6,
            )

    # Başlangıç noktası (Depot)
    ax.scatter(
        [depot[0]],
        [depot[1]],
        s=250,
        marker="*",
        c="#2563eb",
        edgecolors="black",
        linewidths=1.0,
        label="Kurtarma Ekibi Başlangıç (Depot)",
        zorder=7,
    )

    saved_pct = (
        ((initial_distance - optimized_distance) / initial_distance) * 100.0
        if initial_distance > 0
        else 0.0
    )
    info_text = (
        f"Toplam Hedef: {len(stops)}\n"
        f"İlk Mesafe (Katmanlı Risk-NN): {initial_distance:.1f} {distance_unit}\n"
        f"Katman İçi 2-opt Mesafe: {optimized_distance:.1f} {distance_unit}\n"
        f"Kazanım: %{saved_pct:.1f}"
    )
    ax.text(
        0.02,
        0.98,
        info_text,
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f5f5", edgecolor="#9e9e9e", alpha=0.92),
    )

    ax.set_title(
        "Katmanlı (Öncelik Sıralı) Arama-Kurtarma Rota Planı",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("X Koordinatı" if distance_unit == "px" else "Enlem / X")
    ax.set_ylabel("Y Koordinatı" if distance_unit == "px" else "Boylam / Y")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", framealpha=0.92)

    if distance_unit == "px":
        ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plan_rescue_route(
    risk_df: pd.DataFrame,
    outputs_dir: Path,
    start_x: float = 0.0,
    start_y: float = 0.0,
    coord_mode: str = "euclidean",
    critical_only: bool = True,
    return_to_depot: bool = False,
    max_stops: Optional[int] = None,
    intervention_threshold: float = 0.70,
    medium_threshold: float = 0.45,
    include_medium: bool = False,
    include_low: bool = False,
    save_plot: bool = True,
) -> Dict:
    """Katmanlı (Tier 1 -> Tier 2 -> Tier 3) kurtarma rotasını oluşturur, JSON ve PNG kaydeder."""
    depot = (float(start_x), float(start_y))
    distance_unit = "km" if coord_mode == "haversine" else "px"
    candidates, scope = select_tiered_candidates(
        risk_df=risk_df,
        critical_only=critical_only,
        intervention_threshold=intervention_threshold,
        medium_threshold=medium_threshold,
        include_medium=include_medium,
        include_low=include_low,
        max_stops=max_stops,
    )

    outputs_dir.mkdir(parents=True, exist_ok=True)
    route_json_path = outputs_dir / "rescue_route.json"
    route_map_path = outputs_dir / "route_map.png"

    if candidates.empty:
        empty_result = {
            "status": "NO_CANDIDATES",
            "algorithm": "Tier-Based Risk-Weighted Nearest Neighbor + Intra-Tier 2-opt",
            "selection_scope": scope,
            "depot": {"x": depot[0], "y": depot[1]},
            "distance_unit": distance_unit,
            "return_to_depot": return_to_depot,
            "total_stops": 0,
            "tier_counts": {"1": 0, "2": 0, "3": 0},
            "initial_distance": 0.0,
            "optimized_distance": 0.0,
            "return_distance": 0.0,
            "distance_saved_pct": 0.0,
            "stops": [],
        }
        with route_json_path.open("w", encoding="utf-8") as f:
            json.dump(empty_result, f, indent=2, ensure_ascii=False)
        if save_plot:
            plot_rescue_route(
                all_buildings_df=risk_df,
                stops=[],
                depot=depot,
                output_path=route_map_path,
                initial_distance=0.0,
                optimized_distance=0.0,
                distance_unit=distance_unit,
                return_to_depot=return_to_depot,
            )
        logger.warning("Aktif müdahale adayı bulunamadığı için boş rota üretildi.")
        return empty_result

    # Katman sırasına göre ardışık optimizasyon (Katman 1 -> Katman 2 -> Katman 3)
    stops: List[Dict] = []
    current_pos = depot
    total_initial_dist = 0.0
    total_opt_dist = 0.0
    cumulative_dist = 0.0
    order = 0
    tier_counts = {"1": 0, "2": 0, "3": 0}

    for tier in (1, 2, 3):
        tier_df = candidates[candidates["priority_tier"] == tier].reset_index(drop=True)
        if tier_df.empty:
            continue

        points: List[Tuple[float, float]] = [current_pos] + [
            (float(row["center_x"]), float(row["center_y"])) for _, row in tier_df.iterrows()
        ]
        risks: List[float] = [0.0] + [float(row["risk_score"]) for _, row in tier_df.iterrows()]

        dist_matrix = build_distance_matrix(points, coord_mode=coord_mode)
        nn_route = risk_weighted_nearest_neighbor(dist_matrix, risks, epsilon=EPSILON)
        tier_init_dist = tour_distance(nn_route, dist_matrix, return_to_depot=False)

        # 2-opt yalnızca bu katmanın içindeki geçişleri optimize eder; katman sınırı korunur
        opt_route = two_opt_improve(nn_route, dist_matrix, return_to_depot=False)
        tier_opt_dist = tour_distance(opt_route, dist_matrix, return_to_depot=False)

        total_initial_dist += tier_init_dist
        total_opt_dist += tier_opt_dist

        prev_idx = opt_route[0]
        for node_idx in opt_route[1:]:
            order += 1
            row = tier_df.iloc[node_idx - 1]
            step_dist = float(dist_matrix[prev_idx, node_idx])
            cumulative_dist += step_dist
            tier_counts[str(tier)] += 1
            stops.append(
                {
                    "order": order,
                    "tier": tier,
                    "priority_tier": tier,
                    "priority_tier_label": TIER_LABELS_TR[tier],
                    "building_id": str(row["building_id"]),
                    "disaster_name": str(row.get("disaster_name", "")),
                    "region_id": str(row.get("region_id", "")),
                    "region_priority": str(row.get("region_priority", "")),
                    "center_x": round(float(row["center_x"]), 2),
                    "center_y": round(float(row["center_y"]), 2),
                    "area_px": round(float(row["area_px"]), 2),
                    "damage_prob": round(float(row["damage_prob"]), 4),
                    "risk_score": round(float(row["risk_score"]), 4),
                    "step_distance": round(step_dist, 2),
                    "cumulative_distance": round(cumulative_dist, 2),
                }
            )
            prev_idx = node_idx

        # Sonraki katman bu katmanın bittiği son duraktan başlar
        current_pos = (float(stops[-1]["center_x"]), float(stops[-1]["center_y"]))

    # Başlangıç üssüne dönüş (en son aktif katman tamamlandıktan sonra)
    return_dist = 0.0
    if return_to_depot and stops:
        return_dist = compute_distance(current_pos, depot, coord_mode=coord_mode)
        total_initial_dist += return_dist
        total_opt_dist += return_dist

    saved_pct = (
        ((total_initial_dist - total_opt_dist) / total_initial_dist) * 100.0
        if total_initial_dist > 0
        else 0.0
    )

    route_graph = build_route_graph(
        stops,
        depot=depot,
        return_to_depot=return_to_depot,
        return_distance=return_dist,
    )

    route_payload = {
        "status": "OK",
        "algorithm": "Tier-Based Risk-Weighted Nearest Neighbor + Intra-Tier 2-opt",
        "selection_scope": scope,
        "coord_mode": coord_mode,
        "distance_unit": distance_unit,
        "return_to_depot": return_to_depot,
        "intervention_threshold": intervention_threshold,
        "medium_threshold": medium_threshold,
        "include_medium": include_medium,
        "include_low": include_low,
        "depot": {"x": depot[0], "y": depot[1]},
        "total_stops": len(stops),
        "tier_counts": tier_counts,
        "graph_nodes": route_graph.number_of_nodes(),
        "graph_edges": route_graph.number_of_edges(),
        "initial_distance": round(total_initial_dist, 2),
        "optimized_distance": round(total_opt_dist, 2),
        "return_distance": round(return_dist, 2),
        "distance_saved_pct": round(saved_pct, 2),
        "total_risk_covered": round(sum(s["risk_score"] for s in stops), 4),
        "stops": stops,
    }

    with route_json_path.open("w", encoding="utf-8") as f:
        json.dump(route_payload, f, indent=2, ensure_ascii=False)

    if save_plot:
        plot_rescue_route(
            all_buildings_df=risk_df,
            stops=stops,
            depot=depot,
            output_path=route_map_path,
            initial_distance=total_initial_dist,
            optimized_distance=total_opt_dist,
            distance_unit=distance_unit,
            return_to_depot=return_to_depot,
        )

    logger.info(
        "Katmanlı rota planlama tamamlandı: %d durak (K1=%d, K2=%d, K3=%d) | "
        "Risk-NN=%.2f %s -> 2-opt=%.2f %s (%.2f%% kazanım)",
        len(stops),
        tier_counts["1"],
        tier_counts["2"],
        tier_counts["3"],
        total_initial_dist,
        distance_unit,
        total_opt_dist,
        distance_unit,
        saved_pct,
    )
    logger.info("Çıktılar kaydedildi: %s | %s", route_json_path, route_map_path)
    return route_payload


def or_opt_improve(
    route: Sequence[int],
    dist_matrix: np.ndarray,
    return_to_depot: bool = False,
    max_iterations: int = 500,
) -> List[int]:
    """Or-opt yerel arama (1 ve 2 düğümlük blok taşıma) ile toplam rota mesafesini daha da kısaltır."""
    best = list(route)
    n = len(best)
    if n < 4 or n > 250:
        return best
    if n > 100:
        max_iterations = min(max_iterations, 25)

    best_dist = tour_distance(best, dist_matrix, return_to_depot=return_to_depot)
    improved = True
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1
        for seg_len in (1, 2):
            if n <= seg_len + 2:
                continue
            for i in range(1, n - seg_len + 1):
                segment = best[i : i + seg_len]
                remaining = best[:i] + best[i + seg_len :]
                for pos in range(1, len(remaining) + 1):
                    if pos == i:
                        continue
                    candidate = remaining[:pos] + segment + remaining[pos:]
                    cand_dist = tour_distance(
                        candidate, dist_matrix, return_to_depot=return_to_depot
                    )
                    if cand_dist + 1e-9 < best_dist:
                        best = candidate
                        best_dist = cand_dist
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break

    return best


def plan_global_optimized_route(
    risk_df: pd.DataFrame,
    outputs_dir: Path,
    start_x: float = 0.0,
    start_y: float = 0.0,
    coord_mode: str = "euclidean",
    critical_only: bool = True,
    return_to_depot: bool = False,
    max_stops: Optional[int] = None,
    intervention_threshold: float = 0.70,
    medium_threshold: float = 0.45,
    include_medium: bool = False,
    include_low: bool = False,
    save_plot: bool = True,
) -> Dict:
    """Tüm seçili düğümler üzerinde ağırlık ve mesafe bazlı global en kısa rotayı hesaplar.

    Harita 2'deki katmanlı sıradan farklı olarak, tüm aktif düğümleri birlikte değerlendirir:
    1. Global Risk-Ağırlıklı En Yakın Komşu: C(i, j) = d_ij / (R_j + ε)
    2. Global 2-opt + Or-opt yerel arama: Çapraz geçişleri ve gereksiz zikzakları temizleyerek
       toplam rota mesafesini en aza indirir.
    """
    depot = (float(start_x), float(start_y))
    distance_unit = "km" if coord_mode == "haversine" else "px"
    candidates, scope = select_tiered_candidates(
        risk_df=risk_df,
        critical_only=critical_only,
        intervention_threshold=intervention_threshold,
        medium_threshold=medium_threshold,
        include_medium=include_medium,
        include_low=include_low,
        max_stops=max_stops,
    )

    outputs_dir.mkdir(parents=True, exist_ok=True)
    route_json_path = outputs_dir / "global_optimized_route.json"

    if candidates.empty:
        empty_result = {
            "status": "NO_CANDIDATES",
            "algorithm": "Global Risk-Weighted Nearest Neighbor + 2-opt & Or-opt",
            "selection_scope": scope,
            "depot": {"x": depot[0], "y": depot[1]},
            "distance_unit": distance_unit,
            "return_to_depot": return_to_depot,
            "total_stops": 0,
            "tier_counts": {"1": 0, "2": 0, "3": 0},
            "initial_distance": 0.0,
            "optimized_distance": 0.0,
            "return_distance": 0.0,
            "distance_saved_pct": 0.0,
            "stops": [],
        }
        with route_json_path.open("w", encoding="utf-8") as f:
            json.dump(empty_result, f, indent=2, ensure_ascii=False)
        return empty_result

    points: List[Tuple[float, float]] = [depot] + [
        (float(row["center_x"]), float(row["center_y"])) for _, row in candidates.iterrows()
    ]
    risks: List[float] = [0.0] + [float(row["risk_score"]) for _, row in candidates.iterrows()]

    dist_matrix = build_distance_matrix(points, coord_mode=coord_mode)
    nn_route = risk_weighted_nearest_neighbor(dist_matrix, risks, epsilon=EPSILON)
    initial_dist = tour_distance(nn_route, dist_matrix, return_to_depot=return_to_depot)

    # Global 2-opt + Or-opt döngüsü: en kısa ve kesişmesiz tur bulunana kadar iyileştir
    opt_route = two_opt_improve(nn_route, dist_matrix, return_to_depot=return_to_depot)
    if len(opt_route) <= 85:
        opt_route = or_opt_improve(opt_route, dist_matrix, return_to_depot=return_to_depot)
        opt_route = two_opt_improve(opt_route, dist_matrix, return_to_depot=return_to_depot)
    opt_dist = tour_distance(opt_route, dist_matrix, return_to_depot=return_to_depot)

    stops: List[Dict] = []
    cumulative_dist = 0.0
    prev_idx = opt_route[0]
    tier_counts = {"1": 0, "2": 0, "3": 0}

    for order, node_idx in enumerate(opt_route[1:], start=1):
        row = candidates.iloc[node_idx - 1]
        tier = int(row["priority_tier"])
        step_dist = float(dist_matrix[prev_idx, node_idx])
        cumulative_dist += step_dist
        tier_counts[str(tier)] += 1
        stops.append(
            {
                "order": order,
                "tier": tier,
                "priority_tier": tier,
                "priority_tier_label": TIER_LABELS_TR[tier],
                "building_id": str(row["building_id"]),
                "disaster_name": str(row.get("disaster_name", "")),
                "region_id": str(row.get("region_id", "")),
                "region_priority": str(row.get("region_priority", "")),
                "center_x": round(float(row["center_x"]), 2),
                "center_y": round(float(row["center_y"]), 2),
                "area_px": round(float(row["area_px"]), 2),
                "damage_prob": round(float(row["damage_prob"]), 4),
                "risk_score": round(float(row["risk_score"]), 4),
                "step_distance": round(step_dist, 2),
                "cumulative_distance": round(cumulative_dist, 2),
            }
        )
        prev_idx = node_idx

    return_dist = (
        float(dist_matrix[opt_route[-1], opt_route[0]])
        if (return_to_depot and len(opt_route) > 1)
        else 0.0
    )
    saved_pct = (
        ((initial_dist - opt_dist) / initial_dist) * 100.0 if initial_dist > 0 else 0.0
    )

    route_graph = build_route_graph(
        stops,
        depot=depot,
        return_to_depot=return_to_depot,
        return_distance=return_dist,
    )

    route_payload = {
        "status": "OK",
        "algorithm": "Global Risk-Weighted Nearest Neighbor + 2-opt & Or-opt",
        "selection_scope": scope,
        "coord_mode": coord_mode,
        "distance_unit": distance_unit,
        "return_to_depot": return_to_depot,
        "intervention_threshold": intervention_threshold,
        "medium_threshold": medium_threshold,
        "include_medium": include_medium,
        "include_low": include_low,
        "depot": {"x": depot[0], "y": depot[1]},
        "total_stops": len(stops),
        "tier_counts": tier_counts,
        "graph_nodes": route_graph.number_of_nodes(),
        "graph_edges": route_graph.number_of_edges(),
        "initial_distance": round(initial_dist, 2),
        "optimized_distance": round(opt_dist, 2),
        "return_distance": round(return_dist, 2),
        "distance_saved_pct": round(saved_pct, 2),
        "total_risk_covered": round(sum(s["risk_score"] for s in stops), 4),
        "stops": stops,
    }

    with route_json_path.open("w", encoding="utf-8") as f:
        json.dump(route_payload, f, indent=2, ensure_ascii=False)

    return route_payload


def run_route_planning(
    risk_csv: Path,
    outputs_dir: Path,
    start_x: float = 0.0,
    start_y: float = 0.0,
    coord_mode: str = "euclidean",
    critical_only: bool = True,
    return_to_depot: bool = False,
    max_stops: Optional[int] = None,
    intervention_threshold: float = 0.70,
    medium_threshold: float = 0.45,
    include_medium: bool = False,
    include_low: bool = False,
    save_plot: bool = True,
) -> Dict:
    """`risk_scores.csv` dosyasını okuyarak katmanlı kurtarma rotasını üretir."""
    if not risk_csv.exists():
        raise FileNotFoundError(
            f"Risk skorları dosyası bulunamadı: {risk_csv}. "
            f"Önce `src/03_prioritize.py` betiğini çalıştırın."
        )
    risk_df = pd.read_csv(risk_csv)
    return plan_rescue_route(
        risk_df=risk_df,
        outputs_dir=outputs_dir,
        start_x=start_x,
        start_y=start_y,
        coord_mode=coord_mode,
        critical_only=critical_only,
        return_to_depot=return_to_depot,
        max_stops=max_stops,
        intervention_threshold=intervention_threshold,
        medium_threshold=medium_threshold,
        include_medium=include_medium,
        include_low=include_low,
    )


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Katmanlı (Tier-Based) Risk-Ağırlıklı En Yakın Komşu + 2-opt rota planlayıcısı."
    )
    parser.add_argument(
        "--risk-csv",
        type=Path,
        default=Path("data/outputs/risk_scores.csv"),
        help="Katman 3 risk skorları CSV dosyası",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("data/outputs"),
        help="rescue_route.json ve route_map.png çıktı dizini",
    )
    parser.add_argument("--start-x", type=float, default=0.0, help="Kurtarma ekibi başlangıç X")
    parser.add_argument("--start-y", type=float, default=0.0, help="Kurtarma ekibi başlangıç Y")
    parser.add_argument(
        "--coord-mode",
        choices=("euclidean", "haversine"),
        default="euclidean",
        help="Mesafe hesaplama modu",
    )
    parser.add_argument(
        "--all-regions",
        action="store_true",
        help="Yalnızca CRITICAL yerine tüm bölgelerdeki aktif adayları rotaya dahil et",
    )
    parser.add_argument(
        "--return-to-depot",
        action="store_true",
        help="En son aktif katman tamamlandıktan sonra başlangıç üssüne dönüş ekle",
    )
    parser.add_argument(
        "--max-stops",
        type=int,
        default=None,
        help="Maksimum durak sayısı sınırı (önce Katman 1 korunur)",
    )
    parser.add_argument("--intervention-threshold", type=float, default=0.70)
    parser.add_argument("--medium-threshold", type=float, default=0.45)
    parser.add_argument("--include-medium", action="store_true")
    parser.add_argument("--include-low", action="store_true")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    run_route_planning(
        risk_csv=args.risk_csv,
        outputs_dir=args.outputs_dir,
        start_x=args.start_x,
        start_y=args.start_y,
        coord_mode=args.coord_mode,
        critical_only=not args.all_regions,
        return_to_depot=args.return_to_depot,
        max_stops=args.max_stops,
        intervention_threshold=args.intervention_threshold,
        medium_threshold=args.medium_threshold,
        include_medium=args.include_medium,
        include_low=args.include_low,
    )


if __name__ == "__main__":
    main()
