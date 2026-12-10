"""Katman 4 — Risk-Ağırlıklı Arama-Kurtarma Rota Planlama ve Görselleştirme Ajanı.

Algoritma (Spesifikasyon Bölüm 5):
1. Kritik bölgedeki (öncelikle `CRITICAL`, yoksa diğer aktif adaylar) yüksek riskli
   bina koordinatlarını düğüm (node) olarak seçer.
2. Düğümler arasında Öklid (piksel koordinatı) veya Haversine (coğrafi enlem/boylam)
   mesafesi d_ij hesaplar.
3. Risk-Ağırlıklı En Yakın Komşu (Risk-Weighted Nearest Neighbor):
   - Kurtarma ekibinin başlangıç noktasından (depot) itibaren her adımda
     maliyet fonksiyonunu minimize eden bir sonraki binayı seçer:
     C(i, j) = d_ij / (R_j + ε)
4. 2-opt Yerel Arama İyileştirmesi:
   - Başlangıç düğümü sabit kalarak tur kenarlarını tersine çevirip toplam rota
     mesafesini kısaltır.
5. Çıktılar:
   - `data/outputs/rescue_route.json`: Sıralı müdahale durakları ve mesafe/risk metrikleri
   - `data/outputs/route_map.png`: Rota haritası görselleştirmesi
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
    """Tüm düğüm çiftleri için simetrik mesafe matrisi oluşturur (indeks 0 = depot)."""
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

    İndeks 0 başlangıç noktası (depot), 1..n-1 ise aday bina düğümleridir.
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
    """2-opt yerel arama ile başlangıç düğümü (indeks 0) sabit kalarak toplam mesafeyi kısaltır."""
    best = list(route)
    n = len(best)
    if n < 4:
        return best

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


def build_route_graph(
    stops: Sequence[Dict],
    depot: Tuple[float, float],
) -> nx.DiGraph:
    """Planlanan kurtarma rotasını NetworkX yönlü grafı (DiGraph) olarak oluşturur."""
    graph = nx.DiGraph()
    graph.add_node("DEPOT", x=depot[0], y=depot[1], risk_score=0.0, order=0)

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
        )
        graph.add_edge(prev_id, node_id, weight=stop["step_distance"])
        prev_id = node_id

    return graph


def select_target_candidates(
    risk_df: pd.DataFrame,
    critical_only: bool = True,
    max_stops: Optional[int] = None,
) -> Tuple[pd.DataFrame, str]:
    """Rota planlaması için aktif müdahale adaylarını seçer."""
    candidates = risk_df[risk_df["is_intervention_candidate"].astype(bool)].copy()
    if candidates.empty:
        return candidates, "NONE"

    scope = "ALL_CANDIDATES"
    if critical_only and "region_priority" in candidates.columns:
        critical_df = candidates[candidates["region_priority"] == "CRITICAL"]
        if not critical_df.empty:
            candidates = critical_df.copy()
            scope = "CRITICAL_REGIONS_ONLY"
        else:
            logger.info(
                "CRITICAL öncelikli bölge bulunamadı; tüm aktif müdahale adayları rotaya alınıyor."
            )

    candidates = candidates.sort_values(by="risk_score", ascending=False).reset_index(drop=True)
    if max_stops is not None and max_stops > 0 and len(candidates) > max_stops:
        candidates = candidates.head(max_stops).reset_index(drop=True)

    return candidates, scope


def plot_rescue_route(
    all_buildings_df: pd.DataFrame,
    stops: Sequence[Dict],
    depot: Tuple[float, float],
    output_path: Path,
    initial_distance: float,
    optimized_distance: float,
    distance_unit: str = "px",
) -> None:
    """Binaları, risk skorlarını ve optimize edilmiş kurtarma rotasını PNG harita olarak çizer."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))

    # 1. Arka planda tüm binalar (aktif aday olmayanlar soluk gri)
    non_candidates = all_buildings_df[~all_buildings_df["is_intervention_candidate"].astype(bool)]
    if not non_candidates.empty:
        ax.scatter(
            non_candidates["center_x"],
            non_candidates["center_y"],
            s=30,
            c="#b0bec5",
            alpha=0.55,
            label="Düşük Riskli / Hasarsız Binalar",
            zorder=1,
        )

    # 2. Aktif yüksek riskli binalar (risk skoruna göre renkli)
    if stops:
        xs = [s["center_x"] for s in stops]
        ys = [s["center_y"] for s in stops]
        risks = [s["risk_score"] for s in stops]

        scatter = ax.scatter(
            xs,
            ys,
            s=110,
            c=risks,
            cmap="YlOrRd",
            vmin=0.5,
            vmax=1.0,
            edgecolors="#212121",
            linewidths=0.9,
            label="Yüksek Riskli Hedef Binalar",
            zorder=4,
        )
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.82)
        cbar.set_label("Bina Risk Skoru (R_i)", fontsize=10)

        # Rota çizgisi ve yön okları
        route_x = [depot[0]] + xs
        route_y = [depot[1]] + ys
        ax.plot(
            route_x,
            route_y,
            color="#1565c0",
            linewidth=1.8,
            alpha=0.85,
            linestyle="-",
            label="Optimize Kurtarma Rotası (2-opt)",
            zorder=3,
        )

        for k in range(len(route_x) - 1):
            ax.annotate(
                "",
                xy=(route_x[k + 1], route_y[k + 1]),
                xytext=(route_x[k], route_y[k]),
                arrowprops=dict(arrowstyle="->", color="#0d47a1", lw=1.3, shrinkA=6, shrinkB=8),
                zorder=3,
            )

        for stop in stops:
            ax.annotate(
                str(stop["order"]),
                xy=(stop["center_x"], stop["center_y"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#1a1a1a",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
                zorder=5,
            )

    # 3. Başlangıç noktası (Depot)
    ax.scatter(
        [depot[0]],
        [depot[1]],
        s=240,
        marker="*",
        c="#2e7d32",
        edgecolors="black",
        linewidths=1.0,
        label="Kurtarma Ekibi Başlangıç (Depot)",
        zorder=6,
    )

    saved_pct = (
        ((initial_distance - optimized_distance) / initial_distance) * 100.0
        if initial_distance > 0
        else 0.0
    )
    info_text = (
        f"Hedef Bina Sayısı: {len(stops)}\n"
        f"İlk Mesafe (Risk-NN): {initial_distance:.1f} {distance_unit}\n"
        f"2-opt Mesafe: {optimized_distance:.1f} {distance_unit}\n"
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

    ax.set_title("Afet Sonrası Risk-Ağırlıklı Arama-Kurtarma Rota Planı", fontsize=13, fontweight="bold")
    ax.set_xlabel("X Koordinatı" if distance_unit == "px" else "Enlem / X")
    ax.set_ylabel("Y Koordinatı" if distance_unit == "px" else "Boylam / Y")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", framealpha=0.92)

    # Görüntü koordinat sisteminde Y ekseni aşağı doğrudur (piksel modunda)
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
) -> Dict:
    """Risk skorlu bina tablosundan kurtarma rotasını oluşturur, JSON ve PNG olarak kaydeder."""
    depot = (float(start_x), float(start_y))
    distance_unit = "km" if coord_mode == "haversine" else "px"
    candidates, scope = select_target_candidates(
        risk_df=risk_df,
        critical_only=critical_only,
        max_stops=max_stops,
    )

    outputs_dir.mkdir(parents=True, exist_ok=True)
    route_json_path = outputs_dir / "rescue_route.json"
    route_map_path = outputs_dir / "route_map.png"

    if candidates.empty:
        empty_result = {
            "status": "NO_CANDIDATES",
            "selection_scope": scope,
            "depot": {"x": depot[0], "y": depot[1]},
            "distance_unit": distance_unit,
            "total_stops": 0,
            "initial_distance": 0.0,
            "optimized_distance": 0.0,
            "distance_saved_pct": 0.0,
            "stops": [],
        }
        with route_json_path.open("w", encoding="utf-8") as f:
            json.dump(empty_result, f, indent=2, ensure_ascii=False)
        plot_rescue_route(
            all_buildings_df=risk_df,
            stops=[],
            depot=depot,
            output_path=route_map_path,
            initial_distance=0.0,
            optimized_distance=0.0,
            distance_unit=distance_unit,
        )
        logger.warning("Aktif müdahale adayı (P_i >= eşik) bulunamadığı için boş rota üretildi.")
        return empty_result

    # İndeks 0 = depot, 1..n = aday binalar
    points: List[Tuple[float, float]] = [depot] + [
        (float(row["center_x"]), float(row["center_y"])) for _, row in candidates.iterrows()
    ]
    risks: List[float] = [0.0] + [float(row["risk_score"]) for _, row in candidates.iterrows()]

    dist_matrix = build_distance_matrix(points, coord_mode=coord_mode)
    nn_route = risk_weighted_nearest_neighbor(dist_matrix, risks, epsilon=EPSILON)
    initial_dist = tour_distance(nn_route, dist_matrix, return_to_depot=return_to_depot)

    opt_route = two_opt_improve(
        nn_route, dist_matrix, return_to_depot=return_to_depot
    )
    opt_dist = tour_distance(opt_route, dist_matrix, return_to_depot=return_to_depot)
    saved_pct = ((initial_dist - opt_dist) / initial_dist * 100.0) if initial_dist > 0 else 0.0

    stops: List[Dict] = []
    cumulative_dist = 0.0
    prev_idx = opt_route[0]

    for order, node_idx in enumerate(opt_route[1:], start=1):
        row = candidates.iloc[node_idx - 1]
        step_dist = float(dist_matrix[prev_idx, node_idx])
        cumulative_dist += step_dist
        stops.append(
            {
                "order": order,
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

    route_graph = build_route_graph(stops, depot=depot)

    route_payload = {
        "status": "OK",
        "algorithm": "Risk-Weighted Nearest Neighbor + 2-opt",
        "selection_scope": scope,
        "coord_mode": coord_mode,
        "distance_unit": distance_unit,
        "return_to_depot": return_to_depot,
        "depot": {"x": depot[0], "y": depot[1]},
        "total_stops": len(stops),
        "graph_nodes": route_graph.number_of_nodes(),
        "graph_edges": route_graph.number_of_edges(),
        "initial_distance": round(initial_dist, 2),
        "optimized_distance": round(opt_dist, 2),
        "distance_saved_pct": round(saved_pct, 2),
        "total_risk_covered": round(sum(s["risk_score"] for s in stops), 4),
        "stops": stops,
    }

    with route_json_path.open("w", encoding="utf-8") as f:
        json.dump(route_payload, f, indent=2, ensure_ascii=False)

    plot_rescue_route(
        all_buildings_df=risk_df,
        stops=stops,
        depot=depot,
        output_path=route_map_path,
        initial_distance=initial_dist,
        optimized_distance=opt_dist,
        distance_unit=distance_unit,
    )

    logger.info(
        "Rota planlama tamamlandı: %d durak | Risk-NN=%.2f %s -> 2-opt=%.2f %s (%.2f%% kazanım)",
        len(stops),
        initial_dist,
        distance_unit,
        opt_dist,
        distance_unit,
        saved_pct,
    )
    logger.info("Çıktılar kaydedildi: %s | %s", route_json_path, route_map_path)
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
) -> Dict:
    """`risk_scores.csv` dosyasını okuyarak kurtarma rotasını üretir."""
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
    )


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Risk-Ağırlıklı En Yakın Komşu + 2-opt arama-kurtarma rota planlayıcısı."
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
        help="Rotayı başlangıç noktasına geri dönecek şekilde optimize et",
    )
    parser.add_argument(
        "--max-stops",
        type=int,
        default=None,
        help="Maksimum durak sayısı sınırı (opsiyonel)",
    )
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
    )


if __name__ == "__main__":
    main()
