"""Katman 3 — Eşik Değer Tabanlı Bina ve Bölge Risk Skorlama ve Önceliklendirme.

Referans eşik yaklaşımı: `girishrajani/disaster-damage-assessment-using-satellite-imagery`
çalışmasındaki kademeli hasar yoğunluğu eşik mantığının bina/bölge önceliklendirmesine uyarlanması.

Algoritma:
1. Bina Bazlı Risk Skoru:
   - Normalize edilmiş bina alanı: A_i = (area_i - min_area) / (max_area - min_area) ∈ [0, 1]
   - Risk skoru: R_i = 0.75 * P_i + 0.25 * A_i
   - Aktif müdahale adayı koşulu: P_i >= 0.70
2. Bölgesel Hasar Yoğunluğu Eşiği (sahne veya ızgara hücresi ölçeğinde):
   - ρ = (hasarlı bina piksel alanı toplamı) / (toplam bina piksel alanı)
   - ρ < 0.005        -> LOW      (Düşük Öncelik / Önemsiz)
   - 0.005 <= ρ < 0.03 -> MEDIUM   (Orta Öncelik / Az Hasarlı)
   - ρ >= 0.03        -> CRITICAL (Kritik / Acil Müdahale Bölgesi / Ağır Hasarlı)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Varsayılan eşik ve ağırlık sabitleri (Spesifikasyon Bölüm 5)
WEIGHT_PROB: float = 0.75
WEIGHT_AREA: float = 0.25
DEFAULT_PROB_THRESHOLD: float = 0.70
DENSITY_LOW_THRESHOLD: float = 0.005   # %0.5
DENSITY_CRITICAL_THRESHOLD: float = 0.03  # %3.0

PRIORITY_ORDER: Dict[str, int] = {
    "CRITICAL": 0,
    "MEDIUM": 1,
    "LOW": 2,
}

PRIORITY_LABELS_TR: Dict[str, str] = {
    "CRITICAL": "Kritik / Acil Müdahale Bölgesi (Ağır Hasarlı)",
    "MEDIUM": "Orta Öncelik (Az Hasarlı)",
    "LOW": "Düşük Öncelik (Önemsiz)",
}


def normalize_areas(areas: pd.Series) -> pd.Series:
    """Bina taban alanlarını [0, 1] aralığına min-max normalize eder."""
    values = areas.astype(float)
    min_a = float(values.min())
    max_a = float(values.max())
    if np.isclose(max_a, min_a):
        return pd.Series(np.full(len(values), 0.5, dtype=float), index=areas.index)
    return (values - min_a) / (max_a - min_a)


def classify_region_density(
    rho: float,
    low_threshold: float = DENSITY_LOW_THRESHOLD,
    critical_threshold: float = DENSITY_CRITICAL_THRESHOLD,
) -> Tuple[str, str]:
    """Bölgesel hasar oranı ρ değerini kademeli öncelik sınıfına eşler."""
    if rho >= critical_threshold:
        code = "CRITICAL"
    elif rho >= low_threshold:
        code = "MEDIUM"
    else:
        code = "LOW"
    return code, PRIORITY_LABELS_TR[code]


def assign_region_ids(df: pd.DataFrame, grid_size_px: Optional[int] = None) -> pd.Series:
    """Her bina için sahne bazlı veya sahne + ızgara hücresi bazlı bölge kimliği atar."""
    if "scene_id" in df.columns and df["scene_id"].notna().all():
        base_region = df["scene_id"].astype(str)
    elif "disaster_name" in df.columns:
        base_region = df["disaster_name"].astype(str)
    else:
        base_region = pd.Series(["scene_default"] * len(df), index=df.index)

    if grid_size_px is not None and grid_size_px > 0:
        gx = (df["center_x"].astype(float) // grid_size_px).astype(int)
        gy = (df["center_y"].astype(float) // grid_size_px).astype(int)
        return base_region + "_g" + gx.astype(str) + "_" + gy.astype(str)

    return base_region


def prioritize_buildings(
    buildings_df: pd.DataFrame,
    prob_column: str = "damage_prob",
    prob_threshold: float = DEFAULT_PROB_THRESHOLD,
    weight_prob: float = WEIGHT_PROB,
    weight_area: float = WEIGHT_AREA,
    low_density_threshold: float = DENSITY_LOW_THRESHOLD,
    critical_density_threshold: float = DENSITY_CRITICAL_THRESHOLD,
    grid_size_px: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """Bina bazlı risk skorlarını (R_i) ve bölgesel hasar yoğunluğunu (ρ) hesaplar."""
    required_cols = {"building_id", "center_x", "center_y", "area_px", prob_column}
    missing = required_cols - set(buildings_df.columns)
    if missing:
        raise ValueError(f"Giriş tablosunda eksik kolonlar var: {sorted(missing)}")

    if buildings_df.empty:
        return buildings_df.copy(), []

    df = buildings_df.copy()
    df["damage_prob"] = df[prob_column].astype(float).clip(0.0, 1.0)
    df["area_px"] = df["area_px"].astype(float).clip(lower=0.0)

    # 1. Bina Bazlı Risk Skoru: R_i = 0.75 * P_i + 0.25 * A_i
    df["area_norm"] = normalize_areas(df["area_px"]).round(4)
    df["risk_score"] = (weight_prob * df["damage_prob"] + weight_area * df["area_norm"]).round(4)
    df["is_intervention_candidate"] = df["damage_prob"] >= prob_threshold

    # 2. Bölgesel Hasar Yoğunluğu (ρ) ve Kademeli Eşik Sınıflandırması
    df["region_id"] = assign_region_ids(df, grid_size_px=grid_size_px)

    regional_summaries: List[Dict] = []
    region_density_map: Dict[str, float] = {}
    region_priority_map: Dict[str, str] = {}
    region_label_tr_map: Dict[str, str] = {}

    for region_id, group in df.groupby("region_id", sort=True):
        total_area = float(group["area_px"].sum())
        damaged_mask = group["is_intervention_candidate"]
        damaged_area = float(group.loc[damaged_mask, "area_px"].sum())
        rho = (damaged_area / total_area) if total_area > 0 else 0.0

        priority_code, priority_label_tr = classify_region_density(
            rho=rho,
            low_threshold=low_density_threshold,
            critical_threshold=critical_density_threshold,
        )

        region_density_map[str(region_id)] = round(rho, 6)
        region_priority_map[str(region_id)] = priority_code
        region_label_tr_map[str(region_id)] = priority_label_tr

        regional_summaries.append(
            {
                "region_id": str(region_id),
                "total_buildings": int(len(group)),
                "candidate_buildings": int(damaged_mask.sum()),
                "total_area_px": round(total_area, 2),
                "damaged_area_px": round(damaged_area, 2),
                "damage_density_rho": round(rho, 6),
                "damage_density_pct": round(rho * 100.0, 3),
                "priority_code": priority_code,
                "priority_label_tr": priority_label_tr,
                "mean_risk_score": round(float(group["risk_score"].mean()), 4),
                "max_risk_score": round(float(group["risk_score"].max()), 4),
            }
        )

    df["region_damage_density"] = df["region_id"].map(region_density_map)
    df["region_priority"] = df["region_id"].map(region_priority_map)
    df["region_priority_tr"] = df["region_id"].map(region_label_tr_map)

    # Öncelik sırasına göre sırala: CRITICAL -> MEDIUM -> LOW, ardından yüksek risk skoru
    df["_priority_rank"] = df["region_priority"].map(PRIORITY_ORDER).fillna(99)
    df = (
        df.sort_values(
            by=["_priority_rank", "is_intervention_candidate", "risk_score"],
            ascending=[True, False, False],
        )
        .drop(columns=["_priority_rank"])
        .reset_index(drop=True)
    )
    df["priority_order"] = np.arange(1, len(df) + 1)

    regional_summaries.sort(
        key=lambda r: (PRIORITY_ORDER.get(r["priority_code"], 99), -r["damage_density_rho"])
    )
    return df, regional_summaries


def run_prioritization(
    input_csv: Path,
    outputs_dir: Path,
    prob_column: str = "damage_prob",
    prob_threshold: float = DEFAULT_PROB_THRESHOLD,
    low_density_threshold: float = DENSITY_LOW_THRESHOLD,
    critical_density_threshold: float = DENSITY_CRITICAL_THRESHOLD,
    grid_size_px: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """CSV dosyasından bina verilerini okuyup risk skorlarını ve bölgesel özeti kaydeder."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Giriş dosyası bulunamadı: {input_csv}")

    buildings_df = pd.read_csv(input_csv)

    # Eğer bağımsız çalıştırmada `damage_prob` kolonu yoksa (ör. yalnızca etiketlerle test),
    # kullanıcıyı uyar ve `label` kolonunu fallback olarak kullanma seçeneği sun.
    if prob_column not in buildings_df.columns:
        if "label" in buildings_df.columns:
            logger.warning(
                "'%s' kolonu bulunamadı; test amaçlı 'label' kolonu olasılık olarak kullanılıyor.",
                prob_column,
            )
            buildings_df[prob_column] = buildings_df["label"].astype(float)
        else:
            raise ValueError(
                f"'{prob_column}' kolonu {input_csv} içinde bulunamadı. "
                f"Model çıkarımı için `src/app_pipeline.py` kullanın."
            )

    scored_df, regional_summaries = prioritize_buildings(
        buildings_df=buildings_df,
        prob_column=prob_column,
        prob_threshold=prob_threshold,
        low_density_threshold=low_density_threshold,
        critical_density_threshold=critical_density_threshold,
        grid_size_px=grid_size_px,
    )

    outputs_dir.mkdir(parents=True, exist_ok=True)
    risk_csv_path = outputs_dir / "risk_scores.csv"
    summary_json_path = outputs_dir / "regional_summary.json"

    scored_df.to_csv(risk_csv_path, index=False)
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(regional_summaries, f, indent=2, ensure_ascii=False)

    n_candidates = int(scored_df["is_intervention_candidate"].sum())
    n_critical = sum(1 for r in regional_summaries if r["priority_code"] == "CRITICAL")
    logger.info(
        "Önceliklendirme tamamlandı: %d bina skorlandı, %d aktif müdahale adayı (P >= %.2f), "
        "%d KRİTİK bölge tespit edildi.",
        len(scored_df),
        n_candidates,
        prob_threshold,
        n_critical,
    )
    logger.info("Çıktılar kaydedildi: %s | %s", risk_csv_path, summary_json_path)
    return scored_df, regional_summaries


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bina bazlı risk skoru (R_i) ve bölgesel hasar yoğunluğu (ρ) hesaplar."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/outputs/predictions.csv"),
        help="Model olasılıklarını içeren giriş CSV dosyası",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("data/outputs"),
        help="risk_scores.csv ve regional_summary.json çıktı dizini",
    )
    parser.add_argument(
        "--prob-column",
        type=str,
        default="damage_prob",
        help="Hasar olasılığı kolon adı",
    )
    parser.add_argument(
        "--prob-threshold",
        type=float,
        default=DEFAULT_PROB_THRESHOLD,
        help="Aktif müdahale adayı eşik olasılığı (varsayılan: 0.70)",
    )
    parser.add_argument(
        "--grid-size-px",
        type=int,
        default=None,
        help="Opsiyonel ızgara hücresi boyutu (px). Boş bırakılırsa sahne bazlı hesaplanır.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    run_prioritization(
        input_csv=args.input_csv,
        outputs_dir=args.outputs_dir,
        prob_column=args.prob_column,
        prob_threshold=args.prob_threshold,
        grid_size_px=args.grid_size_px,
    )


if __name__ == "__main__":
    main()
