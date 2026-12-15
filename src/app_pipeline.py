"""Uçtan Uca Çıkarım ve Arama-Kurtarma Karar Destek Ajanı Akışı (Katman 1 -> 4).

Bu modül dört katmanı tek bir operasyonel akışta birleştirir:
1. Katman 1 (`01_filter_and_crop.py`): xBD deprem sahnelerini filtreler, 50px+ binaları kırpar.
2. Katman 2 (`02_train_mobilenet.py`): Eğitilmiş MobileNetV2 modeliyle her bina yaması için
   hasar olasılığı P(hasar) ∈ [0, 1] üretir.
3. Katman 3 (`03_prioritize.py`): Bina risk skoru R_i = 0.75 * P_i + 0.25 * A_i ve
   bölgesel hasar yoğunluğu ρ (<0.005, 0.005-0.03, >=0.03) hesaplar.
4. Katman 4 (`04_route_planner.py`): Risk-Ağırlıklı En Yakın Komşu + 2-opt ile
   kurtarma rotasını (`rescue_route.json`) ve haritasını (`route_map.png`) üretir.

Not: Ham xBD verisi veya eğitilmiş model henüz hazır değilse `--demo` bayrağıyla
sentetik bir deprem sahnesi üzerinde tüm karar-destek ve rota akışı test edilebilir.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SRC_DIR = Path(__file__).resolve().parent


def _load_module(module_name: str, file_name: str) -> ModuleType:
    """Rakamla başlayan modül dosyalarını (01_*.py vb.) dinamik olarak yükler."""
    module_path = SRC_DIR / file_name
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Modül yüklenemedi: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def create_demo_buildings_df(seed: int = 42, n_buildings: int = 120) -> pd.DataFrame:
    """`--demo` modu için gerçekçi çok duraklı deprem sahneleri ve hasar olasılıkları üretir.

    - Palu sahnesi: Yüksek hasar yoğunluklu CRITICAL bölge (~10+ yüksek riskli hedef).
    - Meksika sahnesi: Varsayılan P>=0.70 eşiğinde MEDIUM (~%2.2 yoğunluk, 3-4 hedef),
      eşik düşürüldüğünde (ör. P>=0.50) sınırda hasarlı binaların devreye girerek
      rotayı genişlettiği gerçekçi senaryo.
    """
    rng = np.random.default_rng(seed)
    records: List[Dict] = []

    # (scene_id, disaster_name, count, high_risk_count, borderline_count)
    n_palu = max(30, int(n_buildings * 0.35))
    n_mexico = max(60, n_buildings - n_palu)
    scenes = [
        ("palu_earthquake_0001_post_disaster", "palu-tsunami", n_palu, 10, 5),
        ("mexico_earthquake_0012_post_disaster", "mexico-earthquake", n_mexico, 3, 6),
    ]

    for scene_id, disaster_name, count, n_high, n_border in scenes:
        tiers = (
            ["high"] * min(n_high, count)
            + ["borderline"] * min(n_border, max(0, count - n_high))
            + ["low"] * max(0, count - n_high - n_border)
        )
        rng.shuffle(tiers)

        for j, tier in enumerate(tiers):
            if tier == "high":
                is_damaged = True
                damage_prob = float(rng.uniform(0.74, 0.98))
                # Meksika'da 3 binanın alan oranı ~%2.2 (MEDIUM) olacak şekilde makul bina boyutu
                w_lo, w_hi = (52, 82) if "mexico" in scene_id else (60, 128)
            elif tier == "borderline":
                is_damaged = False
                damage_prob = float(rng.uniform(0.50, 0.69))
                w_lo, w_hi = (55, 110)
            else:
                is_damaged = False
                damage_prob = float(rng.uniform(0.03, 0.42))
                w_lo, w_hi = (65, 125) if "mexico" in scene_id else (52, 115)

            width_px = int(rng.integers(w_lo, w_hi))
            height_px = int(rng.integers(w_lo, w_hi))
            area_px = round(float(width_px * height_px * rng.uniform(0.78, 0.96)), 2)

            records.append(
                {
                    "building_id": f"{scene_id}_b{j + 1:03d}",
                    "image_file": f"{'damaged' if is_damaged else 'undamaged'}/{scene_id}_b{j + 1:03d}.png",
                    "disaster_name": disaster_name,
                    "label": int(is_damaged),
                    "center_x": round(float(rng.uniform(80, 960)), 2),
                    "center_y": round(float(rng.uniform(80, 960)), 2),
                    "width_px": width_px,
                    "height_px": height_px,
                    "area_px": area_px,
                    "scene_id": scene_id,
                    "damage_prob": round(damage_prob, 4),
                }
            )

    return pd.DataFrame(records)


def print_agent_summary(
    scored_df: pd.DataFrame,
    regional_summaries: List[Dict],
    route_payload: Dict,
) -> None:
    """Arama-kurtarma komuta merkezi için özet ajan karar raporunu ekrana yazar."""
    print("\n" + "=" * 72)
    print("  AFET HASAR TESPİTİ VE ROTA PLANLAMA AJANI — OPERASYONEL RAPOR")
    print("=" * 72)
    print(f"Toplam Analiz Edilen Bina : {len(scored_df)}")
    print(
        f"Aktif Müdahale Adayı      : "
        f"{int(scored_df['is_intervention_candidate'].sum())} bina (P_hasar >= 0.70)"
    )

    print("\n--- Bölgesel Hasar Yoğunluğu (Siamese U-Net Eşik Uyarlaması) ---")
    for region in regional_summaries:
        print(
            f"  • {region['region_id']:<38} | "
            f"ρ = %{region['damage_density_pct']:>6.2f} | "
            f"Aday: {region['candidate_buildings']:>3}/{region['total_buildings']:<3} | "
            f"[{region['priority_code']}] {region['priority_label_tr']}"
        )

    print("\n--- Arama-Kurtarma Rota Planı (Risk-NN + 2-opt) ---")
    print(f"  Seçim Kapsamı      : {route_payload.get('selection_scope')}")
    print(
        f"  Başlangıç (Depot)  : "
        f"({route_payload['depot']['x']}, {route_payload['depot']['y']})"
    )
    print(f"  Toplam Durak       : {route_payload['total_stops']}")
    print(
        f"  Mesafe İyileştirme : "
        f"{route_payload['initial_distance']} -> {route_payload['optimized_distance']} "
        f"{route_payload['distance_unit']} (%{route_payload['distance_saved_pct']} kazanım)"
    )

    stops = route_payload.get("stops", [])
    if stops:
        print("\n  İlk 10 Müdahale Durağı:")
        for stop in stops[:10]:
            print(
                f"    {stop['order']:>2}. {stop['building_id']:<40} "
                f"({stop['center_x']:>6.1f}, {stop['center_y']:>6.1f}) | "
                f"P={stop['damage_prob']:.2f} | R={stop['risk_score']:.3f}"
            )
    print("=" * 72 + "\n")


def run_end_to_end_pipeline(
    raw_dir: Path = Path("data/raw"),
    cropped_dir: Path = Path("data/processed/cropped"),
    balanced_dir: Path = Path("data/processed/balanced"),
    model_path: Path = Path("models/mobilenetv2_damage_classifier.keras"),
    outputs_dir: Path = Path("data/outputs"),
    disaster_type: str = "earthquake",
    include_disasters: Optional[List[str]] = None,
    min_size: int = 50,
    max_area_multiplier: float = 6.0,
    prob_threshold: float = 0.70,
    low_density_threshold: float = 0.005,
    critical_density_threshold: float = 0.03,
    grid_size_px: Optional[int] = None,
    start_x: float = 0.0,
    start_y: float = 0.0,
    coord_mode: str = "euclidean",
    critical_only: bool = True,
    return_to_depot: bool = False,
    max_stops: Optional[int] = None,
    skip_crop: bool = False,
    skip_inference: bool = False,
    demo: bool = False,
) -> Dict:
    """Dört katmanlı karar destek ajanını uçtan uca çalıştırır."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    predictions_csv = outputs_dir / "predictions.csv"

    mod_prioritize = _load_module("prioritize_mod", "03_prioritize.py")
    mod_route = _load_module("route_planner_mod", "04_route_planner.py")

    if demo:
        logger.info("DEMO MODU: Sentetik deprem sahnesi ve hasar olasılıkları üretiliyor...")
        pred_df = create_demo_buildings_df()
        pred_df.to_csv(predictions_csv, index=False)
    elif skip_inference and predictions_csv.exists():
        logger.info("Çıkarım adımı atlandı; mevcut tahminler okunuyor: %s", predictions_csv)
    else:
        reviewed_csv = cropped_dir / "buildings_metadata_reviewed.csv"
        metadata_csv = reviewed_csv if reviewed_csv.exists() else (cropped_dir / "buildings_metadata.csv")

        # Katman 1: Veri Ayrıştırma ve Kırpma
        if not skip_crop or not metadata_csv.exists():
            logger.info("Katman 1 çalışıyor: Deprem sahnesi filtreleme ve bina kırpma...")
            mod_crop = _load_module("filter_and_crop_mod", "01_filter_and_crop.py")
            metadata_df = mod_crop.run_preprocessing(
                raw_dir=raw_dir,
                cropped_dir=cropped_dir,
                balanced_dir=balanced_dir,
                disaster_type=disaster_type,
                include_disasters=include_disasters,
                min_size=min_size,
                max_area_multiplier=max_area_multiplier,
                skip_balance=True,
            )
            if metadata_df.empty:
                raise RuntimeError(
                    "Katman 1 hiç bina üretemedi. `data/raw/` klasörünü kontrol edin "
                    "veya sistemi hızlıca test etmek için `--demo` bayrağını kullanın."
                )
        else:
            logger.info("Katman 1 atlandı; mevcut metaveri okunuyor: %s", metadata_csv)
            metadata_df = pd.read_csv(metadata_csv)

        # Katman 2: MobileNetV2 Çıkarım
        logger.info("Katman 2 çalışıyor: MobileNetV2 ile hasar olasılıkları kestiriliyor...")
        mod_train = _load_module("train_mobilenet_mod", "02_train_mobilenet.py")
        probs = mod_train.predict_building_patches(
            model_path=model_path,
            metadata_df=metadata_df,
            cropped_dir=cropped_dir,
        )
        pred_df = metadata_df.copy()
        pred_df["damage_prob"] = np.round(probs, 4)
        pred_df.to_csv(predictions_csv, index=False)
        logger.info("Tahminler kaydedildi: %s", predictions_csv)

    # Katman 3: Eşik Değer Tabanlı Risk Skorlama ve Bölgesel Önceliklendirme
    logger.info("Katman 3 çalışıyor: Bina risk skorları (R_i) ve bölgesel yoğunluk (ρ)...")
    scored_df, regional_summaries = mod_prioritize.run_prioritization(
        input_csv=predictions_csv,
        outputs_dir=outputs_dir,
        prob_column="damage_prob",
        prob_threshold=prob_threshold,
        low_density_threshold=low_density_threshold,
        critical_density_threshold=critical_density_threshold,
        grid_size_px=grid_size_px,
    )

    # Katman 4: Risk-Ağırlıklı En Yakın Komşu + 2-opt Rota Planlama
    logger.info("Katman 4 çalışıyor: Arama-kurtarma rota optimizasyonu ve harita çizimi...")
    route_payload = mod_route.plan_rescue_route(
        risk_df=scored_df,
        outputs_dir=outputs_dir,
        start_x=start_x,
        start_y=start_y,
        coord_mode=coord_mode,
        critical_only=critical_only,
        return_to_depot=return_to_depot,
        max_stops=max_stops,
    )

    print_agent_summary(scored_df, regional_summaries, route_payload)
    return {
        "predictions_csv": str(predictions_csv),
        "risk_scores_csv": str(outputs_dir / "risk_scores.csv"),
        "regional_summary_json": str(outputs_dir / "regional_summary.json"),
        "rescue_route_json": str(outputs_dir / "rescue_route.json"),
        "route_map_png": str(outputs_dir / "route_map.png"),
        "route_summary": route_payload,
    }


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Görüntü Tabanlı Afet Hasar Tespiti ve Rota Planlama Ajanı (Uçtan Uca Akış)."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--cropped-dir", type=Path, default=Path("data/processed/cropped"))
    parser.add_argument("--balanced-dir", type=Path, default=Path("data/processed/balanced"))
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/mobilenetv2_damage_classifier.keras"),
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("data/outputs"))
    parser.add_argument("--disaster-type", type=str, default="earthquake")
    parser.add_argument(
        "--include-disasters",
        type=str,
        default="",
        help="Virgülle ayrılmış ek afet olay adları (ör. palu-tsunami)",
    )
    parser.add_argument("--min-size", type=int, default=50)
    parser.add_argument("--max-area-multiplier", type=float, default=6.0)
    parser.add_argument("--prob-threshold", type=float, default=0.70)
    parser.add_argument("--low-density-threshold", type=float, default=0.005)
    parser.add_argument("--critical-density-threshold", type=float, default=0.03)
    parser.add_argument("--grid-size-px", type=int, default=None)
    parser.add_argument("--start-x", type=float, default=0.0)
    parser.add_argument("--start-y", type=float, default=0.0)
    parser.add_argument("--coord-mode", choices=("euclidean", "haversine"), default="euclidean")
    parser.add_argument("--all-regions", action="store_true")
    parser.add_argument("--return-to-depot", action="store_true")
    parser.add_argument("--max-stops", type=int, default=None)
    parser.add_argument(
        "--skip-crop",
        action="store_true",
        help="Mevcut `buildings_metadata.csv` dosyasını kullanarak Katman 1'i atla",
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Mevcut `data/outputs/predictions.csv` dosyasını kullanarak yalnızca Katman 3 ve 4'ü yeniden çalıştır",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Sentetik deprem sahnesi ile model/ham veri olmadan tüm karar ve rota akışını test et",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    extra_disasters = [x.strip() for x in args.include_disasters.split(",") if x.strip()]
    run_end_to_end_pipeline(
        raw_dir=args.raw_dir,
        cropped_dir=args.cropped_dir,
        balanced_dir=args.balanced_dir,
        model_path=args.model_path,
        outputs_dir=args.outputs_dir,
        disaster_type=args.disaster_type,
        include_disasters=extra_disasters,
        min_size=args.min_size,
        max_area_multiplier=args.max_area_multiplier,
        prob_threshold=args.prob_threshold,
        low_density_threshold=args.low_density_threshold,
        critical_density_threshold=args.critical_density_threshold,
        grid_size_px=args.grid_size_px,
        start_x=args.start_x,
        start_y=args.start_y,
        coord_mode=args.coord_mode,
        critical_only=not args.all_regions,
        return_to_depot=args.return_to_depot,
        max_stops=args.max_stops,
        skip_crop=args.skip_crop,
        skip_inference=args.skip_inference,
        demo=args.demo,
    )


if __name__ == "__main__":
    main()
