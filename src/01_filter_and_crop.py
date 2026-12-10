"""Katman 1 — Veri Ayrıştırma, Kalite Filtreleme, Görsel İnceleme ve Sınıf Dengeleme.

xBD (xView2) afet sonrası uydu görüntüleri ve JSON poligon etiketlerinden:
1. `metadata.disaster_type == "earthquake"` olan sahneleri (ve opsiyonel olarak
   `--include-disasters` ile belirtilen ek deprem/tsunami olaylarını, ör. `palu-tsunami`)
   otomatik filtreler.
2. `features.xy` altındaki WKT poligonlarını ayrıştırır ve sınırlayıcı kutu (bbox) ile
   Shoelace poligon alanını hesaplar.
3. Veri kalitesi filtreleri uygular ve elenme sebeplerini kaydeder:
   - Minimum boyut: `width_px >= 50` ve `height_px >= 50`
   - En/boy oranı sınırı: `max(w/h, h/w) <= max_aspect_ratio` (varsayılan 4.0)
   - Aykırı büyük alan filtresi: `area_px <= median_area * 6` ve `area_px <= max_area_px`
4. Etiket eşlemesi yapar:
   - `destroyed`, `major-damage` -> `damaged` (1)
   - `no-damage` -> `undamaged` (0)
   - `minor-damage`, `un-classified` hariç tutulur.
5. Kırpılan bina yamalarını `data/processed/cropped/` altına kaydeder,
   `buildings_metadata.csv`, `filtering_stats.json` ve `rejected_buildings.csv` üretir.
6. Görsel kalite denetimi için `data/processed/review_damaged_grid.png` iletişim levhası ve
   `data/processed/review_manifest.csv` listesi üretir; ayıklanan ID/manifest bilgisine göre
   `data/processed/balanced/` (train/val/test 70/15/15) setini yeniden oluşturabilir.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Etiket eşleme tablosu (minor-damage ve un-classified bilinçli olarak hariç tutulur)
SUBTYPE_TO_LABEL: Dict[str, int] = {
    "destroyed": 1,
    "major-damage": 1,
    "no-damage": 0,
}

LABEL_TO_CLASS_NAME: Dict[int, str] = {
    0: "undamaged",
    1: "damaged",
}

METADATA_COLUMNS: List[str] = [
    "building_id",
    "image_file",
    "disaster_name",
    "label",
    "center_x",
    "center_y",
    "width_px",
    "height_px",
    "area_px",
    "scene_id",
]

REJECTED_COLUMNS: List[str] = [
    "building_id",
    "disaster_name",
    "scene_id",
    "subtype",
    "width_px",
    "height_px",
    "area_px",
    "reason",
]

_COORD_PAIR_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
_RING_RE = re.compile(r"\(([^()]+)\)")


@dataclass
class BuildingCandidate:
    """Kırpma öncesi filtrelenecek bina adayı."""

    building_id: str
    disaster_name: str
    scene_id: str
    source_image_path: Path
    label: int
    subtype: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    center_x: float
    center_y: float
    width_px: int
    height_px: int
    area_px: float


def parse_wkt_polygon(wkt: str) -> List[Tuple[float, float]]:
    """WKT POLYGON / MULTIPOLYGON string'inden dış halka (x, y) koordinatlarını çıkarır."""
    if not wkt or not isinstance(wkt, str):
        return []

    rings = _RING_RE.findall(wkt)
    if not rings:
        return []

    best_coords: List[Tuple[float, float]] = []
    best_area = -1.0
    for ring_str in rings:
        coords = [(float(x), float(y)) for x, y in _COORD_PAIR_RE.findall(ring_str)]
        if len(coords) < 3:
            continue
        area = compute_polygon_area(coords)
        if area > best_area:
            best_area = area
            best_coords = coords

    return best_coords


def compute_polygon_area(coords: Sequence[Tuple[float, float]]) -> float:
    """Shoelace (Gauss alan) formülü ile poligon piksel alanını hesaplar."""
    n = len(coords)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = coords[i]
        x2, y2 = coords[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def resolve_image_path(json_path: Path, metadata: Dict, raw_dir: Path) -> Optional[Path]:
    """xBD JSON etiketine karşılık gelen uydu görüntüsü dosyasını bulur."""
    candidate_names: List[str] = []
    img_name = metadata.get("img_name")
    if img_name:
        candidate_names.append(img_name)

    stem = json_path.stem
    for ext in (".png", ".tif", ".tiff", ".jpg", ".jpeg"):
        candidate_names.append(f"{stem}{ext}")

    search_dirs: List[Path] = [
        json_path.parent,
        json_path.parent.parent / "images",
        raw_dir / "images",
        raw_dir,
    ]

    for directory in search_dirs:
        if not directory.exists():
            continue
        for name in candidate_names:
            candidate = directory / name
            if candidate.is_file():
                return candidate

    for name in candidate_names:
        matches = list(raw_dir.rglob(name))
        if matches:
            return matches[0]

    return None


def collect_earthquake_candidates(
    raw_dir: Path,
    disaster_type: str = "earthquake",
    include_disasters: Optional[Sequence[str]] = None,
    min_size: int = 50,
    max_area_multiplier: float = 6.0,
    max_aspect_ratio: float = 4.0,
    max_area_px: float = 150000.0,
) -> Tuple[List[BuildingCandidate], Dict[str, object], List[Dict[str, object]]]:
    """Ham xBD JSON dosyalarını tarar, deprem sahnelerini ve kaliteli bina adaylarını seçer."""
    json_files = sorted(raw_dir.rglob("*.json"))
    extra_disasters: Set[str] = {
        d.strip().lower() for d in (include_disasters or []) if d and d.strip()
    }

    stats: Dict[str, object] = {
        "total_json_files": len(json_files),
        "matched_scenes": 0,
        "skipped_non_matching_disaster": 0,
        "skipped_pre_disaster_or_empty": 0,
        "skipped_missing_image": 0,
        "total_polygons_seen": 0,
        "skipped_excluded_subtype": 0,
        "skipped_invalid_wkt": 0,
        "skipped_small_size": 0,
        "skipped_aspect_ratio": 0,
        "skipped_large_area_outlier": 0,
        "visually_excluded": 0,
        "kept_buildings": 0,
        "kept_damaged": 0,
        "kept_undamaged": 0,
        "min_size_px": min_size,
        "max_area_multiplier": max_area_multiplier,
        "max_aspect_ratio": max_aspect_ratio,
        "max_area_px": max_area_px,
        "median_area_px": 0.0,
        "effective_max_area_px": 0.0,
    }

    rejected_records: List[Dict[str, object]] = []
    size_filtered_candidates: List[BuildingCandidate] = []

    for json_path in json_files:
        try:
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("JSON okunamadı (%s): %s", json_path, exc)
            continue

        metadata = data.get("metadata", {})
        scene_disaster_type = str(metadata.get("disaster_type", "")).strip().lower()
        scene_disaster_name = str(metadata.get("disaster", "")).strip().lower()

        is_target_disaster = (
            scene_disaster_type == disaster_type.lower()
            or scene_disaster_name in extra_disasters
        )
        if not is_target_disaster:
            stats["skipped_non_matching_disaster"] = int(stats["skipped_non_matching_disaster"]) + 1
            continue

        features_xy = data.get("features", {}).get("xy", [])
        if not features_xy:
            stats["skipped_pre_disaster_or_empty"] = int(stats["skipped_pre_disaster_or_empty"]) + 1
            continue

        # Afet öncesi (pre-disaster) sahnelerde subtype bulunmaz; hızlı kontrol
        has_any_subtype = any(
            bool(feat.get("properties", {}).get("subtype")) for feat in features_xy
        )
        if not has_any_subtype:
            stats["skipped_pre_disaster_or_empty"] = int(stats["skipped_pre_disaster_or_empty"]) + 1
            continue

        img_path = resolve_image_path(json_path, metadata, raw_dir)
        if img_path is None:
            logger.warning("Görüntü dosyası bulunamadı, sahne atlanıyor: %s", json_path.name)
            stats["skipped_missing_image"] = int(stats["skipped_missing_image"]) + 1
            continue

        stats["matched_scenes"] = int(stats["matched_scenes"]) + 1
        disaster_name = str(metadata.get("disaster", "unknown_earthquake"))
        scene_id = json_path.stem

        for idx, feature in enumerate(features_xy):
            stats["total_polygons_seen"] = int(stats["total_polygons_seen"]) + 1
            props = feature.get("properties", {})
            subtype = str(props.get("subtype", "")).strip().lower()
            uid = str(props.get("uid", f"b{idx:05d}"))
            building_id = f"{scene_id}_{uid}"

            if subtype not in SUBTYPE_TO_LABEL:
                stats["skipped_excluded_subtype"] = int(stats["skipped_excluded_subtype"]) + 1
                continue

            coords = parse_wkt_polygon(feature.get("wkt", ""))
            if len(coords) < 3:
                stats["skipped_invalid_wkt"] = int(stats["skipped_invalid_wkt"]) + 1
                rejected_records.append(
                    {
                        "building_id": building_id,
                        "disaster_name": disaster_name,
                        "scene_id": scene_id,
                        "subtype": subtype,
                        "width_px": 0,
                        "height_px": 0,
                        "area_px": 0.0,
                        "reason": "invalid_wkt",
                    }
                )
                continue

            xs = [pt[0] for pt in coords]
            ys = [pt[1] for pt in coords]
            xmin, xmax = int(np.floor(min(xs))), int(np.ceil(max(xs)))
            ymin, ymax = int(np.floor(min(ys))), int(np.ceil(max(ys)))

            width_px = xmax - xmin
            height_px = ymax - ymin
            area_px = compute_polygon_area(coords)
            if area_px <= 0:
                area_px = float(max(0, width_px) * max(0, height_px))

            if width_px < min_size or height_px < min_size:
                stats["skipped_small_size"] = int(stats["skipped_small_size"]) + 1
                rejected_records.append(
                    {
                        "building_id": building_id,
                        "disaster_name": disaster_name,
                        "scene_id": scene_id,
                        "subtype": subtype,
                        "width_px": width_px,
                        "height_px": height_px,
                        "area_px": round(float(area_px), 2),
                        "reason": f"small_size_lt_{min_size}px",
                    }
                )
                continue

            aspect_ratio = max(width_px / max(1, height_px), height_px / max(1, width_px))
            if max_aspect_ratio > 0 and aspect_ratio > max_aspect_ratio:
                stats["skipped_aspect_ratio"] = int(stats["skipped_aspect_ratio"]) + 1
                rejected_records.append(
                    {
                        "building_id": building_id,
                        "disaster_name": disaster_name,
                        "scene_id": scene_id,
                        "subtype": subtype,
                        "width_px": width_px,
                        "height_px": height_px,
                        "area_px": round(float(area_px), 2),
                        "reason": f"aspect_ratio_gt_{max_aspect_ratio:.1f}",
                    }
                )
                continue

            size_filtered_candidates.append(
                BuildingCandidate(
                    building_id=building_id,
                    disaster_name=disaster_name,
                    scene_id=scene_id,
                    source_image_path=img_path,
                    label=SUBTYPE_TO_LABEL[subtype],
                    subtype=subtype,
                    xmin=xmin,
                    ymin=ymin,
                    xmax=xmax,
                    ymax=ymax,
                    center_x=float((xmin + xmax) / 2.0),
                    center_y=float((ymin + ymax) / 2.0),
                    width_px=width_px,
                    height_px=height_px,
                    area_px=round(float(area_px), 2),
                )
            )

    if not size_filtered_candidates:
        return [], stats, rejected_records

    # Aykırı büyük alan filtresi: min(medyan_alan * max_area_multiplier, max_area_px)
    areas = [c.area_px for c in size_filtered_candidates]
    median_area = float(statistics.median(areas))
    effective_max_area = median_area * max_area_multiplier
    if max_area_px > 0:
        effective_max_area = min(effective_max_area, max_area_px)

    stats["median_area_px"] = round(median_area, 2)
    stats["effective_max_area_px"] = round(effective_max_area, 2)

    logger.info(
        "Medyan bina alanı: %.2f px² | Üst alan sınırı (min(medyan x %.1f, %.0f)): %.2f px²",
        median_area,
        max_area_multiplier,
        max_area_px,
        effective_max_area,
    )

    final_candidates: List[BuildingCandidate] = []
    for candidate in size_filtered_candidates:
        if candidate.area_px > effective_max_area:
            stats["skipped_large_area_outlier"] = int(stats["skipped_large_area_outlier"]) + 1
            rejected_records.append(
                {
                    "building_id": candidate.building_id,
                    "disaster_name": candidate.disaster_name,
                    "scene_id": candidate.scene_id,
                    "subtype": candidate.subtype,
                    "width_px": candidate.width_px,
                    "height_px": candidate.height_px,
                    "area_px": candidate.area_px,
                    "reason": "large_area_outlier",
                }
            )
            continue
        final_candidates.append(candidate)

    stats["kept_buildings"] = len(final_candidates)
    stats["kept_damaged"] = sum(1 for c in final_candidates if c.label == 1)
    stats["kept_undamaged"] = sum(1 for c in final_candidates if c.label == 0)
    return final_candidates, stats, rejected_records


def crop_and_save_buildings(
    candidates: Sequence[BuildingCandidate],
    cropped_dir: Path,
    padding: int = 0,
    min_size: int = 50,
    clean_existing: bool = True,
) -> pd.DataFrame:
    """Filtrelenmiş bina adaylarını uydu görüntülerinden kırpar ve metaveri tablosu üretir."""
    if clean_existing and cropped_dir.exists():
        for class_name in LABEL_TO_CLASS_NAME.values():
            class_dir = cropped_dir / class_name
            if class_dir.exists():
                shutil.rmtree(class_dir)

    cropped_dir.mkdir(parents=True, exist_ok=True)
    for class_name in LABEL_TO_CLASS_NAME.values():
        (cropped_dir / class_name).mkdir(parents=True, exist_ok=True)

    by_image: Dict[Path, List[BuildingCandidate]] = {}
    for c in candidates:
        by_image.setdefault(c.source_image_path, []).append(c)

    records: List[Dict[str, object]] = []

    for img_path, scene_candidates in by_image.items():
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            logger.warning("Görüntü OpenCV ile açılamadı: %s", img_path)
            continue

        img_h, img_w = image.shape[:2]

        for c in scene_candidates:
            x1 = max(0, c.xmin - padding)
            y1 = max(0, c.ymin - padding)
            x2 = min(img_w, c.xmax + padding)
            y2 = min(img_h, c.ymax + padding)

            crop_w = x2 - x1
            crop_h = y2 - y1
            if crop_w < min_size or crop_h < min_size:
                continue

            patch = image[y1:y2, x1:x2]
            if patch.size == 0:
                continue

            class_name = LABEL_TO_CLASS_NAME[c.label]
            rel_image_file = f"{class_name}/{c.building_id}.png"
            out_path = cropped_dir / rel_image_file
            cv2.imwrite(str(out_path), patch)

            records.append(
                {
                    "building_id": c.building_id,
                    "image_file": rel_image_file,
                    "disaster_name": c.disaster_name,
                    "label": c.label,
                    "center_x": round(c.center_x, 2),
                    "center_y": round(c.center_y, 2),
                    "width_px": int(crop_w),
                    "height_px": int(crop_h),
                    "area_px": round(c.area_px, 2),
                    "scene_id": c.scene_id,
                }
            )

    metadata_df = pd.DataFrame(records, columns=METADATA_COLUMNS)
    metadata_csv = cropped_dir / "buildings_metadata.csv"
    metadata_df.to_csv(metadata_csv, index=False)
    logger.info(
        "Kırpma tamamlandı: %d bina yaması kaydedildi (damaged=%d, undamaged=%d) -> %s",
        len(metadata_df),
        int((metadata_df["label"] == 1).sum()) if not metadata_df.empty else 0,
        int((metadata_df["label"] == 0).sum()) if not metadata_df.empty else 0,
        metadata_csv,
    )
    return metadata_df


def generate_review_grid(
    metadata_df: pd.DataFrame,
    cropped_dir: Path,
    output_image: Path,
    target_label: int = 1,
    max_items: int = 100,
    cols: int = 5,
    title: str = "Hasarlı (Damaged) Bina Yamaları — Görsel Kalite Denetimi",
) -> pd.DataFrame:
    """Seçilen sınıfa ait kırpılmış bina yamalarını numaralı iletişim levhası olarak çizer."""
    subset = metadata_df[metadata_df["label"] == target_label].reset_index(drop=True)
    if max_items > 0 and len(subset) > max_items:
        subset = subset.head(max_items).reset_index(drop=True)

    output_image.parent.mkdir(parents=True, exist_ok=True)
    if subset.empty:
        logger.warning(
            "Görsel inceleme ızgarası için sınıf %d kaydı bulunamadı: %s",
            target_label,
            output_image,
        )
        return subset

    n_items = len(subset)
    n_cols = max(1, min(cols, n_items))
    n_rows = int(math.ceil(n_items / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.1, n_rows * 3.3))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx >= n_items:
            ax.axis("off")
            continue

        row = subset.iloc[idx]
        img_path = cropped_dir / str(row["image_file"])
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is not None:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
        else:
            ax.text(0.5, 0.5, "Görsel yok", ha="center", va="center")

        short_id = str(row["building_id"])[-12:]
        ax.set_title(
            f"#{idx + 1} | ..{short_id}\n{int(row['width_px'])}x{int(row['height_px'])}px | "
            f"{float(row['area_px']):.0f}px²",
            fontsize=8.5,
            pad=4,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"{title} (Toplam: {n_items})", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_image, dpi=150)
    plt.close(fig)
    logger.info("Görsel inceleme ızgarası kaydedildi: %s (%d bina)", output_image, n_items)
    return subset


def generate_review_artifacts(
    metadata_df: pd.DataFrame,
    cropped_dir: Path,
    processed_dir: Path,
    max_damaged_grid: int = 100,
    max_undamaged_grid: int = 25,
    random_state: int = 42,
) -> Path:
    """Damaged/undamaged iletişim levhalarını ve düzenlenebilir review_manifest.csv dosyasını üretir."""
    damaged_shown = generate_review_grid(
        metadata_df=metadata_df,
        cropped_dir=cropped_dir,
        output_image=processed_dir / "review_damaged_grid.png",
        target_label=1,
        max_items=max_damaged_grid,
        cols=5,
        title="Hasarlı (Damaged) Bina Yamaları — Görsel Kalite Denetimi",
    )

    undamaged_df = metadata_df[metadata_df["label"] == 0]
    if not undamaged_df.empty:
        sample_n = min(max_undamaged_grid, len(undamaged_df))
        undamaged_sample = undamaged_df.sample(n=sample_n, random_state=random_state)
        generate_review_grid(
            metadata_df=undamaged_sample,
            cropped_dir=cropped_dir,
            output_image=processed_dir / "review_undamaged_grid.png",
            target_label=0,
            max_items=sample_n,
            cols=5,
            title="Hasarsız (Undamaged) Örnek Bina Yamaları — Görsel Denetim",
        )

    manifest_rows: List[Dict[str, object]] = []
    grid_index_map = {
        str(row["building_id"]): idx + 1 for idx, row in damaged_shown.iterrows()
    }
    for _, row in metadata_df.iterrows():
        b_id = str(row["building_id"])
        lbl = int(row["label"])
        manifest_rows.append(
            {
                "grid_index": grid_index_map.get(b_id, ""),
                "building_id": b_id,
                "image_file": row["image_file"],
                "label": lbl,
                "class_name": LABEL_TO_CLASS_NAME[lbl],
                "disaster_name": row["disaster_name"],
                "width_px": int(row["width_px"]),
                "height_px": int(row["height_px"]),
                "area_px": float(row["area_px"]),
                "keep": 1,
                "review_note": "",
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = processed_dir / "review_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    logger.info(
        "Görsel ayıklama manifesti oluşturuldu: %s "
        "(Hatalı kayıtları ayıklamak için 'keep' kolonunu 0 yapıp --apply-review-manifest ile yeniden çalıştırın.)",
        manifest_path,
    )
    return manifest_path


def load_excluded_ids(
    exclude_ids_file: Optional[Path] = None,
    review_manifest_path: Optional[Path] = None,
) -> Set[str]:
    """Metin listesinden veya review_manifest.csv (keep == 0) dosyasından ayıklanacak ID'leri okur."""
    excluded: Set[str] = set()

    if exclude_ids_file is not None and exclude_ids_file.exists():
        for line in exclude_ids_file.read_text(encoding="utf-8").splitlines():
            item = line.strip()
            if not item or item.startswith("#"):
                continue
            excluded.add(item)
            excluded.add(Path(item).stem)

    if review_manifest_path is not None and review_manifest_path.exists():
        manifest_df = pd.read_csv(review_manifest_path)
        if "keep" in manifest_df.columns and "building_id" in manifest_df.columns:
            dropped = manifest_df[manifest_df["keep"].fillna(1).astype(int) == 0]
            for _, row in dropped.iterrows():
                excluded.add(str(row["building_id"]))
                if "image_file" in dropped.columns and pd.notna(row["image_file"]):
                    excluded.add(str(row["image_file"]))
                    excluded.add(Path(str(row["image_file"])).stem)

    return excluded


def apply_visual_exclusions(
    metadata_df: pd.DataFrame,
    excluded_ids: Set[str],
) -> Tuple[pd.DataFrame, int]:
    """Görsel incelemede ayıklanan bina ID/dosyalarını metaveriden çıkarır."""
    if not excluded_ids or metadata_df.empty:
        return metadata_df, 0

    def _is_excluded(row: pd.Series) -> bool:
        b_id = str(row["building_id"])
        img_file = str(row["image_file"])
        return (
            b_id in excluded_ids
            or img_file in excluded_ids
            or Path(img_file).name in excluded_ids
            or Path(img_file).stem in excluded_ids
        )

    mask = metadata_df.apply(_is_excluded, axis=1)
    n_excluded = int(mask.sum())
    if n_excluded > 0:
        logger.info("Görsel kalite kontrolü ile %d bina kaydı ayıklandı.", n_excluded)
    return metadata_df.loc[~mask].reset_index(drop=True), n_excluded


def balance_and_split_dataset(
    metadata_df: pd.DataFrame,
    cropped_dir: Path,
    balanced_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    clean_existing: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Veri setini sınıflara göre dengeler ve train/val/test (70/15/15) olarak böler."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio toplamı 1.0 olmalıdır.")

    if metadata_df.empty:
        raise ValueError("Dengelenecek bina verisi bulunamadı (metadata_df boş).")

    damaged_df = metadata_df[metadata_df["label"] == 1]
    undamaged_df = metadata_df[metadata_df["label"] == 0]

    n_damaged = len(damaged_df)
    n_undamaged = len(undamaged_df)
    if n_damaged == 0 or n_undamaged == 0:
        raise ValueError(
            f"Sınıf dengeleme için her iki sınıftan da örnek gerekir. "
            f"Bulunan: damaged={n_damaged}, undamaged={n_undamaged}"
        )

    min_count = min(n_damaged, n_undamaged)
    logger.info(
        "Sınıf dengeleme: damaged=%d, undamaged=%d -> sınıf başına %d örnek seçiliyor.",
        n_damaged,
        n_undamaged,
        min_count,
    )

    balanced_df = pd.concat(
        [
            damaged_df.sample(n=min_count, random_state=random_state),
            undamaged_df.sample(n=min_count, random_state=random_state),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Stratified train / (val + test) bölümü — az örnekli durumlarda güvenli fallback
    temp_ratio = val_ratio + test_ratio
    can_stratify_first = min_count >= 4 and int(round(len(balanced_df) * temp_ratio)) >= 4

    if can_stratify_first:
        train_df, temp_df = train_test_split(
            balanced_df,
            test_size=temp_ratio,
            stratify=balanced_df["label"],
            random_state=random_state,
        )
        relative_test_ratio = test_ratio / temp_ratio
        temp_counts = temp_df["label"].value_counts()
        can_stratify_second = len(temp_counts) == 2 and int(temp_counts.min()) >= 2
        val_df, test_df = train_test_split(
            temp_df,
            test_size=relative_test_ratio,
            stratify=temp_df["label"] if can_stratify_second else None,
            random_state=random_state,
        )
    else:
        logger.warning(
            "Sınıf başına örnek sayısı (%d) tam stratified 70/15/15 bölme için düşük; "
            "güvenli basit bölme (fallback) uygulanıyor.",
            min_count,
        )
        train_df, temp_df = train_test_split(
            balanced_df,
            test_size=max(2, int(round(len(balanced_df) * temp_ratio))),
            random_state=random_state,
        )
        if len(temp_df) >= 2:
            val_df, test_df = train_test_split(
                temp_df, test_size=0.5, random_state=random_state
            )
        else:
            val_df = temp_df.copy()
            test_df = temp_df.copy()

    splits = {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }

    if clean_existing and balanced_dir.exists():
        for split_name in ("train", "val", "test"):
            split_path = balanced_dir / split_name
            if split_path.exists():
                shutil.rmtree(split_path)

    balanced_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in splits.items():
        for class_name in LABEL_TO_CLASS_NAME.values():
            (balanced_dir / split_name / class_name).mkdir(parents=True, exist_ok=True)

        for _, row in split_df.iterrows():
            src_file = cropped_dir / str(row["image_file"])
            class_name = LABEL_TO_CLASS_NAME[int(row["label"])]
            dst_file = balanced_dir / split_name / class_name / Path(str(row["image_file"])).name
            if src_file.exists():
                shutil.copy2(src_file, dst_file)

        split_csv = balanced_dir / f"{split_name}_metadata.csv"
        split_df.to_csv(split_csv, index=False)
        logger.info(
            "Bölüm '%s': toplam=%d (damaged=%d, undamaged=%d) -> %s",
            split_name,
            len(split_df),
            int((split_df["label"] == 1).sum()),
            int((split_df["label"] == 0).sum()),
            split_csv,
        )

    return splits


def save_filtering_audit(
    processed_dir: Path,
    stats: Dict[str, object],
    rejected_records: Optional[List[Dict[str, object]]] = None,
) -> None:
    """Filtreleme istatistiklerini ve elenen bina özetini diske kaydeder."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    stats_path = processed_dir / "filtering_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    logger.info("Filtreleme raporu kaydedildi: %s", stats_path)

    if rejected_records is not None:
        rej_path = processed_dir / "rejected_buildings.csv"
        pd.DataFrame(rejected_records, columns=REJECTED_COLUMNS).to_csv(rej_path, index=False)
        logger.info("Elenen bina kayıtları kaydedildi: %s (%d kayıt)", rej_path, len(rejected_records))


def run_preprocessing(
    raw_dir: Path,
    cropped_dir: Path,
    balanced_dir: Path,
    disaster_type: str = "earthquake",
    include_disasters: Optional[Sequence[str]] = None,
    min_size: int = 50,
    max_area_multiplier: float = 6.0,
    max_aspect_ratio: float = 4.0,
    max_area_px: float = 150000.0,
    padding: int = 0,
    skip_balance: bool = False,
    skip_review_grid: bool = False,
    exclude_ids_file: Optional[Path] = None,
    apply_review_manifest: bool = False,
    rebuild_balanced_only: bool = False,
    random_state: int = 42,
) -> pd.DataFrame:
    """Katman 1 uçtan uca veri ayrıştırma, filtreleme, kırpma, görsel inceleme ve dengeleme akışı."""
    processed_dir = cropped_dir.parent
    stats_path = processed_dir / "filtering_stats.json"
    manifest_path = processed_dir / "review_manifest.csv"

    if rebuild_balanced_only:
        metadata_csv = cropped_dir / "buildings_metadata.csv"
        if not metadata_csv.exists():
            raise FileNotFoundError(
                f"--rebuild-balanced-only için mevcut metaveri bulunamadı: {metadata_csv}"
            )
        metadata_df = pd.read_csv(metadata_csv)
        stats: Dict[str, object] = (
            json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        )
        rejected_records = None
    else:
        candidates, stats, rejected_records = collect_earthquake_candidates(
            raw_dir=raw_dir,
            disaster_type=disaster_type,
            include_disasters=include_disasters,
            min_size=min_size,
            max_area_multiplier=max_area_multiplier,
            max_aspect_ratio=max_aspect_ratio,
            max_area_px=max_area_px,
        )
        logger.info("Filtreleme istatistikleri: %s", json.dumps(stats, ensure_ascii=False))

        if not candidates:
            save_filtering_audit(processed_dir, stats, rejected_records)
            logger.warning(
                "Kriterlere uyan bina adayı bulunamadı. `data/raw/` klasörüne xBD deprem "
                "JSON ve görüntü dosyalarının eklendiğinden emin olun."
            )
            return pd.DataFrame(columns=METADATA_COLUMNS)

        metadata_df = crop_and_save_buildings(
            candidates=candidates,
            cropped_dir=cropped_dir,
            padding=padding,
            min_size=min_size,
        )

    # Görsel ayıklama (varsa exclude listesi veya review_manifest.csv keep==0)
    excluded_ids = load_excluded_ids(
        exclude_ids_file=exclude_ids_file,
        review_manifest_path=manifest_path if apply_review_manifest else None,
    )
    filtered_df, n_visually_excluded = apply_visual_exclusions(metadata_df, excluded_ids)
    stats["visually_excluded"] = n_visually_excluded
    stats["final_buildings_after_review"] = len(filtered_df)
    stats["final_damaged"] = int((filtered_df["label"] == 1).sum()) if not filtered_df.empty else 0
    stats["final_undamaged"] = int((filtered_df["label"] == 0).sum()) if not filtered_df.empty else 0

    if n_visually_excluded > 0:
        filtered_csv = cropped_dir / "buildings_metadata_reviewed.csv"
        filtered_df.to_csv(filtered_csv, index=False)
        logger.info("Görsel ayıklama sonrası metaveri kaydedildi: %s", filtered_csv)

    save_filtering_audit(processed_dir, stats, rejected_records)

    # Görsel inceleme iletişim levhası ve manifest üretimi
    if not skip_review_grid and not filtered_df.empty and not rebuild_balanced_only:
        generate_review_artifacts(
            metadata_df=filtered_df,
            cropped_dir=cropped_dir,
            processed_dir=processed_dir,
            random_state=random_state,
        )

    # Sınıf dengeleme ve 70/15/15 train/val/test bölme
    if not skip_balance and not filtered_df.empty:
        n_damaged = int((filtered_df["label"] == 1).sum())
        n_undamaged = int((filtered_df["label"] == 0).sum())
        if min(n_damaged, n_undamaged) >= 4:
            balance_and_split_dataset(
                metadata_df=filtered_df,
                cropped_dir=cropped_dir,
                balanced_dir=balanced_dir,
                random_state=random_state,
            )
        else:
            logger.warning(
                "Stratified 70/15/15 bölme için yeterli örnek yok "
                "(damaged=%d, undamaged=%d, en az 4 gerekli). "
                "Ek deprem sahneleri ekleyin (ör. --include-disasters palu-tsunami). "
                "Dengeleme adımı güvenli şekilde atlandı.",
                n_damaged,
                n_undamaged,
            )

    return filtered_df


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="xBD deprem sahnelerini filtreler, 50px+ bina yamalarını kırpar, "
        "görsel inceleme ızgarası üretir ve dengeler."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Ham xBD dizini")
    parser.add_argument(
        "--cropped-dir",
        type=Path,
        default=Path("data/processed/cropped"),
        help="Kırpılan bina yamaları çıktı dizini",
    )
    parser.add_argument(
        "--balanced-dir",
        type=Path,
        default=Path("data/processed/balanced"),
        help="Dengelenmiş train/val/test çıktı dizini",
    )
    parser.add_argument("--disaster-type", type=str, default="earthquake", help="Hedef afet türü")
    parser.add_argument(
        "--include-disasters",
        type=str,
        default="",
        help="Virgülle ayrılmış ek afet olay adları (ör. palu-tsunami)",
    )
    parser.add_argument("--min-size", type=int, default=50, help="Minimum genişlik/yükseklik (px)")
    parser.add_argument(
        "--max-area-multiplier",
        type=float,
        default=6.0,
        help="Medyan alanın kaç katı üzerindeki aykırı poligonların eleneceği",
    )
    parser.add_argument(
        "--max-aspect-ratio",
        type=float,
        default=4.0,
        help="Maksimum en/boy oranı (ör. aşırı ince/hatalı poligonları elemek için)",
    )
    parser.add_argument(
        "--max-area-px",
        type=float,
        default=150000.0,
        help="Mutlak maksimum poligon alanı üst sınırı (px²)",
    )
    parser.add_argument("--padding", type=int, default=0, help="Kırpma kenar boşluğu (px)")
    parser.add_argument("--skip-balance", action="store_true", help="Sınıf dengeleme adımını atla")
    parser.add_argument(
        "--skip-review-grid",
        action="store_true",
        help="Görsel inceleme ızgarası (review_damaged_grid.png) üretimini atla",
    )
    parser.add_argument(
        "--exclude-ids-file",
        type=Path,
        default=None,
        help="Görsel incelemede elenecek building_id veya dosya adlarını içeren metin dosyası",
    )
    parser.add_argument(
        "--apply-review-manifest",
        action="store_true",
        help="data/processed/review_manifest.csv içinde keep=0 işaretli kayıtları ayıkla",
    )
    parser.add_argument(
        "--rebuild-balanced-only",
        action="store_true",
        help="Yeniden kırpma yapmadan mevcut cropped/ ve ayıklama listesiyle balanced/ setini yeniden kur",
    )
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    extra_disasters = [x.strip() for x in args.include_disasters.split(",") if x.strip()]
    run_preprocessing(
        raw_dir=args.raw_dir,
        cropped_dir=args.cropped_dir,
        balanced_dir=args.balanced_dir,
        disaster_type=args.disaster_type,
        include_disasters=extra_disasters,
        min_size=args.min_size,
        max_area_multiplier=args.max_area_multiplier,
        max_aspect_ratio=args.max_aspect_ratio,
        max_area_px=args.max_area_px,
        padding=args.padding,
        skip_balance=args.skip_balance,
        skip_review_grid=args.skip_review_grid,
        exclude_ids_file=args.exclude_ids_file,
        apply_review_manifest=args.apply_review_manifest,
        rebuild_balanced_only=args.rebuild_balanced_only,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
