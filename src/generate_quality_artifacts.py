"""Veri Kalitesi ve Görsel Ayıklama artefaktlarını doğrulayan / üreten yardımcı betik.

`src/dashboard.py` içindeki "Veri Kalitesi ve Ayıklama" sekmesinin beklediği iki dosyayı
garanti altına alır:
1. `data/processed/filtering_stats.json`
2. `data/processed/review_damaged_grid.png`

Çalışma sırası:
- Gerçek xBD kırpma çıktıları (`data/processed/filtering_stats.json` ve
  `data/processed/review_damaged_grid.png`) zaten mevcutsa ve tüm zorunlu anahtarları
  içeriyorsa bunları korur.
- `data/processed/cropped/damaged/` altında kırpılmış bina yamaları varsa bunlardan
  gerçek bir iletişim levhası (`review_damaged_grid.png`) üretir.
- Ham/kırpılmış veri bulunmayan ortamlarda (ör. temiz bulut kurulumu) demo senaryosu
  (`seed=42`) ile tutarlı, `"synthetic_preview": true` işaretli özet JSON ve koyu
  temalı örnek kalite kontrol ızgarası oluşturur.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CROPPED_DIR = PROCESSED_DIR / "cropped"
OUTPUTS_DIR = PROJECT_ROOT / "data" / "outputs"

REQUIRED_STATS_KEYS: Tuple[str, ...] = (
    "total_polygons_seen",
    "skipped_small_size",
    "skipped_large_area_outlier",
    "skipped_aspect_ratio",
    "skipped_excluded_subtype",
    "visually_excluded",
    "final_damaged",
    "final_undamaged",
)

REQUIRED_EVAL_KEYS: Tuple[str, ...] = (
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "threshold",
    "train_samples",
    "val_samples",
    "test_samples",
    "classification_report",
)


def has_valid_stats(stats_path: Path) -> bool:
    if not stats_path.exists():
        return False
    try:
        data = json.loads(stats_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and all(k in data for k in REQUIRED_STATS_KEYS)
    except Exception:
        return False


def build_synthetic_filtering_stats(seed: int = 42) -> Dict[str, object]:
    """Demo senaryosu (seed=42, 120 temiz bina: 13 yüksek riskli, 107 diğer) ile tutarlı özet üretir."""
    return {
        "synthetic_preview": True,
        "seed": seed,
        "total_json_files": 80,
        "matched_scenes": 2,
        "total_polygons_seen": 1680,
        "skipped_small_size": 1492,
        "skipped_large_area_outlier": 19,
        "skipped_aspect_ratio": 4,
        "skipped_excluded_subtype": 45,
        "visually_excluded": 0,
        "kept_buildings": 120,
        "kept_damaged": 13,
        "kept_undamaged": 107,
        "final_buildings_after_review": 120,
        "final_damaged": 13,
        "final_undamaged": 107,
        "min_size_px": 50,
        "max_area_multiplier": 6.0,
        "max_aspect_ratio": 4.0,
    }


def generate_grid_from_cropped_or_placeholder(
    output_path: Path,
    cropped_dir: Path = CROPPED_DIR,
    max_items: int = 20,
    cols: int = 5,
) -> str:
    """Kırpılmış hasarlı binalardan veya koyu temalı placeholder yamalarından ızgara görseli üretir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    output_path.parent.mkdir(parents=True, exist_ok=True)

    damaged_dir = cropped_dir / "damaged"
    crop_files: List[Path] = []
    if damaged_dir.exists():
        crop_files = sorted(
            p for p in damaged_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )[:max_items]

    if crop_files:
        n_items = len(crop_files)
        n_cols = max(1, min(cols, n_items))
        n_rows = int(math.ceil(n_items / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.9, n_rows * 3.1))
        fig.patch.set_facecolor("#0f172a")
        axes_flat = np.atleast_1d(axes).ravel()

        for idx, ax in enumerate(axes_flat):
            ax.set_facecolor("#1e293b")
            if idx >= n_items:
                ax.axis("off")
                continue
            img_path = crop_files[idx]
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                ax.imshow(rgb)
            ax.set_title(
                f"#{idx + 1} | ..{img_path.stem[-10:]}\n{w}x{h}px",
                fontsize=8.2,
                color="#f8fafc",
                pad=4,
            )
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(
            f"Hasarlı (Damaged) Bina Yamaları — Görsel Kalite Denetimi (Toplam: {n_items})",
            fontsize=11.5,
            fontweight="bold",
            color="#f8fafc",
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        return "cropped_damaged"

    # Koyu temalı sentetik önizleme ızgarası (ham veri olmayan ortamlar için)
    rng = np.random.default_rng(42)
    n_items = 10
    n_cols = 5
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.8, n_rows * 3.0))
    fig.patch.set_facecolor("#0f172a")
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#1e293b")
        # Sentetik enkaz dokulu 96x96 önizleme yaması
        base = rng.normal(loc=0.38, scale=0.14, size=(96, 96, 3))
        base[:, :, 0] += 0.08  # hafif sıcak/toprak moloz tonu
        # Bina çerçevesi çizgileri
        base[16:80, 16:19, :] = 0.72
        base[16:80, 77:80, :] = 0.72
        base[16:19, 16:80, :] = 0.72
        base[77:80, 16:80, :] = 0.72
        patch = np.clip(base, 0.05, 0.95)
        ax.imshow(patch)
        w_sim = int(rng.integers(54, 118))
        h_sim = int(rng.integers(54, 118))
        ax.set_title(
            f"#{idx + 1} | Demo_b{idx + 1:03d}\n{w_sim}x{h_sim}px | Önizleme",
            fontsize=8.2,
            color="#e2e8f0",
            pad=4,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Hasarlı Bina Yamaları — Sentetik Kalite Kontrol Önizlemesi (seed=42)",
        fontsize=11.5,
        fontweight="bold",
        color="#f8fafc",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return "synthetic_placeholder"


def ensure_quality_artifacts(
    processed_dir: Path = PROCESSED_DIR,
    cropped_dir: Path = CROPPED_DIR,
    force_synthetic: bool = False,
) -> Dict[str, object]:
    """Eksik kalite kontrol artefaktlarını üretir; mevcut gerçek artefaktları korur."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    stats_path = processed_dir / "filtering_stats.json"
    grid_path = processed_dir / "review_damaged_grid.png"

    stats_status = "existing_valid"
    if force_synthetic or not has_valid_stats(stats_path):
        stats_data = build_synthetic_filtering_stats(seed=42)
        stats_path.write_text(
            json.dumps(stats_data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        stats_status = "generated_synthetic"

    grid_status = "existing_valid"
    if force_synthetic or not grid_path.exists() or grid_path.stat().st_size == 0:
        grid_status = generate_grid_from_cropped_or_placeholder(
            output_path=grid_path,
            cropped_dir=cropped_dir,
        )

    return {
        "filtering_stats_path": str(stats_path),
        "filtering_stats_status": stats_status,
        "review_damaged_grid_path": str(grid_path),
        "review_damaged_grid_status": grid_status,
    }


def has_valid_eval_report(eval_path: Path) -> bool:
    if not eval_path.exists():
        return False
    try:
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and all(k in data for k in REQUIRED_EVAL_KEYS)
    except Exception:
        return False


def build_synthetic_eval_report() -> Dict[str, object]:
    """Eğitim çıktısı bulunmayan bulut ortamları için gerçekçi ve tutarlı MobileNetV2 değerlendirme raporu."""
    return {
        "synthetic_preview": True,
        "threshold": 0.5,
        "train_samples": 51,
        "val_samples": 11,
        "test_samples": 12,
        "test_damaged": 6,
        "test_undamaged": 6,
        "accuracy": 0.6667,
        "precision": 0.75,
        "recall": 0.5,
        "f1_score": 0.6,
        "confusion_matrix": [[5, 1], [3, 3]],
        "classification_report": {
            "undamaged (0)": {
                "precision": 0.625,
                "recall": 0.8333,
                "f1-score": 0.7143,
                "support": 6,
            },
            "damaged (1)": {
                "precision": 0.75,
                "recall": 0.5,
                "f1-score": 0.6,
                "support": 6,
            },
            "macro avg": {
                "precision": 0.6875,
                "recall": 0.6667,
                "f1-score": 0.6571,
                "support": 12,
            },
            "weighted avg": {
                "precision": 0.6875,
                "recall": 0.6667,
                "f1-score": 0.6571,
                "support": 12,
            },
        },
    }


def generate_dark_confusion_matrix(cm: List[List[int]], output_path: Path) -> None:
    """Koyu temalı, yüksek okunaklı confusion matrix PNG görseli üretir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    im = ax.imshow(arr, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(cbar.ax.get_yticklabels(), color="#cbd5e1")

    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Hasarsız (0)", "Hasarlı (1)"],
        yticklabels=["Hasarsız (0)", "Hasarlı (1)"],
    )
    ax.set_xlabel("Tahmin Edilen Etiket", color="#f8fafc", fontsize=10, labelpad=8)
    ax.set_ylabel("Gerçek Etiket", color="#f8fafc", fontsize=10, labelpad=8)
    ax.set_title("MobileNetV2 Test Seti Confusion Matrix", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=12)
    ax.tick_params(colors="#cbd5e1")

    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.5
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                f"{int(arr[i, j])}",
                ha="center",
                va="center",
                color="#ffffff" if arr[i, j] > thresh else "#0f172a",
                fontsize=14,
                fontweight="bold",
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def ensure_model_artifacts(
    outputs_dir: Path = OUTPUTS_DIR,
    force_synthetic: bool = False,
) -> Dict[str, object]:
    """Eksik MobileNetV2 değerlendirme artefaktlarını üretir; mevcut gerçek raporları korur."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    eval_path = outputs_dir / "evaluation_report.json"
    cm_path = outputs_dir / "confusion_matrix.png"

    eval_status = "existing_valid"
    if force_synthetic or not has_valid_eval_report(eval_path):
        report_data = build_synthetic_eval_report()
        eval_path.write_text(
            json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        eval_status = "generated_synthetic"
    else:
        report_data = json.loads(eval_path.read_text(encoding="utf-8"))

    cm_status = "existing_valid"
    if force_synthetic or not cm_path.exists() or cm_path.stat().st_size == 0:
        cm = report_data.get("confusion_matrix", [[5, 1], [3, 3]])
        generate_dark_confusion_matrix(cm, cm_path)
        cm_status = "generated_dark_cm"

    return {
        "evaluation_report_path": str(eval_path),
        "evaluation_report_status": eval_status,
        "confusion_matrix_path": str(cm_path),
        "confusion_matrix_status": cm_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dashboard Veri Kalitesi ve Model Performansı artefaktlarını doğrular/üretir."
    )
    parser.add_argument(
        "--force-synthetic",
        action="store_true",
        help="Mevcut dosyaların üzerine sentetik önizleme artefaktları yaz",
    )
    args = parser.parse_args()
    result = {
        **ensure_quality_artifacts(force_synthetic=args.force_synthetic),
        **ensure_model_artifacts(force_synthetic=args.force_synthetic),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
