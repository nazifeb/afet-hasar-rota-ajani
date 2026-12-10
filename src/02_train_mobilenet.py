"""Katman 2 — MobileNetV2 Transfer Öğrenme Eğitimi, Değerlendirme ve Çıkarım.

Referans mimari: `sravyakinni/Satellite-Image-Based-Disaster-Damage-Detection-Using-Deep-Learning`
yaklaşımını temel alarak xBD kırpılmış bina yamaları üzerinde ikili hasar sınıflandırması yapar:
- Giriş boyutu: 224x224x3
- Omurga: `tf.keras.applications.MobileNetV2(weights="imagenet", include_top=False)`
- Üst katmanlar: `GlobalAveragePooling2D` -> `Dropout(0.3)` -> `Dense(1, activation="sigmoid")`
- Veri artırma: Yatay/dikey çevirme, rastgele döndürme
- Callback'ler: `EarlyStopping`, `ModelCheckpoint` (`models/mobilenetv2_damage_classifier.keras`),
  `ReduceLROnPlateau`
- Test seti metrikleri: Accuracy, Precision, Recall, F1-Score ve Confusion Matrix
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import tensorflow as tf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Sınıf sırası kesinleştirilir: 0 = undamaged, 1 = damaged -> P(hasar) = model(x)
CLASS_NAMES: List[str] = ["undamaged", "damaged"]
IMG_SIZE: Tuple[int, int] = (224, 224)


def build_mobilenetv2_model(
    img_size: Tuple[int, int] = IMG_SIZE,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
    weights: Optional[str] = "imagenet",
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """MobileNetV2 transfer öğrenme modelini oluşturur ve (model, base_model) döndürür."""
    inputs = tf.keras.Input(shape=(img_size[0], img_size[1], 3), name="building_patch")

    # Veri artırma yalnızca eğitim (training=True) sırasında aktif olur
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    x = data_augmentation(inputs)
    x = tf.keras.layers.Lambda(
        tf.keras.applications.mobilenet_v2.preprocess_input,
        name="mobilenetv2_preprocess",
    )(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_size[0], img_size[1], 3),
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="damage_probability")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv2_damage_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model, base_model


def load_datasets(
    balanced_dir: Path,
    img_size: Tuple[int, int] = IMG_SIZE,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Dengelenmiş train/val/test klasörlerinden tf.data.Dataset nesnelerini yükler."""
    for split in ("train", "val", "test"):
        split_dir = balanced_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Beklenen veri seti bölümü bulunamadı: {split_dir}. "
                f"Önce `src/01_filter_and_crop.py` betiğini çalıştırın."
            )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        balanced_dir / "train",
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        balanced_dir / "val",
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        balanced_dir / "test",
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    test_ds = test_ds.prefetch(buffer_size=autotune)
    return train_ds, val_ds, test_ds


def save_confusion_matrix_plot(cm: np.ndarray, output_path: Path) -> None:
    """Confusion Matrix görselini PNG olarak kaydeder."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=["Hasarsız (0)", "Hasarlı (1)"],
        yticklabels=["Hasarsız (0)", "Hasarlı (1)"],
        ylabel="Gerçek Etiket",
        xlabel="Tahmin Edilen Etiket",
        title="MobileNetV2 Test Seti Confusion Matrix",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def compute_class_weights(train_dir: Path) -> Dict[int, float]:
    """Eğitim klasöründeki sınıf sayılarına göre dengeli class_weight sözlüğü üretir."""
    counts: Dict[int, int] = {}
    for idx, class_name in enumerate(CLASS_NAMES):
        cls_dir = train_dir / class_name
        counts[idx] = len(list(cls_dir.glob("*.*"))) if cls_dir.exists() else 0

    total = sum(counts.values())
    if total == 0 or any(v == 0 for v in counts.values()):
        return {0: 1.0, 1: 1.0}

    n_classes = len(CLASS_NAMES)
    return {
        idx: round(total / (n_classes * count), 4)
        for idx, count in counts.items()
    }


def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    outputs_dir: Path,
    threshold: float = 0.5,
    extra_metadata: Optional[Dict] = None,
) -> Dict:
    """Test seti üzerinde Accuracy, Precision, Recall, F1-Score ve Confusion Matrix raporu üretir."""
    y_true_batches: List[np.ndarray] = []
    y_prob_batches: List[np.ndarray] = []

    for batch_images, batch_labels in test_ds:
        probs = model.predict(batch_images, verbose=0).ravel()
        y_prob_batches.append(probs)
        y_true_batches.append(batch_labels.numpy().ravel().astype(int))

    y_true = np.concatenate(y_true_batches)
    y_prob = np.concatenate(y_prob_batches)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    report = {
        "threshold": threshold,
        "test_samples": int(len(y_true)),
        "test_damaged": int((y_true == 1).sum()),
        "test_undamaged": int((y_true == 0).sum()),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=CLASS_NAMES,
            zero_division=0,
            output_dict=True,
        ),
    }
    if extra_metadata:
        report.update(extra_metadata)

    outputs_dir.mkdir(parents=True, exist_ok=True)
    report_path = outputs_dir / "evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    cm_path = outputs_dir / "confusion_matrix.png"
    save_confusion_matrix_plot(cm, cm_path)

    logger.info("=== TEST SETİ DEĞERLENDİRME RAPORU ===")
    logger.info("Accuracy : %.4f", acc)
    logger.info("Precision: %.4f", prec)
    logger.info("Recall   : %.4f", rec)
    logger.info("F1-Score : %.4f", f1)
    logger.info("Confusion Matrix (satır=gerçek, sütun=tahmin):\n%s", cm)
    logger.info("Rapor kaydedildi: %s | Görsel: %s", report_path, cm_path)

    return report


def train_and_evaluate(
    balanced_dir: Path,
    model_path: Path,
    outputs_dir: Path,
    epochs: int = 25,
    fine_tune_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    fine_tune_lr: float = 1e-5,
    dropout_rate: float = 0.3,
    patience: int = 5,
    use_class_weights: bool = False,
    seed: int = 42,
) -> Dict:
    """MobileNetV2 modelini eğitir, en iyi ağırlıkları kaydeder ve test setinde değerlendirir."""
    tf.keras.utils.set_random_seed(seed)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = load_datasets(
        balanced_dir=balanced_dir,
        img_size=IMG_SIZE,
        batch_size=batch_size,
        seed=seed,
    )

    class_weight = compute_class_weights(balanced_dir / "train") if use_class_weights else None
    if class_weight is not None:
        logger.info("Sınıf ağırlıkları aktif: %s", class_weight)

    model, base_model = build_mobilenetv2_model(
        img_size=IMG_SIZE,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
        weights="imagenet",
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    logger.info("Aşama 1: MobileNetV2 dondurulmuş omurga ile eğitim başlıyor (%d epoch)...", epochs)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weight,
    )

    # Opsiyonel Aşama 2: İnce ayar (üst 30 katmanı aç)
    if fine_tune_epochs > 0:
        logger.info("Aşama 2: İnce ayar (fine-tuning) başlıyor (%d epoch)...", fine_tune_epochs)
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
            class_weight=class_weight,
        )

    # En iyi kaydedilen modeli yükle ve test setinde değerlendir
    if model_path.exists():
        best_model = tf.keras.models.load_model(str(model_path))
    else:
        model.save(str(model_path))
        best_model = model

    split_counts = {}
    for split in ("train", "val", "test"):
        split_counts[f"{split}_samples"] = sum(
            len(list((balanced_dir / split / cls).glob("*.*")))
            for cls in CLASS_NAMES
            if (balanced_dir / split / cls).exists()
        )

    return evaluate_model(
        best_model,
        test_ds,
        outputs_dir=outputs_dir,
        extra_metadata={
            "model_path": str(model_path),
            "use_class_weights": use_class_weights,
            "class_weights": class_weight,
            **split_counts,
        },
    )


def predict_building_patches(
    model_path: Path,
    metadata_df: pd.DataFrame,
    cropped_dir: Path,
    batch_size: int = 32,
) -> np.ndarray:
    """Eğitilmiş MobileNetV2 modeliyle bina yamaları için P(hasar) ∈ [0, 1] olasılıklarını üretir."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Eğitilmiş model bulunamadı: {model_path}. "
            f"Önce `src/02_train_mobilenet.py` ile modeli eğitin."
        )

    model = tf.keras.models.load_model(str(model_path))
    image_paths = [str(cropped_dir / rel_path) for rel_path in metadata_df["image_file"]]

    def _load_image(path: tf.Tensor) -> tf.Tensor:
        raw = tf.io.read_file(path)
        img = tf.image.decode_png(raw, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        return tf.cast(img, tf.float32)

    ds = (
        tf.data.Dataset.from_tensor_slices(image_paths)
        .map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    probs = model.predict(ds, verbose=0).ravel()
    return np.clip(probs, 0.0, 1.0)


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MobileNetV2 transfer öğrenme modeli eğitimi ve test değerlendirmesi."
    )
    parser.add_argument(
        "--balanced-dir",
        type=Path,
        default=Path("data/processed/balanced"),
        help="train/val/test klasörlerini içeren dizin",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/mobilenetv2_damage_classifier.keras"),
        help="En iyi modelin kaydedileceği dosya yolu",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("data/outputs"),
        help="Değerlendirme raporu ve grafik çıktı dizini",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Aşama 1 epoch sayısı")
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=10,
        help="Aşama 2 fine-tuning epoch sayısı (0 = kapalı)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch boyutu")
    parser.add_argument("--lr", type=float, default=1e-3, help="Başlangıç öğrenme oranı")
    parser.add_argument("--fine-tune-lr", type=float, default=1e-5, help="Fine-tuning öğrenme oranı")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout oranı")
    parser.add_argument("--patience", type=int, default=5, help="EarlyStopping sabır değeri")
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Dengesiz eğitim setlerinde otomatik sınıf ağırlığı (class_weight) uygula",
    )
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    train_and_evaluate(
        balanced_dir=args.balanced_dir,
        model_path=args.model_path,
        outputs_dir=args.outputs_dir,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        fine_tune_lr=args.fine_tune_lr,
        dropout_rate=args.dropout,
        patience=args.patience,
        use_class_weights=args.use_class_weights,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
