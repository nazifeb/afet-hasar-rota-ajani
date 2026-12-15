"""Canlı Deprem Veri Seti Yükleme, Otomatik Hasar Etiketleme ve Çıkarım Motoru.

Streamlit Dashboard (`https://afet-hasar-rota-ajani.streamlit.app/` ve yerel kurulum)
üzerinden yüklenen yeni deprem verilerini (büyük Kaggle `.zip` arşivleri dahil)
bellek-güvenli ve hızlı biçimde işler:

Desteklenen Yükleme Formatları:
1. xBD Sahnesi (`.png`/`.jpg` + `.json` veya bunları içeren `.zip`):
   - `features.xy` içindeki WKT bina poligonlarını ayrıştırır, `min_size` üstündeki
     binaları bellek içinde kırpar ve her binayı otomatik skorlar.
2. Çoklu Bina Yaması Görselleri (birden fazla `.png`/`.jpg` veya büyük `.zip` arşivi):
   - Büyük arşivlerde (ör. 70 MB+ Kaggle veri setleri) alt klasörlerden dengeli ve
     temsili `max_samples` görsel seçer; RAM taşması olmadan anında analiz eder.
3. Tek Ham Uydu / İHA Görüntüsü (JSON olmadan tek `.png`/`.jpg`):
   - Görüntüyü otomatik analiz ızgarasına (`NxN` hücre) böler ve her bölgeyi skorlar.

Algı Motoru (Otomatik Seçim):
- Yerel ortamda TensorFlow + `models/mobilenetv2_damage_classifier.keras` mevcutsa
  eğitilmiş **MobileNetV2** modeliyle çıkarım yapar (model önbelleğe alınır).
- Streamlit Community Cloud gibi hafif bulut ortamlarında sıfır ağır bağımlılıkla
  çalışan **Görsel Doku/Enkaz & Yapısal Entropi Analizörü** otomatik devreye girer.
"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

_COORD_PAIR_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
_RING_RE = re.compile(r"\(([^()]+)\)")

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}

_CACHED_KERAS_MODEL: Dict[str, object] = {}


@dataclass
class UploadedPatch:
    """Bellekte kırpılmış veya yüklenmiş tekil bina/bölge yaması."""

    building_id: str
    image_file: str
    disaster_name: str
    scene_id: str
    center_x: float
    center_y: float
    width_px: int
    height_px: int
    area_px: float
    pil_image: Image.Image


def _parse_wkt_polygon(wkt: str) -> List[Tuple[float, float]]:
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
        area = _polygon_area(coords)
        if area > best_area:
            best_area = area
            best_coords = coords
    return best_coords


def _polygon_area(coords: Sequence[Tuple[float, float]]) -> float:
    n = len(coords)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = coords[i]
        x2, y2 = coords[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _raw_rubble_index(img: Image.Image) -> float:
    """Saf NumPy + Pillow ile tek bir bina yamasının ham enkaz/hasar indeksini hesaplar."""
    rgb = np.asarray(img.convert("RGB").resize((96, 96)), dtype=np.float32) / 255.0
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    gx_c = gx[:-1, :]
    gy_c = gy[:, :-1]
    grad_mag = np.hypot(gx_c, gy_c)
    edge_density = float(np.mean(grad_mag > 0.09))
    grad_std = float(np.std(grad_mag))

    angles = np.arctan2(gy_c, gx_c)
    strong_mask = grad_mag > 0.06
    if int(strong_mask.sum()) >= 20:
        hist, _ = np.histogram(angles[strong_mask], bins=12, range=(-math.pi, math.pi))
        probs = hist.astype(np.float32) / max(1.0, float(hist.sum()))
        probs = probs[probs > 0]
        angle_entropy = float(-np.sum(probs * np.log2(probs)) / math.log2(12.0))
    else:
        angle_entropy = 0.35

    blocks = gray.reshape(24, 4, 24, 4)
    local_roughness = float(np.mean(np.std(blocks, axis=(1, 3))))

    c_max = np.max(rgb, axis=2)
    c_min = np.min(rgb, axis=2)
    sat = np.where(c_max > 1e-5, (c_max - c_min) / np.maximum(c_max, 1e-5), 0.0)
    desat_ratio = float(np.mean(sat < 0.25))

    return float(
        2.6 * edge_density
        + 3.8 * grad_std
        + 1.8 * angle_entropy
        + 4.5 * local_roughness
        + 0.9 * desat_ratio
    )


def _score_patches_visual_cv(patches: Sequence[UploadedPatch]) -> np.ndarray:
    """Ham enkaz indeksini hem mutlak hem de yığın-içi göreli kalibrasyonla P(hasar) ∈ [0.05, 0.96] üretir.

    Yüksek çözünürlüklü İHA/drone fotoğrafları ile düşük çözünürlüklü uydu yamaları arasındaki
    keskinlik farkını dengeleyerek tüm görsellerin tek sınıfa yığılmasını önler.
    """
    raw = np.array([_raw_rubble_index(p.pil_image) for p in patches], dtype=np.float64)
    if len(raw) == 0:
        return np.array([], dtype=float)

    abs_logits = raw - 3.35
    abs_probs = 1.0 / (1.0 + np.exp(-np.clip(abs_logits, -8.0, 8.0)))

    if len(raw) >= 4 and float(np.std(raw)) > 1e-5:
        z = (raw - float(np.median(raw))) / float(np.std(raw))
        rel_probs = 1.0 / (1.0 + np.exp(-np.clip(1.35 * z - 0.15, -8.0, 8.0)))
        probs = 0.35 * abs_probs + 0.65 * rel_probs
    else:
        probs = abs_probs

    return np.round(np.clip(probs, 0.05, 0.96), 4)


def _predict_via_keras_subprocess(
    patches: Sequence[UploadedPatch],
    model_path: Path,
    timeout_sec: int = 90,
) -> Optional[np.ndarray]:
    """TensorFlow/Keras çıkarımını izole alt işlemde çalıştırır (Streamlit çökmesini önler)."""
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        img_paths: List[str] = []
        for idx, patch in enumerate(patches):
            p_path = tmp / f"p_{idx:04d}.png"
            patch.pil_image.convert("RGB").resize((224, 224)).save(p_path)
            img_paths.append(str(p_path))

        req_json = tmp / "req.json"
        out_json = tmp / "out.json"
        req_json.write_text(
            json.dumps({"model_path": str(model_path.resolve()), "images": img_paths}),
            encoding="utf-8",
        )

        worker_code = (
            "import json, numpy as np, tensorflow as tf\n"
            "from PIL import Image\n"
            "req = json.loads(open(r'" + str(req_json) + "', encoding='utf-8').read())\n"
            "model = tf.keras.models.load_model(req['model_path'], safe_mode=False)\n"
            "arr = np.stack([np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) for p in req['images']], axis=0)\n"
            "probs = np.clip(model.predict(arr, batch_size=16, verbose=0).ravel().astype(float), 0.0, 1.0)\n"
            "open(r'" + str(out_json) + "', 'w', encoding='utf-8').write(json.dumps(probs.tolist()))\n"
        )

        try:
            proc = subprocess.run(
                [sys.executable, "-c", worker_code],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if proc.returncode == 0 and out_json.exists():
                vals = json.loads(out_json.read_text(encoding="utf-8"))
                if len(vals) == len(patches):
                    return np.round(np.array(vals, dtype=float), 4)
        except Exception:
            return None

    return None


def predict_patches_auto(
    patches: Sequence[UploadedPatch],
    model_path: Optional[Path] = None,
    use_keras_model: bool = False,
) -> Tuple[np.ndarray, str]:
    """Bina yamaları için P(hasar) ∈ [0, 1] üretir.

    Streamlit iş parçacığında TensorFlow C++/Metal çökmesini önlemek için:
    - Varsayılan olarak ultra hızlı ve çökmesiz Görsel Enkaz/Doku Analizörü çalışır.
    - `use_keras_model=True` seçilirse MobileNetV2 izole alt işlemde çalıştırılır;
      alt işlem hata verirse Streamlit çökmeden güvenli şekilde görsel motora geçer.
    """
    if not patches:
        return np.array([], dtype=float), "none"

    if use_keras_model and model_path is not None and model_path.exists():
        keras_probs = _predict_via_keras_subprocess(patches, model_path)
        if keras_probs is not None:
            return keras_probs, "MobileNetV2 (Eğitilmiş Keras Modeli — İzole Alt İşlem)"

    probs = _score_patches_visual_cv(patches)
    return probs, "Görsel Doku/Enkaz Analizörü (Kalibre Hızlı Motor)"


def _balanced_sample_zip_members(
    img_members: List[zipfile.ZipInfo],
    max_samples: int,
) -> List[zipfile.ZipInfo]:
    """Büyük ZIP arşivlerinde alt klasörlerden (ör. damaged/undamaged) dengeli örnekleme yapar."""
    if len(img_members) <= max_samples:
        return img_members

    by_folder: Dict[str, List[zipfile.ZipInfo]] = {}
    for m in sorted(img_members, key=lambda x: x.filename):
        parent = str(Path(m.filename).parent)
        by_folder.setdefault(parent, []).append(m)

    folders = sorted(by_folder.keys())
    selected: List[zipfile.ZipInfo] = []
    per_folder = max(1, max_samples // max(1, len(folders)))

    for folder in folders:
        items = by_folder[folder]
        if len(items) <= per_folder:
            selected.extend(items)
        else:
            indices = np.linspace(0, len(items) - 1, per_folder, dtype=int)
            selected.extend(items[int(i)] for i in indices)

    # Kalan kota varsa sırayla tamamla
    if len(selected) < max_samples:
        used = {m.filename for m in selected}
        for m in img_members:
            if m.filename not in used:
                selected.append(m)
                if len(selected) >= max_samples:
                    break

    return selected[:max_samples]


def _extract_uploaded_files(
    uploaded_files: Sequence,
    max_samples: int = 60,
) -> Tuple[Dict[str, bytes], Dict[str, bytes], int]:
    """Yüklenen dosyaları bellek-güvenli şekilde okur (büyük ZIP'lerde akıllı örnekleme uygular)."""
    images: Dict[str, bytes] = {}
    jsons: Dict[str, bytes] = {}
    total_images_found = 0

    for uf in uploaded_files:
        name = Path(uf.name).name
        raw_bytes = uf.getvalue() if hasattr(uf, "getvalue") else uf.read()
        ext = Path(name).suffix.lower()

        if ext == ".zip":
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                img_members: List[zipfile.ZipInfo] = []
                json_members: List[zipfile.ZipInfo] = []
                for member in zf.infolist():
                    if member.is_dir() or "__MACOSX" in member.filename:
                        continue
                    inner_name = Path(member.filename).name
                    if inner_name.startswith("."):
                        continue
                    inner_ext = Path(inner_name).suffix.lower()
                    if inner_ext in _IMAGE_EXTS:
                        img_members.append(member)
                    elif inner_ext == ".json":
                        json_members.append(member)

                total_images_found += len(img_members)

                # JSON eşleşmesi varsa en fazla 6 sahneyi tam oku; yoksa dengeli örnekleme yap
                if json_members:
                    json_by_stem = {Path(m.filename).stem: m for m in json_members}
                    matched_imgs = [m for m in img_members if Path(m.filename).stem in json_by_stem]
                    chosen_imgs = matched_imgs[:6] if matched_imgs else _balanced_sample_zip_members(
                        img_members, max_samples
                    )
                    for m in chosen_imgs:
                        rel_key = m.filename.replace("/", "__")
                        images[rel_key] = zf.read(m)
                        stem = Path(m.filename).stem
                        if stem in json_by_stem:
                            jsons[Path(m.filename).stem + ".json"] = zf.read(json_by_stem[stem])
                else:
                    chosen_imgs = _balanced_sample_zip_members(img_members, max_samples)
                    for m in chosen_imgs:
                        rel_key = m.filename.replace("/", "__")
                        images[rel_key] = zf.read(m)
        elif ext in _IMAGE_EXTS:
            total_images_found += 1
            if len(images) < max_samples:
                images[name] = raw_bytes
        elif ext == ".json":
            jsons[name] = raw_bytes

    return images, jsons, total_images_found


def _make_safe_thumb(img: Image.Image, max_side: int = 256) -> Image.Image:
    """RAM kullanımını düşük tutmak için görseli en fazla 256x256 boyutuna ölçekler."""
    out = img.convert("RGB")
    if max(out.size) > max_side:
        out.thumbnail((max_side, max_side))
    return out


def _extract_patches_from_xbd_scene(
    img_name: str,
    img_bytes: bytes,
    json_bytes: bytes,
    min_size: int = 35,
    max_buildings: int = 80,
) -> List[UploadedPatch]:
    """xBD uydu görüntüsü ve JSON poligonlarından bina yamalarını bellekte kırpar."""
    data = json.loads(json_bytes.decode("utf-8"))
    metadata = data.get("metadata", {})
    clean_stem = Path(img_name.split("__")[-1]).stem
    disaster_name = str(metadata.get("disaster", clean_stem))
    scene_id = clean_stem
    features_xy = data.get("features", {}).get("xy", [])

    pil_scene = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_w, img_h = pil_scene.size

    patches: List[UploadedPatch] = []
    for idx, feat in enumerate(features_xy):
        coords = _parse_wkt_polygon(feat.get("wkt", ""))
        if len(coords) < 3:
            continue
        xs = [pt[0] for pt in coords]
        ys = [pt[1] for pt in coords]
        x1 = max(0, int(math.floor(min(xs))))
        y1 = max(0, int(math.floor(min(ys))))
        x2 = min(img_w, int(math.ceil(max(xs))))
        y2 = min(img_h, int(math.ceil(max(ys))))

        w_px, h_px = x2 - x1, y2 - y1
        if w_px < min_size or h_px < min_size:
            continue

        area_px = _polygon_area(coords) or float(w_px * h_px)
        uid = str(feat.get("properties", {}).get("uid", f"b{idx + 1:03d}"))
        b_id = f"{scene_id}_{uid}"

        cx = ((x1 + x2) / 2.0) * (1024.0 / max(1, img_w))
        cy = ((y1 + y2) / 2.0) * (1024.0 / max(1, img_h))

        crop = _make_safe_thumb(pil_scene.crop((x1, y1, x2, y2)))
        patches.append(
            UploadedPatch(
                building_id=b_id,
                image_file=f"{b_id}.png",
                disaster_name=disaster_name,
                scene_id=scene_id,
                center_x=round(cx, 2),
                center_y=round(cy, 2),
                width_px=w_px,
                height_px=h_px,
                area_px=round(float(area_px), 2),
                pil_image=crop,
            )
        )
        if len(patches) >= max_buildings:
            break

    pil_scene.close()
    return patches


def _extract_grid_patches_from_raw_image(
    img_name: str,
    img_bytes: bytes,
    grid_dim: int = 6,
) -> List[UploadedPatch]:
    """JSON etiketi olmayan ham uydu/İHA görüntüsünü otomatik ızgara bölgelerine böler."""
    pil_scene = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_w, img_h = pil_scene.size
    scene_id = Path(img_name.split("__")[-1]).stem

    tile_w = max(1, img_w // grid_dim)
    tile_h = max(1, img_h // grid_dim)
    patches: List[UploadedPatch] = []

    for gy in range(grid_dim):
        for gx in range(grid_dim):
            x1 = gx * tile_w
            y1 = gy * tile_h
            x2 = img_w if gx == grid_dim - 1 else (gx + 1) * tile_w
            y2 = img_h if gy == grid_dim - 1 else (gy + 1) * tile_h
            crop = _make_safe_thumb(pil_scene.crop((x1, y1, x2, y2)))

            arr = np.asarray(crop.resize((32, 32)), dtype=np.float32)
            if float(np.std(arr)) < 4.0:
                continue

            cx = ((x1 + x2) / 2.0) * (1024.0 / max(1, img_w))
            cy = ((y1 + y2) / 2.0) * (1024.0 / max(1, img_h))
            b_id = f"{scene_id}_z{gy + 1}x{gx + 1}"
            patches.append(
                UploadedPatch(
                    building_id=b_id,
                    image_file=f"{b_id}.png",
                    disaster_name=scene_id,
                    scene_id=scene_id,
                    center_x=round(cx, 2),
                    center_y=round(cy, 2),
                    width_px=x2 - x1,
                    height_px=y2 - y1,
                    area_px=round(float((x2 - x1) * (y2 - y1)), 2),
                    pil_image=crop,
                )
            )

    pil_scene.close()
    return patches


def _extract_patches_from_individual_images(
    images: Dict[str, bytes],
    scene_name: str = "canli_yuklenen_afet_bolgesi",
) -> List[UploadedPatch]:
    """Doğrudan yüklenen çoklu bina yaması görsellerini organik kentsel dağılımla paketler."""
    sorted_items = sorted(images.items(), key=lambda kv: kv[0])
    n = len(sorted_items)

    # Dosya adlarından deterministik tohum üret (aynı yüklemede aynı doğal dağılım)
    seed_val = sum((idx + 1) * sum(ord(ch) for ch in fname) for idx, (fname, _) in enumerate(sorted_items)) % (2**31 - 1)
    rng = np.random.default_rng(seed_val or 42)

    # Izgara yerine minimum mesafeli organik kentsel nokta dağılımı (çakışmasız)
    placed_coords: List[Tuple[float, float]] = []
    min_sep = max(36.0, min(95.0, 620.0 / max(1.0, math.sqrt(n) * 1.4)))

    for _ in range(n):
        best_pt = (float(rng.uniform(110.0, 910.0)), float(rng.uniform(110.0, 910.0)))
        for _attempt in range(45):
            cand_x = float(rng.uniform(110.0, 910.0))
            cand_y = float(rng.uniform(110.0, 910.0))
            if all(math.hypot(cand_x - px, cand_y - py) >= min_sep for px, py in placed_coords):
                best_pt = (cand_x, cand_y)
                break
        placed_coords.append(best_pt)

    patches: List[UploadedPatch] = []
    for idx, ((fname, raw_bytes), (cx, cy)) in enumerate(zip(sorted_items, placed_coords)):
        try:
            with Image.open(io.BytesIO(raw_bytes)) as raw_im:
                w_px, h_px = raw_im.size
                thumb = _make_safe_thumb(raw_im)
        except Exception:
            continue

        clean_name = Path(fname.split("__")[-1]).stem
        b_id = f"{clean_name}_{idx + 1:03d}"
        patches.append(
            UploadedPatch(
                building_id=b_id,
                image_file=fname.split("__")[-1],
                disaster_name=scene_name,
                scene_id=scene_name,
                center_x=round(cx, 2),
                center_y=round(cy, 2),
                width_px=w_px,
                height_px=h_px,
                area_px=round(float(w_px * h_px), 2),
                pil_image=thumb,
            )
        )

    return patches


def process_uploaded_dataset(
    uploaded_files: Sequence,
    model_path: Optional[Path] = None,
    min_size: int = 35,
    grid_dim: int = 6,
    max_samples: int = 60,
    use_keras_model: bool = False,
) -> Tuple[pd.DataFrame, List[UploadedPatch], Dict[str, object]]:
    """Yüklenen deprem veri setini (xBD PNG+JSON, büyük ZIP, tek uydu veya çoklu bina) işler."""
    images, jsons, total_images_found = _extract_uploaded_files(
        uploaded_files, max_samples=max_samples
    )
    if not images:
        raise ValueError(
            "Yüklenen dosyalar arasında desteklenen görsel (.png, .jpg, .tif) bulunamadı."
        )

    patches: List[UploadedPatch] = []
    ingest_mode = ""

    matched_pairs: List[Tuple[str, str]] = []
    json_by_stem = {Path(jn).stem: jn for jn in jsons}
    for img_name in sorted(images):
        stem = Path(img_name.split("__")[-1]).stem
        if stem in json_by_stem:
            matched_pairs.append((img_name, json_by_stem[stem]))

    if matched_pairs:
        ingest_mode = f"xBD Uydu Sahnesi + JSON Poligon ({len(matched_pairs)} sahne)"
        per_scene_cap = max(20, max_samples // max(1, len(matched_pairs)))
        for img_name, json_name in matched_pairs:
            patches.extend(
                _extract_patches_from_xbd_scene(
                    img_name=img_name,
                    img_bytes=images[img_name],
                    json_bytes=jsons[json_name],
                    min_size=min_size,
                    max_buildings=per_scene_cap,
                )
            )
    elif len(images) == 1:
        only_name, only_bytes = next(iter(images.items()))
        ingest_mode = f"Tek Uydu/İHA Görüntüsü Otomatik Izgara Taraması ({grid_dim}x{grid_dim})"
        patches = _extract_grid_patches_from_raw_image(
            img_name=only_name,
            img_bytes=only_bytes,
            grid_dim=grid_dim,
        )
    else:
        if total_images_found > len(images):
            ingest_mode = (
                f"Arşiv Dengeli Örnekleme ({total_images_found} görsel içinden {len(images)} örnek)"
            )
        else:
            ingest_mode = f"Çoklu Bina Yaması Toplu Analizi ({len(images)} görsel)"
        patches = _extract_patches_from_individual_images(images)

    if not patches:
        raise ValueError(
            "Yüklenen veriden analiz edilecek bina/bölge yaması çıkarılamadı. "
            "Minimum boyut eşiğini düşürmeyi veya farklı bir sahne yüklemeyi deneyin."
        )

    probs, engine_name = predict_patches_auto(
        patches, model_path=model_path, use_keras_model=use_keras_model
    )

    records: List[Dict[str, object]] = []
    for patch, prob in zip(patches, probs):
        records.append(
            {
                "building_id": patch.building_id,
                "image_file": patch.image_file,
                "disaster_name": patch.disaster_name,
                "label": int(prob >= 0.70),
                "center_x": patch.center_x,
                "center_y": patch.center_y,
                "width_px": patch.width_px,
                "height_px": patch.height_px,
                "area_px": patch.area_px,
                "scene_id": patch.scene_id,
                "damage_prob": round(float(prob), 4),
            }
        )

    df = pd.DataFrame(records)
    info = {
        "ingest_mode": ingest_mode,
        "engine_name": engine_name,
        "num_images_uploaded": len(images),
        "total_images_in_archive": total_images_found,
        "num_jsons_uploaded": len(jsons),
        "num_patches_scored": len(patches),
    }
    return df, patches, info
