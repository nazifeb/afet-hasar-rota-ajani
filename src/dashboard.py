"""Görüntü Tabanlı Afet Hasar Tespiti ve Rota Planlama Ajanı — İzleme ve Karar Destek Dashboard'u.

Başlatma komutu:
    streamlit run src/dashboard.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = DATA_DIR / "processed"
CROPPED_DIR = PROCESSED_DIR / "cropped"
OUTPUTS_DIR = DATA_DIR / "outputs"

# Bilinen deprem bölgeleri için gerçek coğrafi merkez koordinatları (enlem, boylam)
# xBD piksel koordinatları (0..1024) gerçek saha ölçeğine (~1.2 km x 1.2 km) projekte edilir.
DISASTER_GEO_CENTERS: Dict[str, Tuple[float, float, str]] = {
    "palu": (-0.8917, 119.8707, "Palu Deprem Bölgesi (Endonezya)"),
    "mexico": (19.3910, -99.1636, "Meksika Deprem Bölgesi (CDMX)"),
    "kahramanmaras": (37.5753, 36.9228, "Kahramanmaraş Deprem Bölgesi (Türkiye)"),
    "hatay": (36.2023, 36.1613, "Hatay / Antakya Deprem Bölgesi (Türkiye)"),
    "istanbul": (40.9862, 28.8719, "İstanbul / Marmara Deprem Bölgesi (Türkiye)"),
    "izmir": (38.4582, 27.1983, "İzmir / Bayraklı Deprem Bölgesi (Türkiye)"),
    "default": (37.5753, 36.9228, "Canlı Afet Müdahale Bölgesi"),
}


def _load_module(module_name: str, file_name: str) -> ModuleType:
    module_path = SRC_DIR / file_name
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Modül yüklenemedi: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@st.cache_resource
def load_pipeline_modules(
    mtimes: Tuple[float, float, float, float],
) -> Tuple[ModuleType, ModuleType, ModuleType, ModuleType]:
    _ = mtimes
    mod_prioritize = _load_module("prioritize_dash", "03_prioritize.py")
    mod_route = _load_module("route_dash", "04_route_planner.py")
    mod_app = _load_module("app_dash", "app_pipeline.py")
    mod_live = _load_module("live_dash", "live_inference.py")
    return mod_prioritize, mod_route, mod_app, mod_live


def get_pipeline_modules() -> Tuple[ModuleType, ModuleType, ModuleType, ModuleType]:
    mtimes = (
        (SRC_DIR / "03_prioritize.py").stat().st_mtime,
        (SRC_DIR / "04_route_planner.py").stat().st_mtime,
        (SRC_DIR / "app_pipeline.py").stat().st_mtime,
        (SRC_DIR / "live_inference.py").stat().st_mtime,
    )
    return load_pipeline_modules(mtimes)


def read_json_if_exists(path: Path) -> Optional[object]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def read_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_source_dataframe(
    source_mode: str,
    mod_app: ModuleType,
    demo_seed: int,
) -> Tuple[pd.DataFrame, str]:
    """Seçilen veri kaynağına göre bina olasılık tablosunu döndürür."""
    if source_mode == "Sentetik Demo Senaryosu":
        return mod_app.create_demo_buildings_df(seed=demo_seed), "Sentetik Demo Senaryosu"

    if source_mode == "Mevcut Çıktılar (predictions.csv)":
        pred_df = read_csv_if_exists(OUTPUTS_DIR / "predictions.csv")
        if pred_df is not None and not pred_df.empty:
            return pred_df, "data/outputs/predictions.csv"
        risk_df = read_csv_if_exists(OUTPUTS_DIR / "risk_scores.csv")
        if risk_df is not None and not risk_df.empty:
            return risk_df, "data/outputs/risk_scores.csv"

    if source_mode == "Kırpılmış Bina Metaverisi (buildings_metadata.csv)":
        reviewed = CROPPED_DIR / "buildings_metadata_reviewed.csv"
        meta_path = reviewed if reviewed.exists() else (CROPPED_DIR / "buildings_metadata.csv")
        meta_df = read_csv_if_exists(meta_path)
        if meta_df is not None and not meta_df.empty:
            df = meta_df.copy()
            if "damage_prob" not in df.columns and "label" in df.columns:
                df["damage_prob"] = df["label"].astype(float)
            return df, str(meta_path.relative_to(PROJECT_ROOT))

    return mod_app.create_demo_buildings_df(seed=demo_seed), "Sentetik Demo Senaryosu (Fallback)"


@st.cache_data(ttl=3600, show_spinner=False)
def geocode_place_name(query: str) -> Optional[Tuple[float, float, str]]:
    """OpenStreetMap Nominatim API ile girilen herhangi bir şehir/ilçe/yer adını (lat, lon) koordinatına çevirir."""
    cleaned = query.strip()
    if not cleaned:
        return None
    params = urllib.parse.urlencode({"q": cleaned, "format": "json", "limit": 1})
    url = f"https://nominatim.openstreetmap.org/search?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AfetHasarRotaAjani/1.0 (DecisionSupportDashboard)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            results = json.loads(resp.read().decode("utf-8"))
        if results:
            top = results[0]
            lat = float(top["lat"])
            lon = float(top["lon"])
            parts = [p.strip() for p in str(top.get("display_name", cleaned)).split(",")]
            short_title = ", ".join(parts[:2]) if len(parts) >= 2 else parts[0]
            return lat, lon, short_title
    except Exception:
        return None
    return None


def get_geo_center(
    region_name: str,
    geo_override: str = "auto",
    custom_geo: Optional[Tuple[float, float, str]] = None,
) -> Tuple[float, float, str]:
    """Bölge/afet adına veya kullanıcı seçimine/aramasına göre gerçek harita merkezini döndürür."""
    if custom_geo is not None:
        return custom_geo
    if geo_override and geo_override != "auto" and geo_override in DISASTER_GEO_CENTERS:
        return DISASTER_GEO_CENTERS[geo_override]
    lower = str(region_name).lower()
    for key in ("palu", "mexico", "kahramanmaras", "hatay", "istanbul", "izmir"):
        if key in lower:
            return DISASTER_GEO_CENTERS[key]
    return DISASTER_GEO_CENTERS["default"]


def pixel_to_latlon(
    x: float,
    y: float,
    center_lat: float,
    center_lon: float,
    span_deg: float = 0.012,
    scene_size: float = 1024.0,
) -> Tuple[float, float]:
    """xBD piksel koordinatlarını (0..1024) gerçek uydu haritası (lat, lon) koordinatlarına eşler."""
    norm_x = (float(x) / scene_size) - 0.5
    norm_y = (float(y) / scene_size) - 0.5
    # Görüntüde Y aşağı doğru artar, enlem kuzeye (yukarı) doğru artar
    lat = center_lat - norm_y * span_deg
    lon = center_lon + norm_x * span_deg
    return round(lat, 6), round(lon, 6)


def priority_tr_badge(priority_code: str) -> Tuple[str, str, str]:
    """Öncelik kodu için (Türkçe etiket, metin rengi, arka plan rengi) döndürür."""
    mapping = {
        "CRITICAL": ("KRİTİK • ACİL MÜDAHALE", "#ff4b4b", "rgba(255, 75, 75, 0.16)"),
        "MEDIUM": ("ORTA ÖNCELİK • AZ HASARLI", "#ffa726", "rgba(255, 167, 38, 0.16)"),
        "LOW": ("DÜŞÜK ÖNCELİK • GÜVENLİ", "#66bb6a", "rgba(102, 187, 106, 0.16)"),
    }
    return mapping.get(priority_code, ("BELİRSİZ", "#90a4ae", "rgba(144, 164, 174, 0.16)"))


def _leaflet_base_css(height_px: int = 490) -> str:
    return f"""
  html, body {{
    margin: 0;
    padding: 0;
    height: 100%;
    background: #0e1117;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  #map {{
    width: 100%;
    height: {height_px}px;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.12);
  }}
  .stop-badge {{
    background: linear-gradient(135deg, #ff3b30, #c62828);
    color: #ffffff;
    border: 2px solid #ffffff;
    border-radius: 50%;
    width: 24px;
    height: 24px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 11.5px;
    box-shadow: 0 2px 8px rgba(255, 59, 48, 0.72);
  }}
  .stop-badge-medium {{
    background: linear-gradient(135deg, #ff9800, #e65100);
    color: #ffffff;
    border: 1.8px solid #ffffff;
    border-radius: 50%;
    width: 21px;
    height: 21px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 10.5px;
    box-shadow: 0 2px 7px rgba(255, 152, 0, 0.70);
  }}
  .stop-badge-low {{
    background: linear-gradient(135deg, #22c55e, #15803d);
    color: #ffffff;
    border: 1.5px solid #ffffff;
    border-radius: 50%;
    width: 19px;
    height: 19px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 9.5px;
    box-shadow: 0 1px 6px rgba(34, 197, 94, 0.70);
  }}
  .depot-badge {{
    background: linear-gradient(135deg, #2563eb, #1e40af);
    color: #ffffff;
    border: 2.5px solid #ffffff;
    border-radius: 50%;
    width: 32px;
    height: 32px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 15px;
    box-shadow: 0 3px 14px rgba(37, 99, 235, 0.85);
  }}
  .map-legend {{
    background: rgba(14, 17, 23, 0.88);
    backdrop-filter: blur(8px);
    color: #f0f2f6;
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px solid rgba(255,255,255,0.14);
    font-size: 11.5px;
    line-height: 1.65;
    box-shadow: 0 6px 20px rgba(0,0,0,0.45);
  }}
  .legend-title {{
    font-weight: 700;
    font-size: 12px;
    margin-bottom: 5px;
    color: #ffffff;
  }}
  .dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 7px;
    vertical-align: middle;
  }}
  .line-swatch {{
    display: inline-block;
    width: 16px;
    height: 3px;
    margin-right: 7px;
    vertical-align: middle;
    border-radius: 2px;
  }}
  .leaflet-popup-content-wrapper {{
    background: #161b22;
    color: #f0f6fc;
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 10px;
  }}
  .leaflet-popup-tip {{
    background: #161b22;
  }}
  .leaflet-tooltip {{
    background: rgba(15, 23, 42, 0.94);
    color: #f8fafc;
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 8px;
    font-size: 11.5px;
    padding: 5px 8px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.45);
  }}
  .dark-tiles {{
    filter: invert(100%) hue-rotate(180deg) brightness(92%) contrast(92%);
  }}
"""


def build_damage_distribution_map(
    region_df: pd.DataFrame,
    depot: Tuple[float, float],
    region_id: str,
    prob_threshold: float = 0.70,
    medium_threshold: float = 0.45,
    height_px: int = 490,
    geo_override: str = "auto",
    custom_geo: Optional[Tuple[float, float, str]] = None,
) -> str:
    """Harita 1 — Yalnızca binaların risk dağılımını ve başlangıç üssünü gösterir (rota çizgisi yok)."""
    center_lat, center_lon, _ = get_geo_center(
        region_id, geo_override=geo_override, custom_geo=custom_geo
    )
    depot_lat, depot_lon = pixel_to_latlon(depot[0], depot[1], center_lat, center_lon)

    buildings_js = []
    for _, row in region_df.iterrows():
        b_id = str(row["building_id"])
        lat, lon = pixel_to_latlon(
            float(row["center_x"]), float(row["center_y"]), center_lat, center_lon
        )
        prob = float(row["damage_prob"])
        if prob >= prob_threshold:
            tier = "high"
            tier_tr = "Acil Müdahale"
        elif prob >= medium_threshold:
            tier = "medium"
            tier_tr = "Orta Riskli"
        else:
            tier = "low"
            tier_tr = "Hasarsız / Düşük Riskli"
        buildings_js.append(
            {
                "id": b_id,
                "short_id": b_id.split("_")[-1],
                "lat": lat,
                "lon": lon,
                "prob_pct": round(prob * 100.0, 1),
                "risk": round(float(row["risk_score"]), 3),
                "tier": tier,
                "tier_tr": tier_tr,
            }
        )

    buildings_json = json.dumps(buildings_js, ensure_ascii=False)
    base_css = _leaflet_base_css(height_px=height_px)

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>{base_css}</style>
</head>
<body>
<div id="map"></div>
<script>
  const buildings = {buildings_json};
  const satelliteLayer = L.tileLayer(
    'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
    {{ attribution: 'Esri World Imagery', maxZoom: 19 }}
  );
  const darkLayer = L.tileLayer(
    'https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
    {{ attribution: 'OpenStreetMap (Koyu Tema)', maxZoom: 19, className: 'dark-tiles' }}
  );
  const streetLayer = L.tileLayer(
    'https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
    {{ attribution: 'OpenStreetMap', maxZoom: 19 }}
  );

  const map = L.map('map', {{
    center: [{center_lat}, {center_lon}],
    zoom: 16,
    layers: [satelliteLayer],
    zoomControl: true
  }});

  L.control.layers(
    {{
      "Uydu": satelliteLayer,
      "Koyu": darkLayer,
      "Sokak": streetLayer
    }},
    null,
    {{ position: 'topright' }}
  ).addTo(map);

  const bounds = [[{depot_lat}, {depot_lon}]];

  buildings.forEach(b => {{
    bounds.push([b.lat, b.lon]);
    const colorMap = {{ high: '#ff3b30', medium: '#ff9800', low: '#22c55e' }};
    const radiusMap = {{ high: 8.5, medium: 7.0, low: 5.8 }};
    const col = colorMap[b.tier] || '#22c55e';

    if (b.tier === 'high') {{
      L.circle([b.lat, b.lon], {{
        radius: 30 + b.risk * 20,
        color: '#ff3b30',
        weight: 1,
        opacity: 0.45,
        fillColor: '#ff3b30',
        fillOpacity: 0.18
      }}).addTo(map);
    }} else if (b.tier === 'medium') {{
      L.circle([b.lat, b.lon], {{
        radius: 22,
        color: '#ff9800',
        weight: 1,
        opacity: 0.35,
        fillColor: '#ff9800',
        fillOpacity: 0.13
      }}).addTo(map);
    }}

    const infoHtml = `
      <div style="min-width:175px;">
        <div style="font-weight:800;color:${{col}};margin-bottom:4px;">${{b.tier_tr}}</div>
        <div><b>Bina ID:</b> ${{b.short_id}}</div>
        <div><b>Hasar Olasılığı (P_i):</b> %${{b.prob_pct}}</div>
        <div><b>Risk Skoru (R_i):</b> ${{b.risk}}</div>
      </div>`;

    L.circleMarker([b.lat, b.lon], {{
      radius: radiusMap[b.tier] || 6,
      color: '#ffffff',
      weight: 1.5,
      fillColor: col,
      fillOpacity: 0.94
    }}).bindTooltip(infoHtml, {{ direction: 'top', offset: [0, -6] }})
      .bindPopup(infoHtml)
      .addTo(map);
  }});

  // Kurtarma Ekibi Başlangıç Üssü (★)
  const depotIcon = L.divIcon({{
    className: '',
    html: '<div class="depot-badge">★</div>',
    iconSize: [32, 32],
    iconAnchor: [16, 16]
  }});
  L.marker([{depot_lat}, {depot_lon}], {{ icon: depotIcon, zIndexOffset: 1000 }})
    .bindTooltip('<b>Kurtarma Ekibi Başlangıç Üssü (★)</b>', {{ direction: 'top', offset: [0, -14] }})
    .bindPopup('<b>Kurtarma Ekibi Başlangıç Üssü (★)</b><br/>Operasyon çıkış merkezi')
    .addTo(map);

  const legend = L.control({{ position: 'bottomleft' }});
  legend.onAdd = function() {{
    const div = L.DomUtil.create('div', 'map-legend');
    div.innerHTML = `
      <div class="legend-title">Hasar Dağılımı</div>
      <div><span class="dot" style="background:#2563eb;border:1.5px solid #fff;"></span>Başlangıç Üssü (★)</div>
      <div><span class="dot" style="background:#ff3b30;border:1.5px solid #fff;"></span>Acil Müdahale (P ≥ %{int(prob_threshold * 100)})</div>
      <div><span class="dot" style="background:#ff9800;border:1.5px solid #fff;"></span>Orta Riskli (%{int(medium_threshold * 100)}–%{int(prob_threshold * 100)})</div>
      <div><span class="dot" style="background:#22c55e;border:1.5px solid #fff;"></span>Hasarsız / Düşük Riskli</div>
    `;
    return div;
  }};
  legend.addTo(map);

  if (bounds.length > 0) {{
    map.fitBounds(bounds, {{ padding: [36, 36], maxZoom: 17 }});
  }}
</script>
</body>
</html>
"""


def build_rescue_route_map(
    stops: List[Dict],
    depot: Tuple[float, float],
    region_id: str,
    prob_threshold: float = 0.70,
    medium_threshold: float = 0.45,
    return_to_depot: bool = False,
    height_px: int = 490,
    unified_route_color: Optional[str] = None,
    geo_override: str = "auto",
    custom_geo: Optional[Tuple[float, float, str]] = None,
) -> str:
    """Aktif rotadaki durakları, rota çizgisini ve başlangıç üssünü gösterir."""
    center_lat, center_lon, _ = get_geo_center(
        region_id, geo_override=geo_override, custom_geo=custom_geo
    )
    depot_lat, depot_lon = pixel_to_latlon(depot[0], depot[1], center_lat, center_lon)

    route_points_js = [
        {
            "lat": depot_lat,
            "lon": depot_lon,
            "order": 0,
            "tier": "depot",
            "tier_num": 0,
            "label": "Kurtarma Ekibi Başlangıç Üssü (★)",
        }
    ]
    for s in stops:
        lat, lon = pixel_to_latlon(
            float(s["center_x"]), float(s["center_y"]), center_lat, center_lon
        )
        s_prob = float(s["damage_prob"])
        t_num = int(
            s.get("tier", 1 if s_prob >= prob_threshold else (2 if s_prob >= medium_threshold else 3))
        )
        s_tier = {1: "high", 2: "medium", 3: "low"}.get(t_num, "low")
        b_id = str(s["building_id"])
        route_points_js.append(
            {
                "lat": lat,
                "lon": lon,
                "order": int(s["order"]),
                "tier": s_tier,
                "tier_num": t_num,
                "id": b_id,
                "short_id": b_id.split("_")[-1],
                "prob_pct": round(s_prob * 100.0, 1),
                "risk": round(float(s["risk_score"]), 3),
                "step_dist": round(float(s.get("step_distance", 0.0)), 1),
            }
        )
    if return_to_depot and len(route_points_js) > 1:
        route_points_js.append(
            {
                "lat": depot_lat,
                "lon": depot_lon,
                "order": -1,
                "tier": "return",
                "tier_num": 0,
                "label": "Üsse Dönüş",
            }
        )

    route_json = json.dumps(route_points_js, ensure_ascii=False)
    base_css = _leaflet_base_css(height_px=height_px)
    c_high = unified_route_color or "#38bdf8"
    c_med = unified_route_color or "#ff9800"
    c_low = unified_route_color or "#4ade80"
    if unified_route_color:
        legend_html = f"""
      <div class="legend-title">En Kısa Optimize Rota</div>
      <div><span class="dot" style="background:#2563eb;border:1.5px solid #fff;"></span>Başlangıç Üssü (★)</div>
      <div><span class="line-swatch" style="background:{unified_route_color};"></span>Global Optimize Rota (Ağırlık + 2-opt/Or-opt)</div>
      <div><span class="dot" style="background:#ff3b30;border:1.5px solid #fff;"></span>Acil Müdahale Durağı</div>
      <div><span class="dot" style="background:#ff9800;border:1.5px solid #fff;"></span>Orta Riskli Durak</div>
      <div><span class="dot" style="background:#22c55e;border:1.5px solid #fff;"></span>Hasarsız / Düşük Riskli Durak</div>
    """
    else:
        legend_html = """
      <div class="legend-title">Katmanlı Rota Akışı</div>
      <div><span class="dot" style="background:#2563eb;border:1.5px solid #fff;"></span>Başlangıç Üssü (★)</div>
      <div><span class="line-swatch" style="background:#38bdf8;"></span>Katman 1 — Acil Müdahale (Kırmızı)</div>
      <div><span class="line-swatch" style="background:#ff9800;"></span>Katman 2 — Orta Riskli (Turuncu)</div>
      <div><span class="line-swatch" style="background:#4ade80;"></span>Katman 3 — Düşük Riskli (Yeşil)</div>
    """

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>{base_css}</style>
</head>
<body>
<div id="map"></div>
<script>
  const routePoints = {route_json};

  const satelliteLayer = L.tileLayer(
    'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
    {{ attribution: 'Esri World Imagery', maxZoom: 19 }}
  );
  const darkLayer = L.tileLayer(
    'https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
    {{ attribution: 'OpenStreetMap (Koyu Tema)', maxZoom: 19, className: 'dark-tiles' }}
  );
  const streetLayer = L.tileLayer(
    'https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
    {{ attribution: 'OpenStreetMap', maxZoom: 19 }}
  );

  const map = L.map('map', {{
    center: [{center_lat}, {center_lon}],
    zoom: 16,
    layers: [satelliteLayer],
    zoomControl: true
  }});

  L.control.layers(
    {{
      "Uydu": satelliteLayer,
      "Koyu": darkLayer,
      "Sokak": streetLayer
    }},
    null,
    {{ position: 'topright' }}
  ).addTo(map);

  const bounds = [];

  // 1. Sade, kesintisiz ve yüksek kontrastlı Optimize Rota çizgisi
  if (routePoints.length > 1) {{
    const segStyleByTier = {{
      high: {{ color: '{c_high}', weight: 3.6, opacity: 0.98, dash: null, arrowMinLen: 0.00035, arrowStep: 1, arrowSize: 14 }},
      medium: {{ color: '{c_med}', weight: 2.9, opacity: 0.94, dash: null, arrowMinLen: 0.00035, arrowStep: 1, arrowSize: 13 }},
      low: {{ color: '{c_low}', weight: 2.4, opacity: 0.90, dash: null, arrowMinLen: 0.00045, arrowStep: 1, arrowSize: 12 }},
      return: {{ color: '#cbd5e1', weight: 2.0, opacity: 0.78, dash: '6, 6', arrowMinLen: 0.00045, arrowStep: 1, arrowSize: 12 }}
    }};

    const tierSegCounter = {{ high: 0, medium: 0, low: 0, return: 0 }};

    for (let i = 0; i < routePoints.length - 1; i++) {{
      const a = routePoints[i];
      const b = routePoints[i + 1];
      const tierKey = b.tier in segStyleByTier ? b.tier : 'high';
      const st = segStyleByTier[tierKey];
      const segLatLngs = [[a.lat, a.lon], [b.lat, b.lon]];

      L.polyline(segLatLngs, {{
        color: '#020617',
        weight: st.weight + 2.0,
        opacity: st.opacity * 0.55,
        dashArray: st.dash
      }}).addTo(map);

      L.polyline(segLatLngs, {{
        color: st.color,
        weight: st.weight,
        opacity: st.opacity,
        dashArray: st.dash
      }}).addTo(map);

      const dLat = b.lat - a.lat;
      const dLon = b.lon - a.lon;
      const segLen = Math.hypot(dLat, dLon);
      const stepIdx = tierSegCounter[tierKey]++;
      if (stepIdx % st.arrowStep === 0 && segLen > st.arrowMinLen) {{
        const midLat = (a.lat + b.lat) / 2;
        const midLon = (a.lon + b.lon) / 2;
        const angleDeg = Math.atan2(dLon, dLat) * 180 / Math.PI;
        const sz = st.arrowSize;
        const svgArrow = `
          <svg width="${{sz}}" height="${{sz}}" viewBox="0 0 16 16"
               style="transform: rotate(${{angleDeg}}deg); display:block; filter: drop-shadow(0 0 2px rgba(0,0,0,0.9));">
            <polygon points="8,1 14,14 8,10.5 2,14" fill="${{st.color}}" stroke="#ffffff" stroke-width="1.4" stroke-linejoin="round"/>
          </svg>`;
        const arrowIcon = L.divIcon({{
          className: '',
          html: svgArrow,
          iconSize: [sz, sz],
          iconAnchor: [sz / 2, sz / 2]
        }});
        L.marker([midLat, midLon], {{ icon: arrowIcon, interactive: false, zIndexOffset: 650 }}).addTo(map);
      }}
    }}
  }}

  // 2. Başlangıç Üssü (Depot)
  const depotPt = routePoints[0];
  bounds.push([depotPt.lat, depotPt.lon]);
  const depotIcon = L.divIcon({{
    className: '',
    html: '<div class="depot-badge">★</div>',
    iconSize: [32, 32],
    iconAnchor: [16, 16]
  }});
  L.marker([depotPt.lat, depotPt.lon], {{ icon: depotIcon, zIndexOffset: 1000 }})
    .bindTooltip('<b>Kurtarma Ekibi Başlangıç Üssü (★)</b>', {{ direction: 'top', offset: [0, -14] }})
    .bindPopup('<b>Kurtarma Ekibi Başlangıç Üssü (★)</b><br/>Operasyon çıkış merkezi')
    .addTo(map);

  // 3. Yalnızca Aktif Rotadaki Numaralı Duraklar (1, 2, 3...)
  routePoints.slice(1).forEach(p => {{
    if (p.order <= 0) return;
    bounds.push([p.lat, p.lon]);
    const isHigh = p.tier === 'high';
    const isMed = p.tier === 'medium';
    const badgeClass = isHigh ? 'stop-badge' : (isMed ? 'stop-badge-medium' : 'stop-badge-low');
    const sz = isHigh ? 24 : (isMed ? 21 : 19);
    const titleColor = isHigh ? '#ff6b6b' : (isMed ? '#ffa726' : '#4ade80');
    const tierLabel = isHigh ? 'Katman 1 — Acil Müdahale' : (isMed ? 'Katman 2 — Orta Riskli' : 'Katman 3 — Düşük Riskli');

    const infoHtml = `
      <div style="min-width:190px;">
        <div style="font-weight:800;color:${{titleColor}};margin-bottom:4px;">
          Durak #${{p.order}} · ${{p.short_id}}
        </div>
        <div><b>Öncelik:</b> ${{tierLabel}}</div>
        <div><b>Hasar Olasılığı (P_i):</b> %${{p.prob_pct}}</div>
        <div><b>Risk Skoru (R_i):</b> ${{p.risk}}</div>
        <div><b>Segment Mesafesi:</b> ${{p.step_dist}} br</div>
      </div>`;

    const stopIcon = L.divIcon({{
      className: '',
      html: `<div class="${{badgeClass}}">${{p.order}}</div>`,
      iconSize: [sz, sz],
      iconAnchor: [sz / 2, sz / 2]
    }});
    L.marker([p.lat, p.lon], {{ icon: stopIcon, zIndexOffset: isHigh ? 900 : (isMed ? 800 : 700) }})
      .bindTooltip(infoHtml, {{ direction: 'top', offset: [0, -10] }})
      .bindPopup(infoHtml)
      .addTo(map);
  }});

  const legend = L.control({{ position: 'bottomleft' }});
  legend.onAdd = function() {{
    const div = L.DomUtil.create('div', 'map-legend');
    div.innerHTML = `{legend_html}`;
    return div;
  }};
  legend.addTo(map);

  if (bounds.length > 0) {{
    map.fitBounds(bounds, {{ padding: [36, 36], maxZoom: 17 }});
  }}
</script>
</body>
</html>
"""


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 3.4rem;
            padding-bottom: 2rem;
        }
        .kpi-card {
            background: linear-gradient(145deg, rgba(30, 35, 46, 0.92), rgba(20, 24, 33, 0.95));
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 14px;
            padding: 18px 20px;
            min-height: 132px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
        }
        .kpi-label {
            font-size: 0.80rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 6px;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #f8fafc;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #94a3b8;
            margin-top: 6px;
        }
        .region-card {
            background: rgba(24, 29, 40, 0.85);
            border-radius: 12px;
            padding: 14px 16px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 10px;
        }
        .mission-step {
            background: rgba(30, 36, 48, 0.88);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 10px;
            padding: 10px 12px;
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str, accent: str = "#38bdf8") -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Afet Hasar Tespiti ve Rota Planlama Sistemi",
        layout="wide",
    )
    inject_custom_css()

    mod_prioritize, mod_route, mod_app, mod_live = get_pipeline_modules()

    # -------------------------------------------------------------------------
    # SIDEBAR — Canlı Senaryo, Veri Yükleme ve Parametreler
    # -------------------------------------------------------------------------
    st.sidebar.header("Senaryo ve Parametreler")

    source_options = [
        "Yeni Deprem Veri Seti Yükle (Canlı Analiz)",
        "Mevcut Çıktılar (predictions.csv)",
        "Sentetik Demo Senaryosu",
        "Kırpılmış Bina Metaverisi (buildings_metadata.csv)",
    ]
    default_source_idx = 1 if (OUTPUTS_DIR / "predictions.csv").exists() else 2
    source_mode = st.sidebar.selectbox("Veri Kaynağı", source_options, index=default_source_idx)

    uploaded_files = None
    upload_min_size = 35
    upload_grid_dim = 6
    upload_max_samples = 60
    upload_use_keras = False
    geo_override = "auto"
    custom_geo: Optional[Tuple[float, float, str]] = None

    if source_mode == "Yeni Deprem Veri Seti Yükle (Canlı Analiz)":
        st.sidebar.info(
            "Desteklenen formatlar:\n"
            "- xBD sahnesi: `.png`/`.jpg` + `.json` (veya `.zip`)\n"
            "- Tek ham uydu/İHA görüntüsü (`.png`/`.jpg`)\n"
            "- Çoklu bina görselleri veya Kaggle `.zip` arşivi"
        )
        if "_uploader_key" not in st.session_state:
            st.session_state["_uploader_key"] = 0

        uploaded_files = st.sidebar.file_uploader(
            "Deprem Görüntüsü / Veri Seti Yükle",
            type=["png", "jpg", "jpeg", "tif", "tiff", "json", "zip"],
            accept_multiple_files=True,
            key=f"live_uploader_{st.session_state['_uploader_key']}",
        )
        if uploaded_files:
            if st.sidebar.button("Tümünü Sil", use_container_width=True):
                st.session_state["_uploader_key"] += 1
                st.session_state.pop("_live_upload_sig", None)
                st.session_state.pop("_live_upload_res", None)
                st.rerun()
        geo_labels = {
            "auto": "Otomatik (Dosya Adından)",
            "search": "Yer / Şehir Adı Ara (Dünya Geneli)",
            "manual": "Manuel Koordinat Gir (Enlem / Boylam)",
            "kahramanmaras": "Kahramanmaraş (Türkiye)",
            "hatay": "Hatay / Antakya (Türkiye)",
            "istanbul": "İstanbul / Marmara (Türkiye)",
            "izmir": "İzmir (Türkiye)",
            "palu": "Palu (Endonezya)",
            "mexico": "Meksika (CDMX)",
        }
        geo_override = st.sidebar.selectbox(
            "Harita Coğrafi Konumu",
            options=list(geo_labels.keys()),
            format_func=lambda k: geo_labels[k],
            index=0,
        )
        if geo_override == "search":
            place_query = st.sidebar.text_input(
                "Şehir, İlçe veya Bölge Adı",
                placeholder="Örn: Adıyaman, Malatya, Elazığ, Tokyo...",
            )
            if place_query.strip():
                found = geocode_place_name(place_query)
                if found is not None:
                    custom_geo = found
                    st.sidebar.caption(
                        f"Bulunan konum: {found[2]} ({found[0]:.4f}, {found[1]:.4f})"
                    )
                else:
                    st.sidebar.warning(
                        "Konum bulunamadı. Farklı bir yazım deneyin veya 'Manuel Koordinat Gir' seçeneğini kullanın."
                    )
        elif geo_override == "manual":
            col_lat, col_lon = st.sidebar.columns(2)
            manual_lat = col_lat.number_input(
                "Enlem (Lat)", min_value=-89.9, max_value=89.9, value=37.7648, format="%.4f"
            )
            manual_lon = col_lon.number_input(
                "Boylam (Lon)", min_value=-179.9, max_value=179.9, value=38.2786, format="%.4f"
            )
            manual_label = st.sidebar.text_input(
                "Bölge Etiketi (Opsiyonel)", value="Özel Afet Bölgesi"
            )
            custom_geo = (float(manual_lat), float(manual_lon), manual_label.strip() or "Özel Afet Bölgesi")
        col_up1, col_up2 = st.sidebar.columns(2)
        upload_min_size = int(col_up1.number_input("Min. Bina (px)", min_value=15, max_value=120, value=35))
        upload_grid_dim = int(col_up2.number_input("Izgara (NxN)", min_value=3, max_value=10, value=6))
        upload_max_samples = int(
            st.sidebar.slider(
                "Büyük Arşiv Maks. Örnek Sayısı",
                min_value=12,
                max_value=120,
                value=60,
                step=6,
                help="Büyük ZIP arşivlerinde bellek taşmasını önlemek için dengeli örnekleme limiti.",
            )
        )
        if (MODELS_DIR / "mobilenetv2_damage_classifier.keras").exists():
            upload_use_keras = st.sidebar.checkbox(
                "Yerel MobileNetV2 Keras Modelini Kullan (İzole Alt İşlem)",
                value=False,
                help="İşaretlenirse eğitilmiş .keras modeli ayrı bir alt işlemde çalıştırılır; aksi halde hızlı görsel analizör kullanılır.",
            )

    demo_seed = 42
    if source_mode == "Sentetik Demo Senaryosu":
        demo_seed = int(
            st.sidebar.number_input("Demo Rastgelelik Tohumu (Seed)", min_value=1, max_value=9999, value=42)
        )

    start_x = 100.0
    start_y = 100.0

    st.sidebar.subheader("Eşik Değerleri")
    prob_threshold = st.sidebar.slider(
        "Müdahale Adayı Eşiği (P_i >=)",
        min_value=0.10,
        max_value=0.95,
        value=0.70,
        step=0.05,
    )
    low_density_pct = st.sidebar.slider(
        "Düşük/Orta Yoğunluk Eşiği (ρ %)",
        min_value=0.1,
        max_value=5.0,
        value=0.5,
        step=0.1,
    )
    critical_density_pct = st.sidebar.slider(
        "Kritik Bölge Yoğunluk Eşiği (ρ %)",
        min_value=max(0.5, low_density_pct + 0.5),
        max_value=25.0,
        value=max(3.0, low_density_pct + 0.5),
        step=0.5,
    )

    st.sidebar.subheader("Rota Seçenekleri")
    critical_only = st.sidebar.checkbox("Yalnızca CRITICAL bölgeleri rotaya al", value=True)
    include_medium_in_route = st.sidebar.checkbox(
        "Orta riskli (ikincil) binaları da rotaya ekle (P >= 0.45)", value=False
    )
    include_low_in_route = st.sidebar.checkbox(
        "Hasarsız / Düşük riskli binaları da rotaya ekle", value=False
    )
    return_to_depot = st.sidebar.checkbox("Başlangıç noktasına geri dön", value=False)
    max_stops_val = int(
        st.sidebar.number_input("Maksimum durak (0 = sınırsız)", min_value=0, max_value=500, value=0)
    )
    max_stops = max_stops_val if max_stops_val > 0 else None

    save_live_outputs = st.sidebar.button(
        "Güncel Senaryoyu Kaydet (data/outputs/)", use_container_width=True
    )

    # -------------------------------------------------------------------------
    # CANLI HESAPLAMA (Katman 1-2 Canlı Yükleme + Katman 3 + Katman 4)
    # -------------------------------------------------------------------------
    uploaded_patches = []
    live_upload_info: Optional[Dict[str, object]] = None

    if source_mode == "Yeni Deprem Veri Seti Yükle (Canlı Analiz)":
        if uploaded_files:
            try:
                upload_signature = (
                    tuple((uf.name, int(uf.size)) for uf in uploaded_files),
                    upload_min_size,
                    upload_grid_dim,
                    upload_max_samples,
                    upload_use_keras,
                    (SRC_DIR / "live_inference.py").stat().st_mtime,
                )
                if st.session_state.get("_live_upload_sig") == upload_signature:
                    base_df, uploaded_patches, live_upload_info = st.session_state["_live_upload_res"]
                else:
                    with st.spinner(
                        "Yüklenen deprem veri seti analiz ediliyor ve hasar olasılıkları hesaplanıyor..."
                    ):
                        base_df, uploaded_patches, live_upload_info = mod_live.process_uploaded_dataset(
                            uploaded_files=uploaded_files,
                            model_path=MODELS_DIR / "mobilenetv2_damage_classifier.keras",
                            min_size=upload_min_size,
                            grid_dim=upload_grid_dim,
                            max_samples=upload_max_samples,
                            use_keras_model=upload_use_keras,
                        )
                    st.session_state["_live_upload_sig"] = upload_signature
                    st.session_state["_live_upload_res"] = (
                        base_df,
                        uploaded_patches,
                        live_upload_info,
                    )
                active_source_label = f"Canlı Yükleme — {live_upload_info['ingest_mode']}"
            except Exception as exc:
                st.error(f"Yüklenen veri seti işlenemedi: {exc}")
                base_df, active_source_label = load_source_dataframe(
                    "Sentetik Demo Senaryosu", mod_app, demo_seed
                )
        else:
            base_df, active_source_label = load_source_dataframe(
                "Mevcut Çıktılar (predictions.csv)", mod_app, demo_seed
            )
    else:
        base_df, active_source_label = load_source_dataframe(source_mode, mod_app, demo_seed)

    medium_threshold = min(0.45, max(0.10, prob_threshold - 0.05))

    scored_df, regional_summaries = mod_prioritize.prioritize_buildings(
        buildings_df=base_df,
        prob_column="damage_prob",
        prob_threshold=prob_threshold,
        low_density_threshold=low_density_pct / 100.0,
        critical_density_threshold=critical_density_pct / 100.0,
    )

    live_outputs_dir = OUTPUTS_DIR if save_live_outputs else (OUTPUTS_DIR / "_live_preview")
    route_payload = mod_route.plan_rescue_route(
        risk_df=scored_df,
        outputs_dir=live_outputs_dir,
        start_x=float(start_x),
        start_y=float(start_y),
        coord_mode="euclidean",
        critical_only=critical_only,
        return_to_depot=return_to_depot,
        max_stops=max_stops,
        intervention_threshold=prob_threshold,
        medium_threshold=medium_threshold,
        include_medium=include_medium_in_route,
        include_low=include_low_in_route,
    )

    if save_live_outputs:
        scored_df.to_csv(OUTPUTS_DIR / "risk_scores.csv", index=False)
        (OUTPUTS_DIR / "regional_summary.json").write_text(
            json.dumps(regional_summaries, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        st.sidebar.success("Senaryo çıktıları data/outputs/ altına kaydedildi.")

    filtering_stats = read_json_if_exists(PROCESSED_DIR / "filtering_stats.json")
    eval_report = read_json_if_exists(OUTPUTS_DIR / "evaluation_report.json")
    cropped_meta_df = read_csv_if_exists(CROPPED_DIR / "buildings_metadata.csv")
    rejected_df = read_csv_if_exists(PROCESSED_DIR / "rejected_buildings.csv")

    # -------------------------------------------------------------------------
    # ÜST BAŞLIK, BÖLGE SEÇİMİ VE DİNAMİK KPI KARTLARI
    # -------------------------------------------------------------------------
    st.markdown("## Afet Hasar Tespiti ve Arama-Kurtarma Karar Destek Sistemi")
    st.caption(
        f"Aktif Veri Kaynağı: {active_source_label}  |  Toplam Taranan Bina/Bölge: {len(scored_df)}"
    )
    if source_mode == "Yeni Deprem Veri Seti Yükle (Canlı Analiz)" and not uploaded_files:
        st.info(
            "Canlı Deprem Analizi Hazır: Sol panelden yeni bir uydu görüntüsü (.png/.jpg), "
            "xBD sahne çifti (.png + .json), .zip arşivi veya çoklu bina görselleri yükleyin. "
            "Dosya yüklenene kadar örnek veri gösterilmektedir."
        )

    region_ids = [r["region_id"] for r in regional_summaries] if regional_summaries else []
    selected_region: Optional[str] = None
    selected_reg_summary: Optional[Dict] = regional_summaries[0] if regional_summaries else None
    region_buildings_df = scored_df.copy()
    region_route = route_payload
    global_opt_route = route_payload

    if region_ids:
        col_sel, col_info = st.columns([1.4, 2.0])
        with col_sel:
            selected_region = st.selectbox(
                "Odaklanılacak Afet Bölgesi",
                options=region_ids,
                index=0,
                format_func=lambda rid: (
                    f"{get_geo_center(rid, geo_override=geo_override, custom_geo=custom_geo)[2]}  •  [{next((r['priority_code'] for r in regional_summaries if r['region_id'] == rid), '-')}]"
                ),
            )
        selected_reg_summary = next(
            (r for r in regional_summaries if r["region_id"] == selected_region),
            regional_summaries[0],
        )
        with col_info:
            s_pr = selected_reg_summary["priority_code"]
            s_lbl, s_col, s_bg = priority_tr_badge(s_pr)
            _, _, sel_title = get_geo_center(
                selected_region, geo_override=geo_override, custom_geo=custom_geo
            )
            st.markdown(
                f"""
                <div style="margin-top:26px;padding:10px 16px;border-radius:10px;background:{s_bg};
                border:1px solid {s_col};color:#f8fafc;font-size:0.90rem;display:flex;
                flex-wrap:wrap;align-items:center;gap:10px;">
                <span style="font-weight:700;color:#ffffff;">{sel_title}</span>
                <span style="opacity:0.45;">|</span>
                <b style="color:{s_col};">{s_lbl}</b>
                <span style="opacity:0.45;">•</span>
                <span>Hasar Yoğunluğu: <b>%{selected_reg_summary['damage_density_pct']:.2f}</b></span>
                <span style="opacity:0.45;">•</span>
                <span>Acil Müdahale: <b>{selected_reg_summary['candidate_buildings']} / {selected_reg_summary['total_buildings']} bina</b></span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        region_buildings_df = scored_df[scored_df["region_id"] == selected_region].copy()

        region_route = mod_route.plan_rescue_route(
            risk_df=region_buildings_df,
            outputs_dir=OUTPUTS_DIR / "_live_preview_map",
            start_x=float(start_x),
            start_y=float(start_y),
            coord_mode="euclidean",
            critical_only=False,
            return_to_depot=return_to_depot,
            max_stops=max_stops,
            intervention_threshold=prob_threshold,
            medium_threshold=medium_threshold,
            include_medium=include_medium_in_route,
            include_low=include_low_in_route,
        )

        global_opt_route = mod_route.plan_global_optimized_route(
            risk_df=region_buildings_df,
            outputs_dir=OUTPUTS_DIR / "_live_preview_global_map",
            start_x=float(start_x),
            start_y=float(start_y),
            coord_mode="euclidean",
            critical_only=False,
            return_to_depot=return_to_depot,
            max_stops=max_stops,
            intervention_threshold=prob_threshold,
            medium_threshold=medium_threshold,
            include_medium=include_medium_in_route,
            include_low=include_low_in_route,
        )

    # 4 Dinamik KPI Kartı (Aktif veri seti ve seçili bölgeye göre anında güncellenir)
    active_priority = selected_reg_summary["priority_code"] if selected_reg_summary else "LOW"
    active_rho_pct = selected_reg_summary["damage_density_pct"] if selected_reg_summary else 0.0
    active_candidates = selected_reg_summary["candidate_buildings"] if selected_reg_summary else 0
    active_total = selected_reg_summary["total_buildings"] if selected_reg_summary else len(scored_df)
    pr_label, pr_color, _ = priority_tr_badge(active_priority)

    n_critical_regions = sum(1 for r in regional_summaries if r["priority_code"] == "CRITICAL")
    tiered_dist = float(region_route.get("optimized_distance", 0.0))
    global_dist = float(global_opt_route.get("optimized_distance", 0.0))
    unit = "km" if region_route.get("distance_unit") == "km" else "br"
    best_saved_pct = max(
        float(region_route.get("distance_saved_pct", 0.0)),
        float(global_opt_route.get("distance_saved_pct", 0.0)),
    )

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_kpi_card(
            "Seçili Bölge Alarm Seviyesi",
            active_priority,
            pr_label,
            accent=pr_color,
        )
    with c2:
        render_kpi_card(
            "Acil Müdahale Hedefi",
            f"{active_candidates} Bina",
            f"Seçili bölgedeki {active_total} bina içinden (P >= %{int(prob_threshold * 100)})",
            accent="#ff4b4b",
        )
    with c3:
        render_kpi_card(
            "Bölgesel Hasar Yoğunluğu",
            f"%{active_rho_pct:.2f}",
            f"Veri setinde toplam {n_critical_regions} kritik bölge tespit edildi",
            accent="#ffa726",
        )
    with c4:
        render_kpi_card(
            "Rota Optimizasyon Kazanımı",
            f"%{best_saved_pct:.1f}",
            f"En kısa rota: {global_dist:.1f} {unit} ({global_opt_route.get('total_stops', 0)} hedef)",
            accent="#38bdf8",
        )

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # SEKMELER (Kurumsal ve Emojisiz Sekme Başlıkları)
    # -------------------------------------------------------------------------
    tab_map, tab_scores, tab_quality, tab_model, tab_raw = st.tabs(
        [
            "Harita ve Rota Analizi",
            "Risk Skorları ve Rota Detayları",
            "Veri Kalitesi ve Ayıklama",
            "Model Performansı (MobileNetV2)",
            "Ham JSON ve Çıktılar",
        ]
    )

    # =========================================================================
    # SEKME 1: OPERASYONEL HARİTA VE KURTARMA ROTASI
    # =========================================================================
    with tab_map:
        if selected_region is not None and selected_reg_summary is not None:
            if live_upload_info is not None:
                has_json = int(live_upload_info.get("num_jsons_uploaded", 0)) > 0
                coord_source_note = (
                    "xBD JSON WKT Poligon Koordinatları"
                    if has_json
                    else "Temsili Izgara Koordinatı (Yüklenen görsellerde GPS/JSON konum verisi bulunmadığı için seçili bölge merkezine yerleştirildi)"
                )
                st.success(
                    f"Canlı Analiz Tamamlandı — "
                    f"Mod: {live_upload_info['ingest_mode']}  |  "
                    f"Algı Motoru: {live_upload_info['engine_name']}  |  "
                    f"Analiz Edilen Kayıt: {live_upload_info['num_patches_scored']}"
                )
                st.caption(f"Konum Kaynağı: {coord_source_note}")
                if uploaded_patches:
                    with st.expander("Otomatik Etiketlenen Yüklenmiş Görselleri İncele (İlk 18)", expanded=False):
                        prob_lookup = dict(
                            zip(scored_df["building_id"].astype(str), scored_df["damage_prob"].astype(float))
                        )
                        sorted_patches = sorted(
                            uploaded_patches,
                            key=lambda p: prob_lookup.get(p.building_id, 0.0),
                            reverse=True,
                        )[:18]
                        gal_cols = st.columns(6)
                        for idx_p, patch in enumerate(sorted_patches):
                            p_val = prob_lookup.get(patch.building_id, 0.0)
                            if p_val >= prob_threshold:
                                tag = f"ACİL (%{p_val * 100:.0f})"
                            elif p_val >= medium_threshold:
                                tag = f"ORTA (%{p_val * 100:.0f})"
                            else:
                                tag = f"HASARSIZ (%{p_val * 100:.0f})"
                            with gal_cols[idx_p % 6]:
                                st.image(patch.pil_image, caption=f"{tag}\n{patch.building_id[-12:]}", use_container_width=True)

            # 3 AYRI HARİTA MİMARİSİ (Alt Alta, Tam Genişlik)
            n_reg_high = int((region_buildings_df["damage_prob"] >= prob_threshold).sum())
            n_reg_med = int(
                (
                    (region_buildings_df["damage_prob"] >= medium_threshold)
                    & (region_buildings_df["damage_prob"] < prob_threshold)
                ).sum()
            )
            n_reg_low = int((region_buildings_df["damage_prob"] < medium_threshold).sum())

            st.markdown("### 1. Harita — Bölgesel Hasar ve Öncelik Dağılımı")
            st.caption(
                f"Rota çizgisi olmadan saf hasar dağılımı  |  "
                f"Acil Müdahale: {n_reg_high} bina  |  Orta Riskli: {n_reg_med} bina  |  "
                f"Hasarsız / Düşük Riskli: {n_reg_low} bina"
            )
            damage_map_html = build_damage_distribution_map(
                region_df=region_buildings_df,
                depot=(float(start_x), float(start_y)),
                region_id=selected_region,
                prob_threshold=prob_threshold,
                medium_threshold=medium_threshold,
                height_px=500,
                geo_override=geo_override,
                custom_geo=custom_geo,
            )
            components.html(damage_map_html, height=515)

            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

            st.markdown("### 2. Harita — Katmanlı Kurtarma Rotası (Öncelik Sıralı)")
            st.caption(
                "Yalnızca aktif rota düğümleri  |  Kesintisiz, katman renkli güzergah (Katman 1 Mavi -> Katman 2 Turuncu -> Katman 3 Yeşil)"
            )
            route_map_html = build_rescue_route_map(
                stops=region_route.get("stops", []),
                depot=(float(start_x), float(start_y)),
                region_id=selected_region,
                prob_threshold=prob_threshold,
                medium_threshold=medium_threshold,
                return_to_depot=return_to_depot,
                height_px=520,
                geo_override=geo_override,
                custom_geo=custom_geo,
            )
            components.html(route_map_html, height=535)

            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

            diff_pct = (
                ((tiered_dist - global_dist) / tiered_dist) * 100.0
                if tiered_dist > 0
                else 0.0
            )

            st.markdown("### 3. Harita — Optimize Edilmiş En Kısa Rota (Ağırlık ve Mesafe Bazlı)")
            st.caption(
                "Tüm aktif düğümlerin risk ağırlığı (R_i) ve mesafesi (d_ij) birlikte değerlendirilerek "
                "Global Risk-Ağırlıklı En Yakın Komşu + 2-opt & Or-opt ile en kısa toplam mesafeli güzergah hesaplanır."
            )

            cmp1, cmp2, cmp3 = st.columns(3)
            cmp1.metric("2. Harita (Katmanlı Mesafe)", f"{tiered_dist:.1f} {unit}")
            cmp2.metric(
                "3. Harita (En Kısa Optimize Mesafe)",
                f"{global_dist:.1f} {unit}",
                delta=f"-%{max(0.0, diff_pct):.1f} daha kısa" if diff_pct > 0.05 else "Eşit mesafe",
                delta_color="normal",
            )
            cmp3.metric(
                "Global Optimizasyon Kazanımı",
                f"%{float(global_opt_route.get('distance_saved_pct', 0.0)):.1f}",
            )

            global_map_html = build_rescue_route_map(
                stops=global_opt_route.get("stops", []),
                depot=(float(start_x), float(start_y)),
                region_id=selected_region,
                prob_threshold=prob_threshold,
                medium_threshold=medium_threshold,
                return_to_depot=return_to_depot,
                height_px=520,
                unified_route_color="#facc15",
                geo_override=geo_override,
                custom_geo=custom_geo,
            )
            components.html(global_map_html, height=535)

            # HARİTALARIN HEMEN ALTI: SÖZEL GÜZERGAH DÖKÜMÜ
            st.divider()
            st.markdown("### Optimize Edilmiş Rota Güzergahı")

            it_tab_global, it_tab_tiered = st.tabs(
                [
                    "3. Harita — En Kısa Optimize Güzergah (Ağırlık + Mesafe)",
                    "2. Harita — Katmanlı Öncelik Güzergahı (K1 -> K2 -> K3)",
                ]
            )

            def _render_route_itinerary(
                route_obj: Dict,
                file_prefix: str,
                group_by_stage: bool = True,
            ) -> None:
                r_stops = route_obj.get("stops", [])
                r_counts = route_obj.get("tier_counts", {"1": 0, "2": 0, "3": 0})
                r_unit = "km" if route_obj.get("distance_unit") == "km" else "br"
                r_t1 = int(r_counts.get("1", 0))
                r_t2 = int(r_counts.get("2", 0))
                r_t3 = int(r_counts.get("3", 0))

                parts = []
                if r_t1 > 0:
                    parts.append(f"K1 Acil ({r_t1})")
                if r_t2 > 0:
                    parts.append(f"K2 Orta ({r_t2})")
                if r_t3 > 0:
                    parts.append(f"K3 Düşük ({r_t3})")
                flow_str = (" -> " if group_by_stage else " | ").join(parts) if parts else "Aktif durak yok"

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Toplam Durak Sayısı", f"{len(r_stops)} bina")
                s2.metric("Acil Müdahale Durağı", f"{r_t1} bina")
                s3.metric(
                    "Toplam Tahmini Mesafe",
                    f"{route_obj.get('optimized_distance', 0):.1f} {r_unit}",
                    delta=f"%{route_obj.get('distance_saved_pct', 0):.1f} optimizasyon kazanımı",
                )
                s4.metric("Durak Dağılımı", flow_str)

                if not r_stops:
                    st.warning(
                        "Mevcut eşik değerleriyle rotaya girecek aktif müdahale hedefi bulunamadı."
                    )
                    return

                tier_stage_meta = {
                    1: ("1. Aşama — Acil Müdahale Hedefleri (Öncelikli)", "#ff4b4b", "Acil Müdahale"),
                    2: ("2. Aşama — Orta Riskli İkincil Kontrol", "#ffa726", "Orta Riskli"),
                    3: ("3. Aşama — Düşük Riskli Tarama", "#4ade80", "Düşük Riskli"),
                }

                prev_html = "Kurtarma Ekibi Başlangıç Üssü (<code>★</code>)"
                active_tier: Optional[int] = None
                step_blocks: List[str] = []

                for stp in r_stops:
                    t = int(stp.get("tier", 1))
                    t_header, t_color, t_short = tier_stage_meta.get(
                        t, (f"{t}. Aşama — Katman {t}", "#94a3b8", f"Katman {t}")
                    )
                    if group_by_stage and t != active_tier:
                        step_blocks.append(
                            f"<div style='margin:12px 0 6px 0;padding:6px 12px;border-left:4px solid {t_color};"
                            f"background:rgba(255,255,255,0.04);font-weight:700;color:{t_color};font-size:0.92rem;'>"
                            f"{t_header}</div>"
                        )
                        active_tier = t

                    order_num = int(stp["order"])
                    short_id = str(stp.get("building_id", f"B{order_num}")).split("_")[-1]
                    curr_html = f"<b>Durak #{order_num} ({short_id})</b>"
                    step_blocks.append(
                        f"<div style='padding:4px 12px;font-size:0.88rem;color:#e2e8f0;line-height:1.6;'>"
                        f"<b>Adım {order_num}:</b> {prev_html} &rarr; {curr_html} "
                        f"<span style='color:#94a3b8;'>| Öncelik: <b style='color:{t_color};'>{t_short}</b> "
                        f"| Risk Skoru (R_i): <b>{float(stp['risk_score']):.2f}</b> "
                        f"| Segment Mesafesi: <b>{float(stp['step_distance']):.1f} {r_unit}</b></span></div>"
                    )
                    prev_html = curr_html

                if return_to_depot:
                    step_blocks.append(
                        f"<div style='margin-top:10px;padding:6px 12px;border-left:4px solid #94a3b8;"
                        f"background:rgba(255,255,255,0.04);font-size:0.88rem;color:#cbd5e1;'>"
                        f"<b>Dönüş:</b> {prev_html} &rarr; <b>Kurtarma Ekibi Başlangıç Üssü (<code>★</code>)</b> "
                        f"<span style='color:#94a3b8;'>| Öncelik: Üsse Dönüş "
                        f"| Segment Mesafesi: <b>{float(route_obj.get('return_distance', 0.0)):.1f} {r_unit}</b></span></div>"
                    )

                st.markdown(
                    "<div style='max-height:380px;overflow-y:auto;padding:10px 12px;border-radius:12px;"
                    "background:rgba(16,20,28,0.88);border:1px solid rgba(255,255,255,0.09);'>"
                    + "".join(step_blocks)
                    + "</div>",
                    unsafe_allow_html=True,
                )

                narrative_text = mod_route.format_route_narrative(route_obj)
                col_dl, col_cp = st.columns([1, 3])
                with col_dl:
                    st.download_button(
                        label="Güzergah Raporunu İndir (.txt)",
                        data=narrative_text.encode("utf-8"),
                        file_name=f"{file_prefix}_{selected_region}.txt",
                        mime="text/plain",
                        use_container_width=True,
                        key=f"dl_{file_prefix}_{selected_region}",
                    )
                with col_cp:
                    with st.expander("Tam Güzergah Metnini Görüntüle / Kopyala"):
                        st.code(narrative_text, language="text")

            with it_tab_global:
                _render_route_itinerary(
                    global_opt_route, file_prefix="en_kisa_optimize_guzergah", group_by_stage=False
                )
            with it_tab_tiered:
                _render_route_itinerary(
                    region_route, file_prefix="katmanli_kurtarma_guzergahi", group_by_stage=True
                )
        else:
            st.info("Haritada gösterilecek bina verisi bulunamadı.")

    # =========================================================================
    # SEKME 2: RİSK SKORLARI & ROTA DETAYLARI (Teknik Tablolar & Klasik Harita)
    # =========================================================================
    with tab_scores:
        st.subheader("Bölgesel Hasar Yoğunluğu Tablosu")
        if regional_summaries:
            reg_df = pd.DataFrame(regional_summaries)[
                [
                    "region_id",
                    "total_buildings",
                    "candidate_buildings",
                    "damage_density_pct",
                    "priority_code",
                    "priority_label_tr",
                    "max_risk_score",
                ]
            ].rename(
                columns={
                    "region_id": "Bölge / Sahne",
                    "total_buildings": "Toplam Bina",
                    "candidate_buildings": "Müdahale Adayı",
                    "damage_density_pct": "Hasar Yoğunluğu ρ (%)",
                    "priority_code": "Risk Seviyesi",
                    "priority_label_tr": "Açıklama",
                    "max_risk_score": "Maks. Risk (R_i)",
                }
            )
            st.dataframe(reg_df, use_container_width=True, hide_index=True)

        st.divider()
        col_tbl_stops, col_png = st.columns([1.2, 1.0])

        with col_tbl_stops:
            st.subheader("Ziyaret Edilen Düğüm / Durak Sırası")
            depot = route_payload.get("depot", {"x": start_x, "y": start_y})
            st.caption(
                f"Başlangıç (Depot): ({depot['x']}, {depot['y']}) • "
                f"Kapsam: `{route_payload.get('selection_scope', '-')}` • "
                f"Toplam Mesafe: {route_payload.get('optimized_distance', 0):.1f} {route_payload.get('distance_unit', 'px')} "
                f"(%{route_payload.get('distance_saved_pct', 0):.1f} kazanım)"
            )
            stops = route_payload.get("stops", [])
            if stops:
                stop_cols = [
                    c
                    for c in [
                        "order",
                        "tier",
                        "priority_tier_label",
                        "building_id",
                        "center_x",
                        "center_y",
                        "damage_prob",
                        "risk_score",
                        "step_distance",
                        "cumulative_distance",
                    ]
                    if c in stops[0]
                ]
                stops_df = pd.DataFrame(stops)[stop_cols].rename(
                    columns={
                        "order": "Sıra",
                        "tier": "Katman",
                        "priority_tier_label": "Öncelik Katmanı",
                        "building_id": "Bina ID",
                        "center_x": "X",
                        "center_y": "Y",
                        "damage_prob": "P_i",
                        "risk_score": "R_i",
                        "step_distance": "Adım Mesafesi",
                        "cumulative_distance": "Toplam Mesafe",
                    }
                )
                st.dataframe(stops_df, use_container_width=True, hide_index=True, height=390)
            else:
                st.warning("Mevcut eşik değerleriyle rotaya girecek aktif müdahale adayı bulunamadı.")

        with col_png:
            st.subheader("Klasik Koordinat Rota Grafiği (route_map.png)")
            map_path = live_outputs_dir / "route_map.png"
            if map_path.exists():
                st.image(str(map_path), use_container_width=True)
            else:
                st.info("Statik rota grafiği henüz oluşturulmadı.")

        st.divider()
        st.subheader("Bina Bazlı Risk Skorları Tablosu (risk_scores.csv)")
        only_candidates_view = st.checkbox("Yalnızca aktif müdahale adaylarını göster", value=False)
        table_df = scored_df[scored_df["is_intervention_candidate"]] if only_candidates_view else scored_df
        display_cols = [
            c
            for c in [
                "priority_order",
                "building_id",
                "region_id",
                "region_priority",
                "damage_prob",
                "area_norm",
                "risk_score",
                "is_intervention_candidate",
                "center_x",
                "center_y",
                "area_px",
            ]
            if c in table_df.columns
        ]
        st.dataframe(table_df[display_cols], use_container_width=True, hide_index=True)

    # =========================================================================
    # SEKME 3: VERİ KALİTESİ VE GÖRSEL AYIKLAMA
    # =========================================================================
    with tab_quality:
        st.subheader("Veri Kalitesi Filtreleme Özeti (50 px+ & Alan/En-Boy Filtreleri)")

        review_damaged_path = PROCESSED_DIR / "review_damaged_grid.png"
        if not isinstance(filtering_stats, dict) or not review_damaged_path.exists():
            try:
                mod_qa = _load_module("quality_artifacts_dash", "generate_quality_artifacts.py")
                mod_qa.ensure_quality_artifacts(
                    processed_dir=PROCESSED_DIR,
                    cropped_dir=CROPPED_DIR,
                )
                filtering_stats = read_json_if_exists(PROCESSED_DIR / "filtering_stats.json")
            except Exception:
                pass

        if isinstance(filtering_stats, dict):
            if filtering_stats.get("synthetic_preview"):
                st.caption(
                    "Not: Bu sekmede gösterilen metrikler ve önizleme ızgarası, ham xBD verisi "
                    "bulunmadığı için sunum amaçlı sentetik demo senaryosu (seed=42) üzerinden üretilmiştir."
                )

            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Taranan Poligon", f"{int(filtering_stats.get('total_polygons_seen', 0)):,}")
            q2.metric("< 50 px Elenen", f"{int(filtering_stats.get('skipped_small_size', 0)):,}")
            q3.metric(
                "Alan / En-Boy Elenen",
                f"{int(filtering_stats.get('skipped_large_area_outlier', 0)) + int(filtering_stats.get('skipped_aspect_ratio', 0)):,}",
            )
            q4.metric("Görsel Ayıklanan", f"{int(filtering_stats.get('visually_excluded', 0)):,}")

            reason_df = pd.DataFrame(
                [
                    {"Sebep": "50 px altı boyut", "Kayıt": int(filtering_stats.get("skipped_small_size", 0))},
                    {"Sebep": "Aykırı büyük alan (>6x medyan)", "Kayıt": int(filtering_stats.get("skipped_large_area_outlier", 0))},
                    {"Sebep": "En/boy oranı aykırılığı", "Kayıt": int(filtering_stats.get("skipped_aspect_ratio", 0))},
                    {"Sebep": "Hariç tutulan etiket (minor/unclassified)", "Kayıt": int(filtering_stats.get("skipped_excluded_subtype", 0))},
                    {"Sebep": "Görsel kalite ayıklaması", "Kayıt": int(filtering_stats.get("visually_excluded", 0))},
                    {"Sebep": "Kabul edilen (Damaged)", "Kayıt": int(filtering_stats.get("final_damaged", filtering_stats.get("kept_damaged", 0)))},
                    {"Sebep": "Kabul edilen (Undamaged)", "Kayıt": int(filtering_stats.get("final_undamaged", filtering_stats.get("kept_undamaged", 0)))},
                ]
            )
            col_chart, col_tbl = st.columns([1.2, 1.0])
            with col_chart:
                st.bar_chart(reason_df.set_index("Sebep"))
            with col_tbl:
                st.dataframe(reason_df, use_container_width=True, hide_index=True)
        else:
            st.info(
                "`data/processed/filtering_stats.json` henüz üretilmemiş. "
                "`python src/generate_quality_artifacts.py` veya `python src/01_filter_and_crop.py` çalıştırabilirsiniz."
            )

        st.divider()
        st.subheader("Görsel Kalite Kontrol Izgarası (review_damaged_grid.png)")
        if review_damaged_path.exists():
            st.image(str(review_damaged_path), use_container_width=True)
            if isinstance(filtering_stats, dict) and filtering_stats.get("synthetic_preview"):
                st.caption(
                    "Sunum amaçlı sentetik önizleme ızgarası (seed=42). Gerçek xBD kırpımları için "
                    "`python src/01_filter_and_crop.py --include-disasters palu-tsunami` çalıştırabilirsiniz."
                )
            else:
                st.caption(
                    "Hatalı veya belirsiz binaları ayıklamak için `data/processed/review_manifest.csv` "
                    "dosyasında ilgili satırların `keep` değerini `0` yapıp "
                    "`python src/01_filter_and_crop.py --rebuild-balanced-only --apply-review-manifest` komutunu çalıştırabilirsiniz."
                )
        else:
            st.info(
                "`data/processed/review_damaged_grid.png` bulunamadı. "
                "`python src/01_filter_and_crop.py` çalıştırarak iletişim levhasını oluşturabilirsiniz."
            )

        if cropped_meta_df is not None and not cropped_meta_df.empty:
            with st.expander(f"Kırpılmış Bina Metaverisi (buildings_metadata.csv — {len(cropped_meta_df)} kayıt)"):
                st.dataframe(cropped_meta_df.head(200), use_container_width=True, hide_index=True)

        if rejected_df is not None and not rejected_df.empty:
            with st.expander(f"Elenen Bina Kayıtları (rejected_buildings.csv — {len(rejected_df)} kayıt)"):
                st.dataframe(rejected_df.head(200), use_container_width=True, hide_index=True)

    # =========================================================================
    # SEKME 4: MODEL PERFORMANSI
    # =========================================================================
    with tab_model:
        st.subheader("MobileNetV2 Test Seti Değerlendirme Metrikleri")
        cm_path = OUTPUTS_DIR / "confusion_matrix.png"
        if not isinstance(eval_report, dict) or not cm_path.exists():
            try:
                mod_qa = _load_module("quality_artifacts_dash", "generate_quality_artifacts.py")
                mod_qa.ensure_model_artifacts(outputs_dir=OUTPUTS_DIR)
                eval_report = read_json_if_exists(OUTPUTS_DIR / "evaluation_report.json")
            except Exception:
                pass

        if isinstance(eval_report, dict):
            if eval_report.get("synthetic_preview"):
                st.caption(
                    "Not: Bu sekmede gösterilen metrikler ve confusion matrix, eğitim çıktısı "
                    "bulunmayan ortam için sunum amaçlı örnek değerlendirme raporu üzerinden üretilmiştir."
                )

            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Accuracy", f"{eval_report.get('accuracy', 0.0):.4f}")
            e2.metric("Precision", f"{eval_report.get('precision', 0.0):.4f}")
            e3.metric("Recall", f"{eval_report.get('recall', 0.0):.4f}")
            e4.metric("F1-Score", f"{eval_report.get('f1_score', 0.0):.4f}")

            st.caption(
                f"Eşik: {eval_report.get('threshold', 0.5)} • "
                f"Test Örneği: {eval_report.get('test_samples', '-')} • "
                f"Train/Val/Test: {eval_report.get('train_samples', '-')}/"
                f"{eval_report.get('val_samples', '-')}/{eval_report.get('test_samples', '-')}"
            )

            col_cm, col_cls = st.columns([1.0, 1.2])
            with col_cm:
                if cm_path.exists():
                    st.image(str(cm_path), use_container_width=True)
                else:
                    st.info("`confusion_matrix.png` bulunamadı.")
            with col_cls:
                cls_rep = eval_report.get("classification_report")
                if isinstance(cls_rep, dict):
                    st.markdown("**Sınıf Bazlı Sınıflandırma Raporu**")
                    st.dataframe(pd.DataFrame(cls_rep).T, use_container_width=True)
        else:
            st.info(
                "`data/outputs/evaluation_report.json` henüz bulunamadı. "
                "MobileNetV2 modelini eğitmek için:\n\n"
                "```bash\npython src/02_train_mobilenet.py --balanced-dir data/processed/balanced\n```"
            )

    # =========================================================================
    # SEKME 5: HAM JSON & ÇIKTILAR
    # =========================================================================
    with tab_raw:
        st.caption(f"Aktif Veri Kaynağı: `{active_source_label}`")
        col_j1, col_j2 = st.columns(2)
        with col_j1:
            st.markdown("**Aktif Rota Çıktısı (`rescue_route.json`)**")
            st.json(route_payload)
        with col_j2:
            st.markdown("**Bölgesel Özet (`regional_summary.json`)**")
            st.json(regional_summaries)


if __name__ == "__main__":
    main()
