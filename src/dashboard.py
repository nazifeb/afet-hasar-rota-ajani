"""Görüntü Tabanlı Afet Hasar Tespiti ve Rota Planlama Ajanı — İzleme ve Karar Destek Dashboard'u.

Başlatma komutu:
    streamlit run src/dashboard.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
CROPPED_DIR = PROCESSED_DIR / "cropped"
OUTPUTS_DIR = DATA_DIR / "outputs"


def _load_module(module_name: str, file_name: str) -> ModuleType:
    module_path = SRC_DIR / file_name
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Modül yüklenemedi: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_resource
def load_pipeline_modules() -> Tuple[ModuleType, ModuleType, ModuleType]:
    mod_prioritize = _load_module("prioritize_dash", "03_prioritize.py")
    mod_route = _load_module("route_dash", "04_route_planner.py")
    mod_app = _load_module("app_dash", "app_pipeline.py")
    return mod_prioritize, mod_route, mod_app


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
    if source_mode == "Demo Verisi (Sentetik Deprem Sahnesi)":
        return mod_app.create_demo_buildings_df(seed=demo_seed), "Sentetik Demo Verisi"

    if source_mode == "Mevcut Çıktılar (data/outputs/predictions.csv)":
        pred_df = read_csv_if_exists(OUTPUTS_DIR / "predictions.csv")
        if pred_df is not None and not pred_df.empty:
            return pred_df, "data/outputs/predictions.csv"
        risk_df = read_csv_if_exists(OUTPUTS_DIR / "risk_scores.csv")
        if risk_df is not None and not risk_df.empty:
            return risk_df, "data/outputs/risk_scores.csv"

    if source_mode == "Kırpılmış Metaveri (buildings_metadata.csv)":
        reviewed = CROPPED_DIR / "buildings_metadata_reviewed.csv"
        meta_path = reviewed if reviewed.exists() else (CROPPED_DIR / "buildings_metadata.csv")
        meta_df = read_csv_if_exists(meta_path)
        if meta_df is not None and not meta_df.empty:
            df = meta_df.copy()
            if "damage_prob" not in df.columns and "label" in df.columns:
                df["damage_prob"] = df["label"].astype(float)
            return df, str(meta_path.relative_to(PROJECT_ROOT))

    # Fallback: Demo verisi
    return mod_app.create_demo_buildings_df(seed=demo_seed), "Sentetik Demo Verisi (Fallback)"


def priority_badge_html(priority_code: str) -> str:
    colors = {
        "CRITICAL": ("#b71c1c", "#ffebee"),
        "MEDIUM": ("#e65100", "#fff3e0"),
        "LOW": ("#1b5e20", "#e8f5e9"),
    }
    fg, bg = colors.get(priority_code, ("#37474f", "#eceff1"))
    return (
        f"<span style='background:{bg};color:{fg};padding:4px 10px;"
        f"border-radius:12px;font-weight:700;font-size:0.85rem;'>{priority_code}</span>"
    )


def main() -> None:
    st.set_page_config(
        page_title="Afet Hasar Tespiti & Rota Planlama Ajanı",
        page_icon="🛰️",
        layout="wide",
    )

    mod_prioritize, mod_route, mod_app = load_pipeline_modules()

    st.title("🛰️ Görüntü Tabanlı Afet Hasar Tespiti ve Rota Planlama Ajanı")
    st.caption(
        "xBD (xView2) Uydu Görüntüleri • MobileNetV2 Hasar Algı Modeli • "
        "Siamese U-Net Kademeli Eşik Önceliklendirme • Risk-Ağırlıklı En Yakın Komşu + 2-opt Rota"
    )

    # -------------------------------------------------------------------------
    # SIDEBAR — Canlı Parametre / Senaryo Kontrolü
    # -------------------------------------------------------------------------
    st.sidebar.header("🎛️ Canlı Senaryo & Parametreler")

    source_options = [
        "Mevcut Çıktılar (data/outputs/predictions.csv)",
        "Demo Verisi (Sentetik Deprem Sahnesi)",
        "Kırpılmış Metaveri (buildings_metadata.csv)",
    ]
    default_source_idx = 0 if (OUTPUTS_DIR / "predictions.csv").exists() else 1
    source_mode = st.sidebar.selectbox("Veri Kaynağı", source_options, index=default_source_idx)

    demo_seed = 42
    if source_mode == "Demo Verisi (Sentetik Deprem Sahnesi)":
        demo_seed = int(st.sidebar.number_input("Demo Rastgelelik Tohumu (Seed)", min_value=1, max_value=9999, value=42))

    st.sidebar.subheader("📍 Kurtarma Ekibi Başlangıç (Depot)")
    col_sx, col_sy = st.sidebar.columns(2)
    start_x = col_sx.number_input("start_x", value=100.0, step=25.0)
    start_y = col_sy.number_input("start_y", value=100.0, step=25.0)

    st.sidebar.subheader("⚖️ Eşik Değerleri")
    prob_threshold = st.sidebar.slider(
        "Müdahale Adayı Eşiği (P_i ≥)",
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

    st.sidebar.subheader("🧭 Rota Seçenekleri")
    critical_only = st.sidebar.checkbox("Yalnızca CRITICAL bölgeleri rotaya al", value=True)
    return_to_depot = st.sidebar.checkbox("Başlangıç noktasına geri dön", value=False)
    max_stops_val = int(st.sidebar.number_input("Maksimum durak (0 = sınırsız)", min_value=0, max_value=500, value=0))
    max_stops = max_stops_val if max_stops_val > 0 else None

    save_live_outputs = st.sidebar.button("💾 Güncel Senaryoyu data/outputs/ Altına Kaydet", use_container_width=True)

    # -------------------------------------------------------------------------
    # CANLI HESAPLAMA (Katman 3 + Katman 4)
    # -------------------------------------------------------------------------
    base_df, active_source_label = load_source_dataframe(source_mode, mod_app, demo_seed)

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
    )

    if save_live_outputs:
        scored_df.to_csv(OUTPUTS_DIR / "risk_scores.csv", index=False)
        (OUTPUTS_DIR / "regional_summary.json").write_text(
            json.dumps(regional_summaries, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        st.sidebar.success("Senaryo çıktıları `data/outputs/` altına kaydedildi!")

    # Veri kalitesi ve model dosyalarını oku
    filtering_stats = read_json_if_exists(PROCESSED_DIR / "filtering_stats.json")
    eval_report = read_json_if_exists(OUTPUTS_DIR / "evaluation_report.json")
    cropped_meta_df = read_csv_if_exists(CROPPED_DIR / "buildings_metadata.csv")
    rejected_df = read_csv_if_exists(PROCESSED_DIR / "rejected_buildings.csv")

    # -------------------------------------------------------------------------
    # ÖZET KPI KARTLARI
    # -------------------------------------------------------------------------
    total_active_buildings = len(scored_df)
    n_candidates = int(scored_df["is_intervention_candidate"].sum()) if not scored_df.empty else 0

    if isinstance(filtering_stats, dict):
        total_rejected = (
            int(filtering_stats.get("skipped_small_size", 0))
            + int(filtering_stats.get("skipped_aspect_ratio", 0))
            + int(filtering_stats.get("skipped_large_area_outlier", 0))
            + int(filtering_stats.get("visually_excluded", 0))
        )
        n_damaged_meta = int(filtering_stats.get("final_damaged", filtering_stats.get("kept_damaged", 0)))
        n_undamaged_meta = int(filtering_stats.get("final_undamaged", filtering_stats.get("kept_undamaged", 0)))
    elif cropped_meta_df is not None and "label" in cropped_meta_df.columns:
        total_rejected = len(rejected_df) if rejected_df is not None else 0
        n_damaged_meta = int((cropped_meta_df["label"] == 1).sum())
        n_undamaged_meta = int((cropped_meta_df["label"] == 0).sum())
    else:
        total_rejected = 0
        n_damaged_meta = int((scored_df["label"] == 1).sum()) if "label" in scored_df.columns else n_candidates
        n_undamaged_meta = total_active_buildings - n_damaged_meta

    top_region = regional_summaries[0] if regional_summaries else None
    top_rho_pct = top_region["damage_density_pct"] if top_region else 0.0
    top_priority = top_region["priority_code"] if top_region else "LOW"

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric("İşlenen Bina (Aktif)", f"{total_active_buildings:,}")
    kpi2.metric("Elenen / Ayıklanan", f"{total_rejected:,}")
    kpi3.metric("Damaged / Undamaged", f"{n_damaged_meta} / {n_undamaged_meta}")
    kpi4.metric(f"Müdahale Adayı (P≥{prob_threshold:.2f})", f"{n_candidates:,}")
    kpi5.metric("Maks. Hasar Yoğunluğu (ρ)", f"%{top_rho_pct:.2f}", delta=top_priority)

    st.markdown(
        f"**Aktif Veri Kaynağı:** `{active_source_label}` &nbsp;|&nbsp; "
        f"**En Kritik Bölge Seviyesi:** {priority_badge_html(top_priority)}",
        unsafe_allow_html=True,
    )

    # -------------------------------------------------------------------------
    # SEKMELER
    # -------------------------------------------------------------------------
    tab_route, tab_quality, tab_model, tab_raw = st.tabs(
        [
            "🗺️ Önceliklendirme & Rota Planlama",
            "🔍 Veri Kalitesi & Görsel Ayıklama",
            "🧠 Model Performansı (MobileNetV2)",
            "📄 Ham JSON & Çıktılar",
        ]
    )

    # --- SEKME 1: ÖNCELİKLENDİRME VE ROTA PLANLAMA ---
    with tab_route:
        st.subheader("Bölgesel Hasar Yoğunluğu Özeti (Siamese U-Net Eşik Uyarlaması)")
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
        else:
            st.info("Bölgesel özet hesaplanacak bina kaydı bulunamadı.")

        st.divider()
        col_map, col_stops = st.columns([1.25, 1.0])

        with col_map:
            st.subheader("Arama-Kurtarma Rota Haritası (Risk-NN + 2-opt)")
            map_path = live_outputs_dir / "route_map.png"
            if map_path.exists():
                st.image(str(map_path), use_container_width=True)
            else:
                st.warning("Rota haritası oluşturulamadı.")

            m1, m2, m3 = st.columns(3)
            m1.metric("Toplam Durak", route_payload.get("total_stops", 0))
            m2.metric(
                "2-opt Toplam Mesafe",
                f"{route_payload.get('optimized_distance', 0):.1f} {route_payload.get('distance_unit', 'px')}",
            )
            m3.metric(
                "2-opt Mesafe Kazanımı",
                f"%{route_payload.get('distance_saved_pct', 0):.1f}",
            )

        with col_stops:
            st.subheader("Ziyaret Edilen Düğüm Sırası")
            depot = route_payload.get("depot", {"x": start_x, "y": start_y})
            st.caption(
                f"Başlangıç (Depot): ({depot['x']}, {depot['y']}) • "
                f"Kapsam: `{route_payload.get('selection_scope', '-')}`"
            )
            stops = route_payload.get("stops", [])
            if stops:
                stops_df = pd.DataFrame(stops)[
                    [
                        "order",
                        "building_id",
                        "center_x",
                        "center_y",
                        "damage_prob",
                        "risk_score",
                        "step_distance",
                        "cumulative_distance",
                    ]
                ].rename(
                    columns={
                        "order": "Sıra",
                        "building_id": "Bina ID",
                        "center_x": "X",
                        "center_y": "Y",
                        "damage_prob": "P_i",
                        "risk_score": "R_i",
                        "step_distance": "Adım Mesafesi",
                        "cumulative_distance": "Toplam Mesafe",
                    }
                )
                st.dataframe(stops_df, use_container_width=True, hide_index=True, height=430)
            else:
                st.warning("Mevcut eşik değerleriyle rotaya girecek aktif müdahale adayı bulunamadı.")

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

    # --- SEKME 2: VERİ KALİTESİ VE GÖRSEL AYIKLAMA ---
    with tab_quality:
        st.subheader("Veri Kalitesi Filtreleme Özeti (50 px+ & Alan/En-Boy Filtreleri)")

        if isinstance(filtering_stats, dict):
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
                "`python src/01_filter_and_crop.py` çalıştırıldığında filtreleme raporu burada görünecektir."
            )

        st.divider()
        st.subheader("Görsel Kalite Kontrol Izgarası (review_damaged_grid.png)")
        review_damaged_path = PROCESSED_DIR / "review_damaged_grid.png"
        if review_damaged_path.exists():
            st.image(str(review_damaged_path), use_container_width=True)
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

    # --- SEKME 3: MODEL PERFORMANSI ---
    with tab_model:
        st.subheader("MobileNetV2 Test Seti Değerlendirme Metrikleri")
        if isinstance(eval_report, dict):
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
                cm_path = OUTPUTS_DIR / "confusion_matrix.png"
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

    # --- SEKME 4: HAM JSON & ÇIKTILAR ---
    with tab_raw:
        col_j1, col_j2 = st.columns(2)
        with col_j1:
            st.markdown("**Aktif Rota Çıktısı (`rescue_route.json`)**")
            st.json(route_payload)
        with col_j2:
            st.markdown("**Bölgesel Özet (`regional_summary.json`)**")
            st.json(regional_summaries)


if __name__ == "__main__":
    main()
