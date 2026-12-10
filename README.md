# Görüntü Tabanlı Afet Hasar Tespiti ve Rota Planlama Ajanı

xBD (xView2) afet sonrası uydu görüntüleri ve JSON poligon etiketleri üzerinden bina bazlı yapısal hasarı tespit eden, kademeli eşik değerleriyle bölgeleri önceliklendiren ve arama-kurtarma ekipleri için risk-ağırlıklı en kısa müdahale rotasını oluşturan uçtan uca **Karar Destek Ajanı** ve **Streamlit İzleme Dashboard'u**.

---

## Referans Çalışmalar ve Entegrasyon

| Referans Repo | Katkısı |
| :--- | :--- |
| [`sravyakinni/Satellite-Image-Based-Disaster-Damage-Detection-Using-Deep-Learning`](https://github.com/sravyakinni/Satellite-Image-Based-Disaster-Damage-Detection-Using-Deep-Learning) | **Katman 2 (Ana Algı Tabanı):** MobileNetV2 transfer öğrenme omurgası (`224×224×3`), veri artırma (yatay/dikey çevirme, rastgele döndürme, zoom) ve ikili hasar olasılığı çıkarımı. |
| [`girishrajani/disaster-damage-assessment-using-satellite-imagery`](https://github.com/girishrajani/disaster-damage-assessment-using-satellite-imagery) | **Katman 3 (Eşik & Yoğunluk Referansı):** Siamese U-Net çalışmasındaki kademeli hasar oranı eşik mantığının (`<%0.5`, `%0.5–%3`, `≥%3`) bölgesel önceliklendirmeye uyarlanması. |

---

## Sistem Mimarisi (4 Katmanlı Modüler Pipeline + Dashboard)

```text
afet-hasar-rota-ajani/
├── data/
│   ├── raw/                     # Ham xBD uydu görüntüleri ve JSON etiketleri
│   ├── processed/
│   │   ├── cropped/             # 50 px+ filtrelenmiş bina yamaları + buildings_metadata.csv
│   │   ├── balanced/            # Dengelenmiş train (%70) / val (%15) / test (%15) seti
│   │   ├── review_damaged_grid.png   # Görsel kalite kontrol iletişim levhası
│   │   ├── review_manifest.csv       # Görsel ayıklama listesi (keep=1/0)
│   │   ├── filtering_stats.json      # Elenme sebepleri ve veri kalitesi istatistikleri
│   │   └── rejected_buildings.csv    # Elenen bina kayıtları ve sebepleri
│   └── outputs/                 # risk_scores.csv, regional_summary.json, rescue_route.json, route_map.png
├── src/
│   ├── 01_filter_and_crop.py    # Katman 1: Deprem filtreleme, WKT kırpma, kalite eleme, görsel inceleme & dengeleme
│   ├── 02_train_mobilenet.py    # Katman 2: MobileNetV2 eğitimi, sınıf ağırlığı, test metrikleri ve model kaydı
│   ├── 03_prioritize.py         # Katman 3: Bina risk skoru (R_i) ve bölgesel hasar yoğunluğu (ρ)
│   ├── 04_route_planner.py      # Katman 4: Risk-ağırlıklı En Yakın Komşu + 2-opt rota ve harita
│   ├── app_pipeline.py          # Uçtan uca çıkarım ve ajan karar akışı
│   └── dashboard.py             # Streamlit canlı izleme ve karar destek dashboard'u
├── models/                      # mobilenetv2_damage_classifier.keras
├── notebooks/
│   └── kesif_ve_temizlik.ipynb  # Veri keşif ve görsel kalite denetimi not defteri
├── requirements.txt
└── README.md
```

---

## Karar Destek ve Rota Algoritmaları

1. **Veri Kalitesi Filtresi (`01_filter_and_crop.py`):**
   - `metadata.disaster_type == "earthquake"` sahneleri seçilir (istenirse `--include-disasters palu-tsunami` gibi ek deprem olayları dahil edilebilir).
   - `width_px < 50` veya `height_px < 50` olan binalar elenir.
   - En/boy oranı `> 4.0` olan veya alanı `min(medyan_alan × 6, 150000 px²)` sınırını aşan aykırı poligonlar elenir; tüm elenme sebepleri `filtering_stats.json` ve `rejected_buildings.csv` dosyalarına kaydedilir.
   - `destroyed` / `major-damage` → `damaged (1)`, `no-damage` → `undamaged (0)` olarak eşlenir (`minor-damage` ve `un-classified` hariç tutulur).

2. **Bina Bazlı Risk Skoru (`03_prioritize.py`):**
   $$R_i = 0.75 \times P_i + 0.25 \times A_i$$
   - $P_i \in [0, 1]$: MobileNetV2 hasar olasılığı
   - $A_i \in [0, 1]$: Normalize edilmiş bina taban alanı
   - Yalnızca $P_i \ge 0.70$ koşulunu sağlayan binalar aktif müdahale adayı olarak işaretlenir.

3. **Bölgesel Hasar Yoğunluğu Eşiği (`03_prioritize.py`):**
   $$\rho = \frac{\sum \text{Hasarlı Bina Piksel Alanı}}{\sum \text{Toplam Bina Piksel Alanı}}$$
   - $\rho < 0.005$ (`<%0.5`) → **LOW** (Düşük Öncelik / Önemsiz)
   - $0.005 \le \rho < 0.03$ (`%0.5–%3`) → **MEDIUM** (Orta Öncelik / Az Hasarlı)
   - $\rho \ge 0.03$ (`≥%3`) → **CRITICAL** (Kritik / Acil Müdahale Bölgesi / Ağır Hasarlı)

4. **Rota Optimizasyonu (`04_route_planner.py`):**
   - Başlangıç düğümünden itibaren her adımda $C(i, j) = \frac{d_{ij}}{R_j + \varepsilon}$ maliyet fonksiyonunu minimize eden **Risk-Ağırlıklı En Yakın Komşu** turu oluşturulur.
   - Ardından toplam mesafe **2-opt** yerel arama adımıyla kısaltılır.

---

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Dashboard Altyapısı:** İzleme ve karar destek arayüzü **Streamlit** (`streamlit>=1.32.0`) ile hazırlanmıştır ve `requirements.txt` içerisine dahildir.

---

## Kullanım Komutları

### 1. Katman 1 — xBD Veri Ayrıştırma, 50 px+ Filtreleme ve Görsel İnceleme Izgarası
Yalnızca `earthquake` etiketli sahneler için:
```bash
python src/01_filter_and_crop.py --min-size 50 --max-area-multiplier 6.0
```

Palu depremi/tsunamisi gibi ek olayları da ekleyerek `damaged` örnek sayısını artırmak için:
```bash
python src/01_filter_and_crop.py \
  --include-disasters palu-tsunami \
  --min-size 50 \
  --max-area-multiplier 6.0 \
  --max-aspect-ratio 4.0
```

**Görsel Kalite Kontrolü ve Ayıklama:**
1. Üretilen `data/processed/review_damaged_grid.png` iletişim levhasını inceleyin.
2. Hatalı veya belirsiz kayıtlar için `data/processed/review_manifest.csv` dosyasında ilgili satırların `keep` kolonunu `0` yapın (veya ID'leri bir `.txt` dosyasına satır satır yazın).
3. Yeniden kırpma yapmadan dengeli `train/val/test` setini güncelleyin:
```bash
python src/01_filter_and_crop.py --rebuild-balanced-only --apply-review-manifest
```
*(Alternatif olarak `--exclude-ids-file ayiklanan_idler.txt` kullanılabilir.)*

### 2. Katman 2 — MobileNetV2 Model Eğitimi ve Test Değerlendirmesi
```bash
python src/02_train_mobilenet.py \
  --balanced-dir data/processed/balanced \
  --model-path models/mobilenetv2_damage_classifier.keras \
  --epochs 25 \
  --fine-tune-epochs 10 \
  --use-class-weights
```

### 3. Uçtan Uca Çıkarım ve Rota Planlama Ajanı
**Hızlı Demo Testi (sentetik deprem sahnesiyle):**
```bash
python src/app_pipeline.py --demo --start-x 100 --start-y 100
```

**Eğitilmiş Model ve Gerçek Kırpılmış Binalar Üzerinden Tam Akış:**
```bash
python src/app_pipeline.py \
  --skip-crop \
  --model-path models/mobilenetv2_damage_classifier.keras \
  --outputs-dir data/outputs \
  --start-x 0 --start-y 0
```

### 4. İzleme ve Karar Destek Dashboard'unu Başlatma (Tek Komut)
```bash
streamlit run src/dashboard.py
```

Dashboard üzerinden KPI kartlarını, veri kalitesi filtreleme raporunu, `review_damaged_grid.png` iletişim levhasını, MobileNetV2 performans metriklerini, `risk_scores.csv` tablosunu ve `route_map.png` / `rescue_route.json` rota sırasını tek ekranda inceleyebilir; sol menüden `start_x`, `start_y`, $P_i$ ve $\rho$ eşiklerini değiştirerek rotayı canlı olarak yeniden hesaplayabilirsiniz.
