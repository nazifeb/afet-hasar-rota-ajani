# Görüntü Tabanlı Afet Hasar Tespiti ve Rota Planlama Ajanı

xBD (xView2) afet sonrası uydu görüntüleri ve JSON poligon etiketleri üzerinden bina bazlı yapısal hasarı tespit eden, kademeli eşik değerleriyle bölgeleri önceliklendiren ve arama-kurtarma ekipleri için iki farklı optimizasyon stratejisiyle müdahale rotası oluşturan uçtan uca **Karar Destek Ajanı** ve **Streamlit İzleme Dashboard'u**.

- **Canlı Demo:** https://afet-hasar-rota-ajani.streamlit.app/
- **Ders / Proje Kapsamı:** BİL 4112 Yapay Zeka (Prof. Dr. Sabri ERDEM) — 2022280143 Nazife Boharalı, 1026280001 Yavuz Selim Aydın, 2018280019 Artun Alp Gökdağ

---

## 1. Referans Çalışmalar ve Entegrasyon

| Referans Repo | Katkısı |
| :--- | :--- |
| [`sravyakinni/Satellite-Image-Based-Disaster-Damage-Detection-Using-Deep-Learning`](https://github.com/sravyakinni/Satellite-Image-Based-Disaster-Damage-Detection-Using-Deep-Learning) | **Katman 2 (Ana Algı Tabanı):** `224×224×3` girişli ImageNet `MobileNetV2` transfer öğrenme omurgası, veri artırma (`RandomFlip`, `RandomRotation`, `RandomZoom`) ve Sigmoid hasar olasılığı çıkarımı. |
| [`girishrajani/disaster-damage-assessment-using-satellite-imagery`](https://github.com/girishrajani/disaster-damage-assessment-using-satellite-imagery) | **Katman 3 (Eşik & Yoğunluk Referansı):** Siamese U-Net çalışmasındaki kademeli hasar oranı eşik mantığının (`<%0,5`, `%0,5–%3`, `≥%3`) bölgesel önceliklendirmeye uyarlanması. |

---

## 2. Sistem Mimarisi ve Modül Yapısı

```text
afet-hasar-rota-ajani/
├── data/
│   ├── raw/                          # Ham xBD uydu görüntüleri ve JSON etiketleri (gitignored)
│   ├── processed/
│   │   ├── cropped/                  # 50 px+ filtrelenmiş bina yamaları + buildings_metadata.csv
│   │   ├── balanced/                 # 1:1 dengelenmiş train (%70) / val (%15) / test (%15)
│   │   ├── review_damaged_grid.png   # Görsel kalite kontrol iletişim levhası
│   │   ├── review_manifest.csv       # Görsel ayıklama listesi (keep=1/0)
│   │   ├── filtering_stats.json      # Elenme sebepleri ve veri kalitesi özeti
│   │   └── rejected_buildings.csv    # Elenen 22.065 bina kaydının olay & sebep dökümü
│   └── outputs/                      # predictions.csv, risk_scores.csv, regional_summary.json,
│                                     # rescue_route.json, route_map.png, evaluation_report.json,
│                                     # confusion_matrix.png
├── src/
│   ├── 01_filter_and_crop.py         # Katman 1: Deprem/Palu filtresi, WKT kırpma, kalite eleme, dengeleme
│   ├── 02_train_mobilenet.py         # Katman 2: MobileNetV2 2 aşamalı eğitim, metrikler, model kaydı
│   ├── 03_prioritize.py              # Katman 3: Bina risk skoru (R_i) ve bölgesel yoğunluk (ρ)
│   ├── 04_route_planner.py           # Katman 4: Katmanlı (K1→K2→K3) ve Global (2-opt/Or-opt) rota
│   ├── app_pipeline.py               # Uçtan uca çıkarım ve --demo orkestrasyonu
│   ├── live_inference.py             # Canlı veri yükleme (xBD / tek görsel / ZIP) & hibrit algı motoru
│   └── dashboard.py                  # 3 haritalı, emojisiz kurumsal Streamlit Karar Destek Dashboard'u
├── models/                           # mobilenetv2_damage_classifier.keras (21.8 MB)
├── requirements.txt                  # Hafif bulut/dashboard bağımlılıkları
└── README.md
```

---

## 3. Deneysel Sonuçlar, Metrikler ve Veri Kalitesi Kanıtları

### 3.1 Veri Temizleme ve Eleme İstatistikleri (`filtering_stats.json` & `rejected_buildings.csv`)
xBD test arşivindeki `1.866` JSON dosyası taranmış, `mexico-earthquake` (`38`) ve `palu-tsunami` (`42`) olmak üzere **`80` afet sonrası sahne** eşleştirilmiştir:

| Aşama / Eleme Sebebi | Kayıt Sayısı | Toplam Poligona Oranı | Olay Bazlı Dağılım (`rejected_buildings.csv`) |
| :--- | ---: | ---: | :--- |
| İncelenen Toplam WKT Poligonu | `23.971` | `%100,00` | Meksika + Palu afet sonrası sahneleri |
| `< 50 px` Boyut Filtresi (`small_size_lt_50px`) | `22.035` | `%91,92` | Meksika: `9.995` · Palu: `12.040` |
| Hariç Tutulan Etiket (`minor-damage`, `un-classified`) | `241` | `%1,01` | Belirsiz/ara hasar sınıfları |
| Aykırı Büyük Alan (`> 6 × medyan = 15.031,44 px²`) | `28` | `%0,12` | Meksika: `27` · Palu: `1` |
| En/Boy Oranı Aykırılığı (`aspect_ratio > 4.0`) | `2` | `%0,01` | Palu: `2` |
| **Kabul Edilen / Kırpılan Temiz Bina** | **`1.655`** | **`%6,90`** | **`37` Hasarlı (`damaged`) + `1.618` Hasarsız (`undamaged`)** |

- **Medyan Bina Alanı:** `2.505,24 px²` | **Etkili Üst Alan Sınırı:** `15.031,44 px²` (`min(6 × medyan, 150.000 px²)`)
- **Dengelenmiş Bölme (1:1 alt-örnekleme, %70/%15/%15):** `train = 51`, `val = 11`, `test = 12` (`6` damaged + `6` undamaged).

### 3.2 MobileNetV2 Test Seti Performansı (`data/outputs/evaluation_report.json`)

| Metrik | Test Sonucu | Detay |
| :--- | :---: | :--- |
| **Accuracy** | **%66,67** (`0.6667`) | 12 test örneğinden 8 doğru tahmin |
| **Precision (Hasarlı)** | **%75,00** (`0.7500`) | Hasarlı tahminlerin 3/4'ü doğru |
| **Recall (Hasarlı)** | **%50,00** (`0.5000`) | 6 hasarlı binanın 3'ü yakalandı |
| **F1-Score (Hasarlı)** | **%60,00** (`0.6000`) | Macro Avg F1: `%65,71` |
| **Confusion Matrix** (`[0, 1]`) | `[[5, 1], [3, 3]]` | `TN=5, FP=1, FN=3, TP=3` (`threshold=0.50`) |
| **Sınıf Ağırlıkları (`class_weight`)** | `{0: 1.02, 1: 0.9808}` | `models/mobilenetv2_damage_classifier.keras` (`21,8 MB`) |

> **Eğitim Süresi ve Örneklem Notu:** Eğitim yerel Apple Silicon CPU/Metal ortamında 2 aşamalı (`25` + `10` epoch, `EarlyStopping patience=5`) olarak gerçekleştirilmiştir; mevcut `evaluation_report.json` şemasında duvar saati eğitim süresi kaydedilmemektedir. `Recall = %50` değerinin temel kısıtı mimari değil, `50 px+` filtresini geçen hasarlı örnek sayısının `37` ile sınırlı kalmasıdır.

---

## 4. Rota Optimizasyonu: İki Strateji, Amaç Fonksiyonu ve Kısıtlar

### 4.1 İki Stratejinin Karşılaştırması (`src/04_route_planner.py`)

| Strateji | Fonksiyon / Harita | Çalışma Mantığı | Palu Testi (42 Durak, 3 Katman) |
| :--- | :--- | :--- | :---: |
| **Katmanlı Ardışık Öncelik Rotası** | `plan_rescue_route()`<br>*(Harita 2)* | Önce **Katman 1 (`P_i ≥ 0.70`, Acil)** tamamen bitirilir; ardından son duraktan **Katman 2 (`0.45 ≤ P_i < 0.70`, Orta)** ve **Katman 3 (`P_i < 0.45`, Düşük)** gezilir. 2-opt yalnızca katman içi çalışır. | `7.987,6 br` |
| **Global Ağırlık + Mesafe En Kısa Rota** | `plan_global_optimized_route()`<br>*(Harita 3)* | Tüm aktif duraklar tek havuzda Global Risk-NN ile sıralanır; ardından Global **2-opt + Or-opt** (`n ≤ 85`) ile çapraz geçişler temizlenerek toplam mesafe minimize edilir. | **`4.464,5 br`**<br>*(**%44,1 daha kısa**)* |

### 4.2 Amaç Fonksiyonu Uyumu ve Saha Kısıtları Analizi
- **Amaç Fonksiyonu Farklılığı:** Başlangıç turunu kuran `risk_weighted_nearest_neighbor()` fonksiyonu $C(i, j) = \frac{d_{ij}}{R_j + \varepsilon}$ (risk-ağırlıklı maliyet) minimize ederken, yerel arama adımları (`two_opt_improve` ve `or_opt_improve`) **saf toplam mesafeyi** ($\sum d_{k, k+1}$) minimize eder. Bu bilinçli bir mühendislik ödünleşimidir (trade-off):
  - **Katmanlı Stratejide** 2-opt yalnızca katman sınırları içinde çalıştığı için hiçbir düşük riskli bina acil müdahale hedefinin önüne geçemez.
  - **Global Stratejide** 2-opt/Or-opt toplam mesafeyi `%44,1`'e kadar kısaltır, ancak yüksek riskli bazı düğümleri coğrafi yakınlık nedeniyle turun ortasına kaydırabilir. Karar vericinin saha önceliğine göre seçim yapabilmesi için iki harita paralel sunulur.
- **Yol Ağı ve Darboğaz Kısıtları:** Mesafe matrisi simetrik ($d_{ij} = d_{ji}$) Öklid veya Haversine (kuş uçuşu) mesafeye dayanır. Tek yönlü sokaklar, enkaz nedeniyle kapanmış yollar ve trafik darboğazları mevcut sürümde modellenmemiştir (gelecek çalışmada OSRM / OpenStreetMap yönlü karayolu grafı entegre edilecektir).

---

## 5. Veri Kalitesi ve Saha Kısıtlarının Teknik Değerlendirmesi

1. **`minor-damage` ve `un-classified` Hariç Tutulması:** İkili sınıflandırmada etiket gürültüsünü azaltmak için `241` kayıt eğitimden çıkarılmıştır. Bu tercih, sahada orta düzey yapısal hasar almış (`minor-damage`) binaların modelde belirsiz ara olasılıklara (`0.45–0.69`) düşme riskini doğurur; sistem bunu **Katman 2 (Orta Riskli / İkincil Kontrol)** ve ayarlanabilir $P_i$ eşiğiyle kısmen telafi eder.
2. **`palu-tsunami` Kaynaklı Domain-Shift:** Meksika depremi (yoğun betonarme kentsel doku) ile Palu (deprem + tsunami + sıvılaşma, kıyı/çamur dokusu) arasında görsel dağılım farkı (domain-shift) vardır. Küçük veri setinde zorunlu olan bu birleşim, tam xBD deprem arşiviyle genişletildiğinde dengelenmelidir.
3. **`50 px` Alt Sınırının Yoğun Yerleşimlere Etkisi:** `rejected_buildings.csv` verisi, `50 px` alt sınırının tüm poligonların **`%91,92`'sini (`22.035 / 23.971`)** elediğini göstermektedir. Bitişik nizam / küçük parselli yoğun mahallelerde bu eşik model keskinliğini korurken kapsama oranını (coverage) ciddi ölçüde düşürür; sahada daha yüksek uzamsal çözünürlüklü (cm/px) İHA veya yeni nesil uydu görüntüsü gerektirir.

---

## 6. Canlı Veri Yükleme ve Şema Kontratı (`src/live_inference.py`)

| Yükleme Modu | Kabul Edilen Format | Konum Kaynağı | Koruma / Limitler |
| :--- | :--- | :--- | :--- |
| **xBD Sahnesi** | `.png`/`.jpg` + `.json` (veya `.zip`) | JSON `features.xy` WKT poligon merkezi | Maks. 6 sahne/ZIP, `min_size` (varsayılan `35 px`) |
| **Tek Ham Uydu / İHA** | Tek `.png`/`.jpg` (JSON yok) | Otomatik `NxN` ızgara (`3×3`–`10×10`) | Boş/siyah kenar hücreleri (`std < 4.0`) atlanır |
| **Çoklu Bina / Kaggle ZIP** | Çoklu görsel veya büyük `.zip` | Organik çakışmasız kentsel dağılım (simüle) | Alt klasör dengeli örnekleme (`max_samples: 12–120`), `256×256` thumbnail, `session_state` önbelleği |

**Bilinen Şema Kontratı Boşlukları (Gaps):**
- GeoJSON ve CRS (`EPSG:4326` / UTM) projeksiyon doğrulaması yoktur; xBD'deki `features.lng_lat` doğrudan değil piksel projeksiyonuyla haritaya eşlenir.
- Düz `.png`/`.jpg` görsellerde GPS/EXIF verisi bulunmadığında konum temsili olarak seçili şehir merkezine (veya Nominatim ile aranan konuma) dağıtılır ve arayüzde **`Konum Kaynağı`** satırıyla şeffaf biçimde belirtilir.

---

## 7. Bulut, Operasyon, Güvenlik ve Çevrimdışı Çalışma Mimarisi

- **Canlı Dağıtım (Streamlit Community Cloud):** Kök `requirements.txt` yalnızca 6 hafif paket (`streamlit`, `pandas`, `numpy`, `matplotlib`, `networkx`, `pillow`) içerir; `tensorflow` ve `opencv-python` ücretsiz ~1 GB RAM / CPU-only bulut konteynerinde bellek taşmasını önlemek için çıkarılmıştır.
- **Hibrit Algı İzolasyonu:** Yerel ortamda `models/mobilenetv2_damage_classifier.keras` seçildiğinde, macOS Python 3.13 + Streamlit iş parçacığındaki TensorFlow `SIGABRT` çökmesini önlemek için çıkarım izole bir `subprocess` (`timeout=90s`) içinde yürütülür; bulutta sıfır ağır bağımlılıkla çalışan **Kalibre Görsel Doku/Enkaz Analizörü** kullanılır.
- **Üretim Ortamı Eksikleri (Yol Haritası):**
  - Asenkron iş kuyruğu (Celery/Redis), GPU çıkarım mikroservisi, model versiyonlama (MLflow/DVC) ve rol tabanlı erişim kontrolü (RBAC / SSO) henüz eklenmemiştir.
  - **Çevrimdışı Afet Modu:** Leaflet uydu/sokak karoları ve Nominatim konum araması internet gerektirir. İnternet kesintisinde yerel `streamlit run src/dashboard.py` + manuel enlem/boylam + statik `route_map.png` ile kısmi çevrimdışı çalışma mümkündür; tam çevrimdışı harita için yerel MBTiles/PMTiles sunucusu planlanmaktadır.

---

## 8. Kod Seviyesinde Doğrulanmış Parametre ve Eşik Tablosu

| Modül | Fonksiyon / Sabit | Kodda Doğrulanmış Varsayılan Değer |
| :--- | :--- | :--- |
| `src/01_filter_and_crop.py` | `min_size`, `max_area_multiplier`, `max_aspect_ratio`, `max_area_px` | `50 px`, `6.0`, `4.0`, `150000.0 px²` |
| `src/01_filter_and_crop.py` | `SUBTYPE_TO_LABEL` | `destroyed`/`major-damage` → `1`, `no-damage` → `0` |
| `src/02_train_mobilenet.py` | `IMG_SIZE`, `dropout_rate`, `epochs`, `fine_tune_epochs`, `lr`, `fine_tune_lr` | `(224, 224)`, `0.3`, `25`, `10`, `1e-3`, `1e-5` |
| `src/03_prioritize.py` | `WEIGHT_PROB`, `WEIGHT_AREA`, `DEFAULT_PROB_THRESHOLD` | `0.75`, `0.25`, `0.70` |
| `src/03_prioritize.py` | `DENSITY_LOW_THRESHOLD`, `DENSITY_CRITICAL_THRESHOLD` | `0.005` (`%0,5`), `0.03` (`%3,0`) |
| `src/04_route_planner.py` | `EPSILON`, `intervention_threshold`, `medium_threshold`, Or-opt sınırı | `1e-6`, `0.70`, `0.45`, `len(route) <= 85` |
| `src/live_inference.py` | `max_samples`, `min_size`, `grid_dim`, `_make_safe_thumb`, Keras timeout | `60`, `35 px`, `6×6`, `256 px`, `90 s` |
| `src/dashboard.py` | `prob_threshold`, `low_density_pct`, `critical_density_pct`, `start_x/y` | `0.70` (`0.10–0.95`), `%0.5`, `%3.0`, `(100.0, 100.0)` |

---

## 9. Kurulum ve Çalıştırma Komutları

### Dashboard (Hafif Kurulum)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/dashboard.py
```

### Tam Eğitim ve Pipeline (Yerel ML Ortamı)
```bash
pip install tensorflow opencv-python scikit-learn scipy

# 1. Veri kırpma + 50 px/alan filtreleme + görsel denetim ızgarası (Palu dahil)
python src/01_filter_and_crop.py --include-disasters palu-tsunami --min-size 50 --max-area-multiplier 6.0

# 2. MobileNetV2 eğitimi ve evaluation_report.json + confusion_matrix.png üretimi
python src/02_train_mobilenet.py --balanced-dir data/processed/balanced --epochs 25 --fine-tune-epochs 10 --use-class-weights

# 3. Uçtan uca demo veya gerçek model çıkarımı
python src/app_pipeline.py --demo --start-x 100 --start-y 100
python src/app_pipeline.py --skip-crop --model-path models/mobilenetv2_damage_classifier.keras
```
