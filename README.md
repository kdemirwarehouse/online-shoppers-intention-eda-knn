# Online Shoppers Satın Alma Niyeti: KNN, Lojistik Regresyon ve CatBoost Karşılaştırması

[![CI](https://github.com/kdemirwarehouse/online-shoppers-intention-eda-knn/actions/workflows/ci.yml/badge.svg)](https://github.com/kdemirwarehouse/online-shoppers-intention-eda-knn/actions/workflows/ci.yml)
[![Sürüm](https://img.shields.io/github/v/release/kdemirwarehouse/online-shoppers-intention-eda-knn)](https://github.com/kdemirwarehouse/online-shoppers-intention-eda-knn/releases)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Lisans](https://img.shields.io/badge/lisans-MIT-green)

Bir e-ticaret oturumunun satın almayla bitip bitmeyeceğini, [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
veri seti (12.330 oturum) üzerinde tahmin eder. Proje **KNN**, **Lojistik Regresyon** ve **CatBoost** modellerini
birebir aynı veri bölmelerinde karşılaştırır. Ön işleme scikit-learn `Pipeline` içindedir, dengesiz veriye uygun
metrikler raporlanır ve hangi özelliklerin oturum *bitmeden* gerçekten kullanılabildiği ayrıca denetlenir.

## Öne çıkan bulgular

1. **Oturumların yalnızca yaklaşık %15,5'i satın almayla bitiyor** (ham veride %15,47, 125 tekrar eden satır atıldıktan sonra %15,63).
   Her oturuma "satın almaz" demek bile yaklaşık %84 accuracy verir, bu yüzden accuracy raporlanmıyor. Bunun yerine
   **average precision (AP)** ve **eğitim verisinin out-of-fold tahminlerinde seçilen eşikte precision/recall** kullanılıyor.
2. **`PageValues` hedef değişkeni sızdırıyor.** `PageValues` tek başına AP ≈ 0,62 veriyor. Çıkarılınca tüm modellerin AP'si
   yaklaşık yarıya düşüyor (CatBoost için 0,73 → 0,34). Bu veri setinde tüm sütunlarla görülen "%93 ROC-AUC" gibi
   sonuçlar, canlı tahmin için gerçekçi bir skor değildir.
3. **Gerçekçi canlı oturum senaryosunda CatBoost önde, ama fark küçük.** AP: CatBoost 0,352, Lojistik Regresyon 0,334,
   KNN 0,320. %95 bootstrap güven aralıkları örtüşüyor, yani sıralama kesin değil, yalnızca işaret ediyor.
   Ayarlanmış KNN lojistik regresyonla yarışabiliyor ama hiçbir senaryoda en iyisi olmuyor.
4. **Çalışma noktası (canlı oturum, CatBoost):** oturumların %29,5'ini işaretler, alıcıların **%60,7'sini yakalar**,
   precision **%32,2**'dir. Bu, temel orandan yaklaşık **2,1 kat** daha iyidir.

## Sonuçlar

Ayrılmış test seti: 2.441 oturum, %15,6 pozitif. Tek bir tabakalı %80/%20 bölme (seed 42) tüm modeller için ortaktır.
Eşik, eğitim verisinin 5 katlı out-of-fold tahminlerinde F1'i maksimize eden değerdir, test seti üzerinde asla ayarlanmaz.
AP aralıkları test seti üzerinde %95 bootstrap güven aralıklarıdır. Yalnızca sınıf oranını tahmin eden taban çizgisinin AP'si 0,156'dır.

### `live_session`: oturum sürerken bilinen 14 özellik (canlıya alınabilecek senaryo)

| Model | Average precision (%95 GA) | ROC-AUC | Eşik | Precision | Recall |
|---|---|---|---|---|---|
| KNN | 0,320 (0,283–0,364) | 0,737 | 0,197 | 0,286 | 0,660 |
| Lojistik Regresyon | 0,334 (0,296–0,383) | 0,751 | 0,176 | 0,291 | 0,665 |
| **CatBoost** | **0,352 (0,314–0,402)** | **0,773** | 0,196 | 0,322 | 0,607 |

### `full_session`: 17 sütunun tamamı (yalnızca geriye dönük analiz, sızıntılı `PageValues` dahil)

| Model | Average precision (%95 GA) | ROC-AUC | Eşik | Precision | Recall |
|---|---|---|---|---|---|
| KNN | 0,715 (0,668–0,759) | 0,914 | 0,312 | 0,610 | 0,725 |
| Lojistik Regresyon | 0,697 (0,650–0,752) | 0,922 | 0,292 | 0,626 | 0,717 |
| **CatBoost** | **0,752 (0,711–0,794)** | **0,936** | 0,325 | 0,637 | 0,723 |

### `session_start`: oturum açıldığı anda bilinen 8 özellik

| Model | Average precision (%95 GA) | ROC-AUC | Eşik | Precision | Recall |
|---|---|---|---|---|---|
| KNN | 0,276 (0,243–0,316) | 0,687 | 0,175 | 0,255 | 0,660 |
| Lojistik Regresyon | 0,280 (0,247–0,322) | 0,702 | 0,164 | 0,259 | 0,662 |
| **CatBoost** | **0,284 (0,247–0,326)** | 0,693 | 0,185 | 0,274 | 0,552 |

Tüm tablolar (Brier skoru dahil) [`reports/results.md`](reports/results.md) ve `reports/metrics.json` dosyalarındadır.

![Precision-recall eğrileri, canlı oturum](reports/figures/pr_curve_live_session.png)

### Sızıntı ablasyonu (aynı bölme, aynı pipeline, varsayılan hiperparametreler)

| Özellik kümesi | LogReg AP | CatBoost AP |
|---|---|---|
| 17 özelliğin tamamı | 0,695 | 0,729 |
| `PageValues` çıkarıldı | 0,337 | 0,345 |
| `BounceRates`, `ExitRates` çıkarıldı | 0,689 | 0,723 |
| üçü birden çıkarıldı (= `live_session`) | 0,327 | 0,334 |
| yalnızca `PageValues` | 0,621 | 0,613 |

![PageValues sızıntısı](reports/figures/pagevalues_leak.png)

## Her özellik tahmin anında kullanılabilir mi?

Amaç oturum **bitmeden** harekete geçmekse (indirim, sohbet penceresi, reklam bütçesi), her girdinin o anda mevcut olması gerekir.
Denetim kodda (`src/shoppers/features.py`) yer alır ve [`docs/feature_availability.md`](docs/feature_availability.md) dosyasında
(İngilizce) açıklanır:

* ✅ **Oturum başında bilinenler:** `Month`, `SpecialDay`, `Weekend`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`.
* ⚠️ **Akan sayaçlar** (`ProductRelated`, `*_Duration` vb.): oturum sürerken geçerlidir, ancak CSV'deki değerler *oturum sonu
  toplamlarıdır*. Canlı model daha küçük, kısmi değerler görür; bu yüzden gerçek zamanlı performansın benchmark'tan düşük çıkması beklenmelidir.
  Çözüm: tıklama akışı anlık görüntülerini kaydedip modeli bunlarla eğitmek.
* ⛔ **Güvenli olmayanlar:** `PageValues` (işlemin kendisinden türetilir), `BounceRates`/`ExitRates` (hesaplanma zamanı belirsiz
  Google Analytics toplamları). Bunlar `live_session` senaryosundan ve API'den dışlanmıştır.

## Yöntem

* **Veri:** UCI veri seti. 125 birebir tekrar eden satır atıldı (aksi halde aynı oturumlar hem eğitim hem test setine düşebilir).
* **Pipeline:** `ColumnTransformer` (sayım/süre sütunları için log1p + standart ölçekleme, kategorik kimlikler için one-hot;
  nadir seviyeler birleştirilir, görülmemiş kategoriler yok sayılır), ardından model. Ön işleme yalnızca eğitim katlarında fit edilir.
* **Aynı bölmeler:** tek bir tabakalı %80/%20 bölme ve tek bir `StratifiedKFold(5)` nesnesi hem ayarlama hem out-of-fold
  skorlama için tüm modellerde ortak kullanılır.
* **Ayarlama:** average precision üzerinde grid search. KNN: `k ∈ {15…200}`, uniform/distance ağırlık. LogReg: `C`. CatBoost: derinlik, öğrenme oranı (300 ağaç).
* **Eşik:** eğitim verisinin out-of-fold tahminlerinde max-F1 (`choose_threshold` ayrıca minimum precision kısıtını da destekler).

## Hızlı başlangıç

```bash
git clone https://github.com/kdemirwarehouse/online-shoppers-intention-eda-knn
cd online-shoppers-intention-eda-knn
pip install -e ".[api,dev]"

python -m shoppers.benchmark      # 3 model x 3 senaryo, reports/ ve models/ klasörlerine yazar
python -m shoppers.ablation       # sızıntı ablasyonu
python -m shoppers.eda            # EDA grafikleri
pytest -q                         # testler
```

Veri seti `data/raw/` içinde hazır gelir; `shoppers.data.download()` onu UCI'dan yeniden indirir.

### Tahmin servisi

```bash
python -m shoppers.benchmark --feature-sets live_session
uvicorn shoppers.api:app --reload
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "Administrative": 1, "Administrative_Duration": 40, "Informational": 0, "Informational_Duration": 0,
  "ProductRelated": 18, "ProductRelated_Duration": 640, "SpecialDay": 0, "Month": "Nov",
  "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2,
  "VisitorType": "Returning_Visitor", "Weekend": false}'
# {"purchase_probability": 0.2947, "will_purchase": true, "threshold": 0.1961, "model": "catboost"}
```

Etkileşimli dokümantasyon `/docs` adresindedir. API yalnızca `live_session` özelliklerini kabul eder.
Docker: `docker build -t shoppers-api . && docker run -p 8000:8000 shoppers-api`.

## Proje yapısı

```
src/shoppers/   data.py · features.py (denetim + pipeline) · models.py · evaluate.py · benchmark.py · ablation.py · eda.py · api.py
tests/          pytest paketi (özellikler, metrikler, pipeline'lar, veri seti, API)
notebooks/      02_uci_benchmark.ipynb (çalıştırılmış anlatım) · legacy/ (ilk sürüm, kendi README'sine bakın)
reports/        results.md, metrics.json, leakage_ablation.md, figures/
docs/           feature_availability.md
.github/        CI: Python 3.10 ve 3.12 üzerinde ruff + pytest
```

## Sınırlamalar

* Satırlarda zaman damgası yok; bu yüzden bölme kronolojik değil, rastgele tabakalıdır. Zamana dayalı bölme daha sıkı bir testtir.
* Akan sayaçlar oturum sonu toplamlarıdır (yukarıya bakın); canlıdaki performans raporlanandan muhtemelen daha düşük olur.
* Tek bir 2.441 oturumluk test bölmesi kullanıldı: AP aralıkları geniştir ve canlı senaryolarda CatBoost'un lojistik regresyona üstünlüğü gürültü sınırları içindedir.
* Olasılıklar kalibre edilmemiştir; Brier skorları raporlanır ama henüz kalibrasyon adımı uygulanmaz.
* Bu deponun ilk sürümü, 7.840 etiketli satırın yalnızca 13'ünün negatif olduğu sentetik bir veri seti kullanıyordu; yalnızca geçmiş
  kaydı olarak `data/raw/legacy_*.csv` ve `notebooks/legacy/` altında tutulmaktadır.

## Veri atfı

Sakar, C.O., Polat, S.O., Katircioglu, M., Kastro, Y. *Real-time prediction of online shoppers' purchasing intention using
multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications 31, 6893–6908 (2019).

## Lisans

MIT, ayrıntılar için [`LICENSE`](LICENSE) dosyasına bakın.
