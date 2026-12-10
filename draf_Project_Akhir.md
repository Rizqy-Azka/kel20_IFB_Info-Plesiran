# Draf Pemahaman Proyek & Glosarium Istilah Data Science (`Project_Akhir.ipynb`)

> **Proyek Akhir Praktikum Data Science 2026/2027 — Kelompok 20 (Kelas IF-B / Info-Plesiran)**  
> **Judul:** Prediksi Rating Pengunjung Destinasi Wisata di India Menggunakan Machine Learning  
> **Anggota:** Fauzan Rifqi Wibowo (123240177), Muammar Haqqi Wahyatma (123240204), Rizqy Wildan Azka (123240219), Kevin Diaz Varel (123240220)  
> **Notebook Utama:** `Project_Akhir.ipynb` *(versi asli dengan 10 fitur numerik murni termasuk `latitude` & `longitude`)*

---

## Bagian 1 — Pemahaman Menyeluruh Tentang Proyek (Alur End-to-End)

Bagian ini disusun agar seluruh 4 anggota kelompok memahami **alur cerita proyek secara utuh** dari awal hingga akhir untuk menghadapi presentasi 7 menit dan sesi tanya jawab individu 13 menit tanpa catatan.

### 1. Apa Masalah yang Ingin Diselesaikan? (Business Understanding)
- Pengelola destinasi wisata ingin mengetahui bagaimana faktor kondisi kunjungan dan geografis—meliputi **suhu, kelembapan, curah hujan, skor kesesuaian cuaca, tingkat keramaian, bulan/tahun kunjungan, koordinat lokasi (`latitude`, `longitude`), dan biaya tiket masuk**—berkaitan dengan penilaian kepuasan pengunjung (`user_rating`).
- **Target (`y`):** `user_rating`, berupa angka numerik kontinu pada rentang **2,40 hingga 5,00**. Karena target berupa angka kontinu (bukan kelas kategori), metode yang digunakan adalah **Supervised Learning — Regresi**.
- **Batasan Praktikum:** Seluruh fitur dibatasi pada **variabel numerik murni** sesuai materi praktikum, tanpa memakai kolom ID (`row_id`, `place_id`) dan tanpa memakai kolom berisiko *target leakage* (`sentiment_score`, `final_recommendation_score`).
- **Metrik Penilaian:**
  - **MAE** (*Mean Absolute Error*) — prioritas utama karena langsung bermakna rata-rata selisih tebakan dalam satuan poin bintang.
  - **RMSE** (*Root Mean Squared Error*) — untuk mendeteksi sensitivitas terhadap kesalahan prediksi yang besar/ekstrem.
  - **R² Score** — proporsi variasi `user_rating` yang berhasil dijelaskan oleh model (dibandingkan terhadap *Baseline Mean Predictor*).

### 2. Seperti Apa Datanya? (Data Gathering & EDA)
- **Sumber:** *Indian Tourist Attraction Dataset* (Kaggle), tersimpan pada `indian_tourist_places_dataset.csv`.
- **Ukuran Awal:** **13.000 baris × 34 kolom**, mencakup **74 destinasi unik** (`place_id`) di India dari tahun **2019–2024**.
- **Pemeriksaan Kualitas Data:**
  - **Duplikasi identik:** `0` baris duplikat.
  - **Target kosong (`user_rating`):** terdapat **256 baris** tanpa nilai rating → **dihapus** karena dalam *supervised learning* baris tanpa kunci jawaban tidak dapat dipakai melatih atau menguji model. Hasil bersih tersisa **12.744 baris**.
  - **Missing pada 10 fitur (setelah drop target):** `entry_fee_inr` (`747`), `rainfall_mm` (`663`), `temperature_c` (`505`), `weather_suitability_score` (`505`), `crowd_numeric` (`418`), `humidity_percent` (`345`), `latitude` (`155`), `longitude` (`117`), `visit_month` (`0`), `visit_year` (`0`). Nilai kosong fitur **tidak dihapus**, melainkan diimputasi dengan **median dari `X_train`**.
- **Distribusi Target (`user_rating`):**
  - Min = **2,40**, Q1 = **4,10**, Median = **4,40**, Mean = **4,38**, Q3 = **4,70**, Max = **5,00**, Std Dev = **0,42**.
  - Distribusi **miring ke kiri** (*negatively skewed*): mayoritas rating terkonsentrasi tinggi di **4,10–4,70**, sedangkan rating rendah (`< 3,0`) sangat jarang (`< 1%`).
- **Temuan Korelasi Fitur dengan `user_rating` (Cell 19):**
  1. `latitude`: **`+0,1164`** *(terkuat — destinasi di lintang lebih utara cenderung memiliki rating sedikit lebih tinggi)*
  2. `crowd_numeric`: **`+0,0520`** *(kedua)*
  3. `longitude`: **`+0,0221`** *(ketiga)*
  4. `rainfall_mm`: `+0,0106`
  5. `visit_month`: `+0,0031`
  6. `entry_fee_inr`: `-0,0016`
  7. `weather_suitability_score`: `-0,0045`
  8. `visit_year`: `-0,0106`
  9. `temperature_c`: `-0,0129`
  10. `humidity_percent`: `-0,0144`
  - *Makna EDA:* Semua korelasi linear tergolong lemah (`|r| < 0,12`), sehingga penting membandingkan model linear dengan model non-linear (*Random Forest*) serta membandingkan keduanya melawan *Baseline*.

### 3. Apa Saja 10 Fitur yang Digunakan?
Seluruh 10 fitur pada `Project_Akhir.ipynb` adalah variabel numerik yang sudah tersedia sebelum/saat kunjungan (bebas *post-visit leakage*):
1. `temperature_c` — suhu udara (°C, rentang 1,3–44,6)
2. `humidity_percent` — kelembapan udara (%, rentang 11–100)
3. `rainfall_mm` — curah hujan (mm, rentang 0–50)
4. `weather_suitability_score` — skor kecocokan cuaca (0,10–1,00)
5. `crowd_numeric` — tingkat keramaian numerik (`1` = Low, `2` = Medium, `3` = High)
6. `visit_month` — bulan kunjungan (1–12)
7. `visit_year` — tahun kunjungan (2019–2024)
8. `latitude` — koordinat lintang lokasi destinasi (9,10° – 34,09° LU)
9. `longitude` — koordinat bujur lokasi destinasi (72,82° – 88,35° BT)
10. `entry_fee_inr` — biaya tiket masuk dalam Rupee India (0–500 INR)

### 4. Bagaimana Alur Preprocessing & Pelatihan 2 Model?
1. **Cleaning & Seleksi Fitur:** Menghapus 256 baris dengan `user_rating` kosong dan memastikan 0 duplikat → **12.744 baris bersih**. Tidak perlu *encoding* teks karena seluruh 10 fitur sudah numerik murni.
2. **Pemisahan Data Berbasis Grup (`GroupShuffleSplit`):**
   - Data dibagi **80% Train : 20% Test** menggunakan `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` dengan `groups = place_id`.
   - **Data Latih (`X_train`):** **10.186 baris** dari **59 destinasi unik**.
   - **Data Uji (`X_test`):** **2.558 baris** dari **15 destinasi unik** (*unseen places*).
   - **Irisan destinasi latih–uji = `0`**, sehingga model benar-benar diuji kemampuannya memprediksi destinasi wisata baru yang belum pernah dilihat saat pelatihan.
3. **Imputasi Median (`SimpleImputer(strategy="median")`):**
   - Di-`fit_transform` **hanya pada `X_train`**, lalu di-`transform` pada `X_test` untuk mencegah *preprocessing data leakage*. Hasilnya: `0` *missing value* di train dan test.
4. **Standardisasi (`StandardScaler`):**
   - Di-`fit_transform` hanya pada `X_train_imputed` (rata-rata = `0`, standar deviasi = `1`).
   - **Khusus untuk Linear Regression** agar perbedaan skala fitur (`entry_fee_inr` 0–500 vs `weather_suitability_score` 0,1–1,0) seimbang. Random Forest tidak membutuhkan scaling karena bekerja menggunakan pemisahan ambang batas (*threshold split*).
5. **Pelatihan 2 Model dari Materi Praktikum:**
   - **Model 1 — `LinearRegression()`:** Model dasar parametrik (OLS) bervarians rendah (*low variance*), stabil untuk generalisasi, dan bobot koefisiennya mudah dijelaskan.
   - **Model 2 — `RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)`:** Ensemble 200 pohon keputusan (*bagging*) untuk menguji apakah terdapat hubungan non-linear dan interaksi antar fitur (misal suhu × hujan × lokasi) yang tidak tertangkap oleh garis lurus.
   - **Reproducibility:** Penetapan `random_state=42` pada split dan Random Forest menjamin angka hasil selalu **100% identik** setiap kali notebook dijalankan ulang (*Restart & Run All*).

### 5. Bagaimana Hasil Akhir & Evaluasi Train vs Test?

#### A. Tabel Perbandingan Metrik (Train vs Test & Baseline)
| Model | Split | MAE ↓ | RMSE ↓ | R² Score ↑ | Diagnosis |
|---|---|---:|---:|---:|---|
| **Baseline (Mean Predictor)** | Test (2.558 baris / 15 *unseen*) | `0,3398` | `0,4176` | `-0,0059` | Acuan tebakan rata-rata `y_train` (`4,3879`) |
| **Linear Regression** | Train (10.186 baris / 59 destinasi) | `0,3420` | `0,4166` | `+0,0126` | Stabil |
| **Linear Regression (Terbaik)** | **Test (2.558 baris / 15 *unseen*)** | **`0,3350`** | **`0,4112`** | **`+0,0246`** | **Tidak Overfitting & Unggul di Atas Baseline** |
| **Random Forest (200 pohon)** | Train (10.186 baris / 59 destinasi) | `0,1183` | `0,1458` | `+0,8790` | Sangat menghafal data latih |
| **Random Forest (200 pohon)** | Test (2.558 baris / 15 *unseen*) | `0,3586` | `0,4438` | `-0,1357` | **Overfitting Parah & Kalah dari Baseline** |

#### B. Mengapa Random Forest Mengalami Overfitting Parah?
- Pemeriksaan *Feature Importance* menunjukkan bahwa **41,9% total bobot keputusan Random Forest** bertumpu hanya pada koordinat GPS: **`latitude` (`24,8%`) + `longitude` (`17,0%`)**, diikuti `temperature_c` (`10,9%`), `weather_suitability_score` (`10,4%`), `rainfall_mm` (`10,0%`), `humidity_percent` (`9,5%`), `entry_fee_inr` (`5,8%`), `visit_month` (`5,0%`), `visit_year` (`4,4%`), dan `crowd_numeric` (`2,3%`).
- Karena kedalaman pohon tidak dibatasi (`max_depth=None`), ke-200 pohon memecah ruang koordinat GPS menjadi "kotak-kotak peta" yang menghafal 59 destinasi latih (`Train R² = 0,8790`). Saat bertemu 15 destinasi baru di `X_test`, Random Forest meminjam rating dari destinasi latih terdekat secara geografis, sehingga tebakannya meleset jauh (**spatial overfitting**, `Test R² = -0,1357`).
- Sebaliknya, **Linear Regression** hanya menggunakan tren linear global (`latitude +0,0383`, `crowd_numeric +0,0225`, `rainfall_mm +0,0096`, `longitude +0,0085`), sehingga tidak bisa menghafal titik lokasi individual dan jauh lebih stabil pada destinasi baru.

#### C. Arti Metrik dalam Bahasa Sehari-hari
- **MAE = `0,3350` (Linear Regression):** Secara rata-rata, prediksi rating model meleset sekitar **0,34 poin bintang** dari rating asli pengunjung pada skala 2,40–5,00 (lebih baik daripada tebakan rata-rata baseline yang meleset 0,340 poin dan Random Forest yang meleset 0,359 poin).
- **RMSE = `0,4112`:** Rata-rata penalti kesalahan dengan bobot lebih berat untuk kasus meleset jauh adalah sekitar **0,41 poin bintang**.
- **R² = `+0,0246`:** Kesepuluh fitur numerik + GPS ini baru mampu menjelaskan sekitar **2,46%** variasi naik-turunnya rating; sekitar **97,54%** sisanya dipengaruhi faktor di luar 10 fitur tersebut (misal fasilitas, pelayanan, estetika tempat, serta konten teks ulasan).
- **R² = `-0,1357` (Random Forest):** R² negatif berarti tebakan Random Forest pada destinasi baru **lebih buruk daripada sekadar menebak angka rata-rata** untuk semua pengunjung.

### 6. Analisis Kesalahan Nyata pada Data Test (15 Destinasi *Unseen*)
1. **Kesalahan Individual Terbesar — `Pari Mahal, Srinagar` (`row_id = 6042`, Historic):**
   - **Rating asli:** `2,70` | **Prediksi LR:** `4,45` (error **`+1,75`**) | **Prediksi RF:** `4,49` (error **`+1,79`**).
   - *Dugaan penyebab:* Rating `< 3,0` sangat langka (`< 1%`) akibat distribusi target yang menumpuk di `4,10–4,70`, sehingga kedua model menarik prediksi mendekati rata-rata tinggi (~4,4). Selain itu, 10 fitur numerik tidak menangkap alasan kekecewaan pengunjung yang tersimpan di teks ulasan (`review_text`).
2. **Bukti Nyata *Spatial Overfitting* RF — `Alappuzha Beach, Alleppey` (`PL1787`, 169 kunjungan):**
   - **Rata-rata rating asli:** `4,25` | **Rata-rata LR:** `4,32` (`MAE 0,311`) | **Rata-rata RF:** `4,65` (`MAE 0,453`).
   - Pada salah satu kunjungan (`row_id = 11362`, *High Crowd, Heavy Rain*), rating asli `3,30` ditebak RF hingga `4,70` (error **`+1,40`**). Penyebabnya, RF menempelkan pola rating tinggi dari destinasi latih lain yang berada di dekat koordinat GPS wilayah Kerala.
3. **Destinasi dengan MAE Terburuk — `Emerald Lake, Ooty` (`PL4286`, 168 kunjungan):**
   - **Rata-rata rating asli:** `3,99` | **LR:** `4,33` (`MAE 0,443`) | **RF:** `4,38` (`MAE 0,484`), misalnya `row_id = 10618` (asli `2,90`, LR `4,35`, RF `4,39`).
4. **Destinasi Paling Akurat — `Qutub Minar, Delhi` (`PL0730`, aktual `4,52`, `MAE LR 0,281`) & `Hadimba Temple, Manali` (`PL5114`, aktual `4,47`, `MAE LR 0,285`):**
   - Karena rating aslinya dekat dengan pusat distribusi mayoritas (`~4,4–4,5`).

### 7. Kesimpulan, Keterbatasan & Rekomendasi
- **Model Terbaik:** **Linear Regression** — bukan hanya karena unggul di seluruh metrik data test (`MAE 0,3350`, `RMSE 0,4112`, `R² +0,0246`), tetapi juga karena **stabil tanpa overfitting**, **mengalahkan baseline**, serta koefisiennya mudah dijelaskan.
- **Status Target Business Understanding:** **Tercapai Sebagian.** Secara metodologi berhasil membangun pipeline pemodelan yang bersih, bebas kebocoran split (`GroupShuffleSplit`), dan memilih model terbaik secara objektif; namun secara daya prediksi (`R² = 2,46%`), 10 fitur numerik saja belum cukup kuat untuk sistem prediksi rating presisi tinggi.
- **Keterbatasan Utama:**
  1. Distribusi `user_rating` sangat miring ke kiri (*skewed*) di rentang `4,10–4,70`.
  2. Pembatasan hanya pada 10 fitur numerik membuat informasi kaya pada kolom kategori (`category`, `season`, `travel_type`) dan teks ulasan (`review_text`) tidak ikut dimodelkan.
  3. Pemakaian koordinat `latitude` & `longitude` mentah bersama `max_depth=None` memicu *spatial overfitting* parah pada Random Forest.
- **Rekomendasi Pengembangan Lanjutan:**
  1. **Hapus koordinat `latitude`/`longitude` mentah** atau ubah menjadi fitur agregasi wilayah/kategori agar pohon keputusan tidak menghafal peta lokasi latih.
  2. **Hyperparameter tuning:** batasi `max_depth` (mis. 4–8) dan naikkan `min_samples_leaf` pada Random Forest melalui *GroupKFold Cross-Validation*, atau uji **Ridge / Lasso Regression**.
  3. **Pengayaan fitur:** terapkan *One-Hot Encoding* untuk `category`, `season`, `travel_type` serta ekstraksi fitur teks (`review_text`) menggunakan NLP.

---

## Bagian 2 — Glosarium Istilah-Istilah yang Digunakan dalam Proyek

Daftar istilah ini dikelompokkan berdasarkan tahapan Data Science agar mudah diingat saat sesi tanya jawab individu.

### A. Konsep Dasar & Data
| Istilah | Arti Sederhana | Penerapan di `Project_Akhir.ipynb` |
|---|---|---|
| **Business Understanding** | Tahap pertama Data Science untuk merumuskan masalah bisnis, tujuan, target, metrik sukses, dan batasan proyek sebelum menulis kode. | Menetapkan target `user_rating`, memilih Regresi, membatasi 10 fitur numerik, dan menentukan metrik MAE, RMSE, R². |
| **Supervised Learning** | Metode Machine Learning yang belajar dari data yang memiliki "kunci jawaban" (label/target). | Model belajar memprediksi `user_rating` dari 10 kolom fitur numerik. |
| **Regresi (*Regression*)** | Tugas *supervised learning* ketika target berupa **angka kontinu** (bukan label kelas diskrit). | Memprediksi `user_rating` yang bernilai desimal kontinu antara `2,40` hingga `5,00`. |
| **Target (`y`) / Variabel Dependen** | Kolom nilai yang ingin diprediksi oleh model. | Kolom `user_rating`. |
| **Fitur (`X`) / Prediktor / Variabel Independen** | Kolom masukan yang dipakai model untuk menebak target. | 10 fitur numerik: `temperature_c`, `humidity_percent`, `rainfall_mm`, `weather_suitability_score`, `crowd_numeric`, `visit_month`, `visit_year`, `latitude`, `longitude`, `entry_fee_inr`. |
| **EDA (*Exploratory Data Analysis*)** | Eksplorasi data dengan statistik deskriptif dan grafik untuk memahami distribusi, nilai kosong, outlier, dan korelasi. | Histogram `user_rating` (Cell 13), distribusi 16 variabel numerik (Cell 16), dan heatmap korelasi (Cell 19). |
| **Missing Value (`NaN`)** | Sel data yang kosong/tidak tercatat. | `256` kosong di `user_rating` (dihapus); nilai kosong di 8 fitur numerik (diimputasi median `X_train`). |
| **Skewed Distribution (*Negatively Skewed*)** | Sebaran data miring tidak simetris; *negatively skewed* (miring ke kiri) berarti ekor panjang di nilai rendah dan mayoritas data menumpuk di nilai tinggi. | `user_rating` menumpuk di `4,10–4,70` (Mean `4,38`, Median `4,40`) dengan ekor kiri sampai `2,40`. |
| **Outlier** | Nilai ekstrem yang jauh dari mayoritas data. | Rating rendah `2,40–2,70` atau tiket `500` INR; tidak asal dibuang karena masih valid secara konteks. |
| **Korelasi (*Pearson Correlation*)** | Ukuran kekuatan & arah hubungan **garis lurus** antar dua variabel numerik (`-1` hingga `+1`; `0` = tidak ada hubungan linear). | Korelasi tertinggi dengan `user_rating` adalah `latitude` (`+0,1164`), diikuti `crowd_numeric` (`+0,0520`) dan `longitude` (`+0,0221`). |

### B. Preprocessing, Pemisahan Data & Kebocoran Data
| Istilah | Arti Sederhana | Penerapan di `Project_Akhir.ipynb` |
|---|---|---|
| **Data Cleaning** | Membersihkan data dari baris tidak valid (target kosong, duplikat) sebelum pemodelan. | Menghapus `256` baris tanpa `user_rating` + cek duplikat (`0`) → `12.744` baris bersih. |
| **Data Leakage (Kebocoran Data)** | Masuknya informasi data uji atau informasi yang berasal dari target ke proses pelatihan sehingga skor terlihat tinggi secara semu. | Dicegah dengan: (1) membuang `sentiment_score` & `final_recommendation_score`, (2) `GroupShuffleSplit` berbasis `place_id`, (3) `fit` imputer & scaler hanya pada `X_train`. |
| **Train Set & Test Set** | Pemisahan data menjadi data latih (*train*) untuk belajar dan data uji (*test*) yang disembunyikan untuk evaluasi objektif. | `80%` Train (`10.186` baris / `59` destinasi) dan `20%` Test (`2.558` baris / `15` destinasi). |
| **`GroupShuffleSplit`** | Metode split berbasis kelompok (*group*) agar baris dari kelompok yang sama tidak terpecah ke train dan test sekaligus. | Grup = `place_id`. Menjamin **0 irisan destinasi** antara data latih dan data uji. |
| **Unseen Places** | Destinasi wisata pada data uji yang belum pernah dilihat model selama proses pelatihan. | `15` destinasi baru pada `X_test` (seperti Pari Mahal, Alappuzha Beach, Emerald Lake, Ooty Lake, Qutub Minar, Red Fort, Hawa Mahal, dll.). |
| **Imputasi Median (`SimpleImputer`)** | Mengisi data kosong fitur dengan nilai tengah (*median*). Lebih tahan terhadap outlier/skew dibanding rata-rata (*mean*). | `SimpleImputer(strategy="median")` di-`fit_transform` di `X_train`, lalu `transform` di `X_test` (`0` missing). |
| **Standardisasi / Z-Score (`StandardScaler`)** | Menyamakan skala fitur dengan rumus $z = \frac{x - \mu}{\sigma}$ agar tiap fitur ber-mean `0` dan standar deviasi `1`. | Khusus untuk `LinearRegression` agar `entry_fee_inr` (`0–500`) tidak mendominasi `weather_suitability_score` (`0,1–1,0`). |
| **Pipeline** | Rangkaian langkah preprocessing dan pemodelan yang terurut dan konsisten dari data latih ke data uji. | Cleaning → `GroupShuffleSplit` → `SimpleImputer(median)` → `StandardScaler` (khusus LR) → Fit Model. |

### C. Modelling, Parameter & Overfitting Spasial
| Istilah | Arti Sederhana | Penerapan di `Project_Akhir.ipynb` |
|---|---|---|
| **Linear Regression (OLS — *Ordinary Least Squares*)** | Algoritma regresi klasik yang mencari satu bidang lurus terbaik untuk meminimalkan jumlah kuadrat error. Bersifat analitik deterministik. | Model 1; menghasilkan prediksi paling stabil dan menjadi **model terbaik** (`MAE 0,3350`). |
| **Koefisien Terstandardisasi (*Standardized Coefficient*)** | Bobot setiap fitur pada Linear Regression setelah `StandardScaler`, sehingga kekuatannya dapat dibandingkan langsung. | Terbesar: `latitude` (`+0,0383`), `crowd_numeric` (`+0,0225`), `rainfall_mm` (`+0,0096`), `longitude` (`+0,0085`). |
| **Decision Tree** | Model berbasis aturan cabang "jika–maka" (*if–else*) yang membagi data berdasarkan ambang batas fitur. | Unit pohon penyusun di dalam Random Forest. |
| **Random Forest Regressor (Ensemble / Bagging)** | Gabungan (*ensemble*) banyak *decision tree* yang dilatih pada sampel acak (*bootstrap*) lalu dirata-ratakan (*bagging*). | Model 2 dengan `n_estimators=200`. |
| **Hyperparameter** | Pengaturan model yang ditetapkan sebelum pelatihan (bukan dipelajari dari data). | `n_estimators=200`, `max_depth=None` (default), `min_samples_leaf=1` (default). |
| **`n_estimators`** | Jumlah pohon keputusan dalam Random Forest. | Ditetapkan `200` (ditingkatkan dari 100 agar estimasi rata-rata pohon lebih stabil). |
| **`max_depth`** | Batas maksimal kedalaman percabangan tiap pohon. Jika `None`, pohon tumbuh penuh sampai daun sangat sempit sehingga rentan overfitting. | Default `None` di notebook; memicu overfitting parah saat dipadukan dengan koordinat GPS. |
| **`n_jobs=-1`** | Opsi komputasi paralel `scikit-learn` untuk memakai semua core CPU agar training lebih cepat. | Digunakan pada `RandomForestRegressor(..., n_jobs=-1)`. |
| **Reproducibility & `random_state`** | Konsistensi eksperimen agar angka selalu identik saat dijalankan ulang. `random_state` adalah angka benih (*seed*) generator acak. | `random_state=42` dikunci di `GroupShuffleSplit` dan `RandomForestRegressor`. |
| **Feature Importance** | Persentase kontribusi tiap fitur dalam menurunkan error pemecahan cabang pohon di Random Forest. | **`latitude` (`24,8%`) + `longitude` (`17,0%`) = `41,9%`**, sisanya cuaca (`40,8%`), tiket & waktu (`15,1%`), `crowd_numeric` (`2,3%`). |
| **Spatial Overfitting** | Kondisi ketika model pohon terlalu menghafal koordinat geografis (`latitude`/`longitude`) titik data latih sehingga gagal saat diuji pada lokasi/destinasi baru. | Terjadi pada Random Forest (`Train R² = 0,8790` anjlok menjadi `Test R² = -0,1357`, contoh kasus Alappuzha Beach). |

### D. Evaluasi, Generalisasi & Pengembangan Lanjutan
| Istilah | Arti Sederhana | Penerapan di `Project_Akhir.ipynb` |
|---|---|---|
| **Baseline (Mean Predictor)** | Model pembanding paling sederhana yang selalu menebak rata-rata target data latih (`4,3879`). Model ML yang layak harus mengalahkan baseline. | Baseline Test: `MAE 0,3398`, `RMSE 0,4176`, `R² -0,0059`. Hanya **Linear Regression** yang mengalahkan baseline; Random Forest kalah. |
| **MAE (*Mean Absolute Error*)** | Rata-rata nilai mutlak selisih nilai asli dan prediksi: $\text{MAE} = \frac{1}{n}\sum \|y_i - \hat{y}_i\|$. Makin kecil makin baik. | LR = `0,3350` poin bintang (terbaik), RF = `0,3586`. |
| **RMSE (*Root Mean Squared Error*)** | Akar dari rata-rata kuadrat kesalahan: $\text{RMSE} = \sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$. Lebih sensitif terhadap error ekstrem. | LR = `0,4112` (terbaik), RF = `0,4438`. |
| **R² Score (Koefisien Determinasi)** | Proporsi variasi target yang dijelaskan model dibanding tebakan rata-rata (`1,0` = sempurna, `0` = setara rata-rata, **negatif** = lebih buruk dari rata-rata). | LR = `+0,0246` (~2,46% variasi), RF = `-0,1357` (lebih buruk dari menebak rata-rata). |
| **Residual** | Selisih nilai asli dikurangi nilai prediksi ($e_i = y_{\text{test}} - \hat{y}$). Residual negatif berarti model menebak terlalu tinggi (*over-predict*). | Histogram residual (Cell 41) berpusat dekat `0` dengan ekor kiri negatif saat rating asli rendah (`< 3,0`) ditebak sekitar `4,3–4,5`. |
| **Generalisasi (*Generalization*)** | Kemampuan model mempertahankan akurasi pada data baru yang belum pernah dilihat saat training. | Diukur pada `15` destinasi *unseen* di `X_test`. |
| **Overfitting** | Model terlalu menghafal pola/noise data latih sehingga skor train sangat tinggi namun anjlok di data test. | Random Forest: `Train MAE 0,1183 / R² 0,8790` → `Test MAE 0,3586 / R² -0,1357`. |
| **Bias–Variance Trade-off** | Pertukaran antara kesederhanaan model (*high bias, low variance* seperti Linear Regression) vs fleksibilitas tinggi (*low bias, high variance* seperti Random Forest tanpa batas kedalaman). | Pada data dengan sinyal lemah + `GroupShuffleSplit`, model *low variance* (Linear Regression) jauh lebih unggul. |
| **Hyperparameter Tuning / `GroupKFold`** | Pencarian kombinasi parameter optimal (`max_depth`, `min_samples_leaf`) menggunakan validasi silang berbasis grup (`place_id`). | Rekomendasi utama untuk memperbaiki overfitting Random Forest. |
| **Regularisasi (Ridge / Lasso)** | Varian Linear Regression dengan penalti pada besar koefisien untuk menambah stabilitas dan seleksi fitur otomatis. | Rekomendasi pengembangan model linear lanjutan. |
| **One-Hot Encoding & NLP** | *One-Hot Encoding* mengubah fitur kategori (`category`, `season`, `travel_type`) menjadi kolom biner `0/1`; *NLP* mengekstrak fitur dari teks bebas (`review_text`). | Rekomendasi pengayaan fitur agar R² dapat meningkat signifikan. |
