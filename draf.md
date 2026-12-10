# Draf Pemahaman Proyek & Glosarium Istilah Data Science

> **Proyek Akhir Praktikum Data Science 2026/2027 — Kelompok 20 (Kelas IF-B / Info-Plesiran)**  
> **Judul:** Prediksi Rating Pengunjung Destinasi Wisata di India Menggunakan Machine Learning  
> **Anggota:** Fauzan Rifqi Wibowo (123240177), Muammar Haqqi Wahyatma (123240204), Rizqy Wildan Azka (123240219), Kevin Diaz Varel (123240220)  
> **Notebook Utama:** `Project_Akhir_Revisit_Recommend.ipynb` *(salinan eksperimen tanpa `latitude`/`longitude`, diganti `would_revisit` & `would_recommend`)*  
> **Notebook Asli (Pembanding):** `Project_Akhir.ipynb` *(menggunakan `latitude` & `longitude`)*

---

## Bagian 1 — Pemahaman Menyeluruh Tentang Proyek (Alur End-to-End)

Bagian ini disusun agar seluruh anggota kelompok memahami **cerita besar** proyek dari awal sampai akhir tanpa harus menghafal teks secara kaku.

### 1. Apa Masalah yang Ingin Diselesaikan? (Business Understanding)
- Pengelola destinasi wisata ingin mengetahui bagaimana kondisi kunjungan—seperti suhu, kelembapan, curah hujan, kesesuaian cuaca, tingkat keramaian, waktu kunjungan, harga tiket, serta respons pengunjung (`would_revisit` & `would_recommend`)—berkaitan dengan kepuasan pengunjung (`user_rating`).
- **Target (`y`):** `user_rating`, yaitu angka kontinu dari **2,40 sampai 5,00**. Karena target berupa angka kontinu (bukan kategori/kelas), maka metode yang digunakan adalah **Supervised Learning — Regresi**.
- **Metrik Penilaian:**
  - **MAE** (*Mean Absolute Error*) — prioritas utama karena langsung menunjukkan rata-rata melesetnya prediksi dalam satuan poin bintang.
  - **RMSE** (*Root Mean Squared Error*) — untuk melihat apakah ada kesalahan prediksi yang sangat besar (ekstrem).
  - **R² Score** — proporsi variasi rating yang berhasil dijelaskan oleh model.

### 2. Seperti Apa Datanya? (Data Gathering & EDA)
- **Sumber:** *Indian Tourist Attraction Dataset* (Kaggle), disimpan di `indian_tourist_places_dataset.csv`.
- **Ukuran Mentah:** **13.000 baris × 34 kolom**, mencakup **74 destinasi unik** (`place_id`) di India dari tahun 2019–2024.
- **Kualitas Data:**
  - Tidak ada duplikasi baris identik (`0` duplikat).
  - Terdapat **256 baris** dengan `user_rating` kosong (*missing*) → baris ini **dihapus** karena dalam *supervised learning* tidak boleh melatih atau menguji model tanpa kunci jawaban target. Hasilnya tersisa **12.744 baris bersih**.
  - Beberapa kolom fitur masih memiliki *missing value* (misalnya `would_revisit` 914 baris, `entry_fee_inr` 747 baris, `would_recommend` 741 baris, `rainfall_mm` 663 baris). Nilai kosong ini **tidak dihapus**, melainkan diimputasi dengan **median dari data latih**.
- **Distribusi Target (`user_rating`):**
  - Min = **2,40**, Q1 = **4,10**, Median = **4,40**, Mean = **4,38**, Q3 = **4,70**, Max = **5,00**, Std Dev = **0,42**.
  - Distribusi **miring ke kiri** (*negatively skewed*) karena mayoritas pengunjung memberi rating tinggi (4,10–4,70), sementara rating rendah (< 3,0) sangat jarang (< 1%).
- **Temuan Korelasi Fitur dengan `user_rating` (Notebook Salinan):**
  - Paling kuat: `would_recommend` (**+0,2343**).
  - Kedua: `crowd_numeric` (**+0,0520**).
  - Fitur lain (termasuk `would_revisit` **+0,0007**) sangat lemah (mendekati 0).

### 3. Mengapa Fitur `latitude` & `longitude` Diganti `would_revisit` & `would_recommend`?
- **10 Fitur pada Notebook Utama (`Project_Akhir_Revisit_Recommend.ipynb`):**
  1. `temperature_c` (suhu °C)
  2. `humidity_percent` (kelembapan %)
  3. `rainfall_mm` (curah hujan mm)
  4. `weather_suitability_score` (skor kecocokan cuaca 0,1–1,0)
  5. `crowd_numeric` (skala keramaian 1–3)
  6. `visit_month` (bulan 1–12)
  7. `visit_year` (tahun 2019–2024)
  8. `entry_fee_inr` (biaya tiket masuk dalam Rupee India)
  9. `would_revisit` (intensi berkunjung lagi: `Yes=1`, `No=0`)
  10. `would_recommend` (intensi merekomendasikan: `Yes=1`, `No=0`)
- **Alasan Perubahan:**
  - Di versi awal (`Project_Akhir.ipynb`) yang memakai `latitude` & `longitude`, **Random Forest** menaruh **41,9%** bobot keputusannya pada koordinat GPS (`latitude` 24,8% + `longitude` 17,0%). Akibatnya, pohon keputusan bertindak seperti "penghafal peta 59 destinasi latih" dan hancur saat diuji pada 15 destinasi baru (`R² = -0,1357`).
  - Setelah `latitude` & `longitude` dihapus dan diganti `would_revisit` & `would_recommend`, performa **kedua model meningkat**, dan R² Random Forest berbalik dari negatif menjadi **positif** (`+0,0193`).
- **Catatan Kritis (*Post-Visit Leakage*):**
  - `would_revisit` dan `would_recommend` adalah respons yang baru diisi **setelah** wisatawan selesai berkunjung.
  - Oleh karena itu, model ini cocok untuk **analisis keterkaitan paska-kunjungan** atau estimasi rating dari survei singkat Ya/Tidak, namun **tidak boleh** dipakai mentah-mentah jika tujuan bisnisnya memprediksi rating *sebelum* wisatawan datang berkunjung.

### 4. Bagaimana Alur Preprocessing & Pelatihan Model?
1. **Binary Encoding:** `would_revisit` dan `would_recommend` diubah dari teks ke angka (`"Yes" → 1.0`, `"No" → 0.0`). Nilai kosong dibiarkan `NaN` agar diisi otomatis oleh imputer.
2. **Pemisahan Data Berbasis Grup (`GroupShuffleSplit`):**
   - Data dibagi **80% Train : 20% Test** berdasarkan `place_id` dengan `random_state=42`.
   - **Data Latih (`X_train`):** **10.186 baris** dari **59 destinasi unik**.
   - **Data Uji (`X_test`):** **2.558 baris** dari **15 destinasi unik**.
   - **Irisan destinasi train–test = 0**, sehingga evaluasi benar-benar menguji kemampuan model memprediksi destinasi baru (*unseen places*).
3. **Imputasi Median (`SimpleImputer(strategy="median")`):**
   - Dipelajari (`fit_transform`) **hanya dari `X_train`**, lalu diterapkan (`transform`) ke `X_test`. Tujuannya agar informasi dari data uji tidak bocor ke data latih. Hasilnya: 0 *missing value* di train maupun test.
4. **Standardisasi (`StandardScaler`):**
   - Dipelajari hanya dari `X_train_imputed`, mengubah setiap fitur menjadi rata-rata `0` dan standar deviasi `1`.
   - **Hanya dipakai untuk Linear Regression** karena skala fitur sangat berbeda (`entry_fee_inr` 0–500 vs `weather_suitability_score` 0,1–1,0). Random Forest tidak butuh scaling karena bekerja dengan pemisahan ambang batas (*threshold split*).
5. **Pelatihan 2 Model dari Materi Praktikum:**
   - **Linear Regression (`LinearRegression()`):** mempelajari hubungan linear aditif; sederhana, stabil (*low variance*), koefisien mudah dijelaskan.
   - **Random Forest Regression (`RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)`):** ensemble 200 pohon keputusan untuk menangkap pola non-linear dan interaksi antar fitur.
   - Penetapan `random_state=42` pada split dan Random Forest memastikan hasil selalu **identik 100%** saat notebook dijalankan ulang (*Restart & Run All*).

### 5. Bagaimana Hasil Akhir & Perbandingannya?

#### A. Perbandingan Performa di Data Test (2.558 baris / 15 *Unseen Destinations*)
| Model | Versi Lama (`lat`, `lon`) | Versi Utama (`would_revisit`, `would_recommend`) | Keterangan |
|---|---|---|---|
| **Baseline (Mean Predictor)** | MAE `0,3398` \| RMSE `0,4176` \| R² `-0,0059` | MAE `0,3398` \| RMSE `0,4176` \| R² `-0,0059` | Tebakan rata-rata `y_train` |
| **Linear Regression** | MAE `0,3350` \| RMSE `0,4112` \| R² `+0,0246` | **MAE `0,3325` \| RMSE `0,4070` \| R² `+0,0449`** | **Model Terbaik** (stabil, bebas overfitting) |
| **Random Forest (200 trees)** | MAE `0,3586` \| RMSE `0,4438` \| R² `-0,1357` | **MAE `0,3363` \| RMSE `0,4124` \| R² `+0,0193`** | Membaik & kalahkan baseline, tapi masih overfitting |

#### B. Deteksi Overfitting (Train vs Test pada Notebook Utama)
| Model | Split | MAE | RMSE | R² Score | Diagnosis |
|---|---|---:|---:|---:|---|
| **Linear Regression** | Train (59 destinasi) | `0,3354` | `0,4075` | `+0,0555` | Stabil |
| **Linear Regression** | Test (15 unseen) | **`0,3325`** | **`0,4070`** | **`+0,0449`** | **Tidak Overfitting (Good Fit)** |
| **Random Forest** | Train (59 destinasi) | `0,1257` | `0,1537` | `+0,8656` | Sangat menghafal data latih |
| **Random Forest** | Test (15 unseen) | `0,3363` | `0,4124` | `+0,0193` | **Overfitting** (`max_depth=None`) |

#### C. Arti Metrik dalam Bahasa Sehari-hari
- **MAE = `0,3325`:** Secara rata-rata, tebakan rating dari Linear Regression hanya meleset sekitar **0,33 poin bintang** dari rating asli pengunjung pada skala 2,40–5,00.
- **RMSE = `0,4070`:** Penalti rata-rata ketika terjadi kesalahan besar adalah sekitar **0,41 poin bintang** (lebih tinggi dari MAE karena adanya beberapa kasus rating sangat rendah yang meleset jauh).
- **R² = `+0,0449`:** Kesepuluh fitur ini baru mampu menjelaskan sekitar **4,5%** alasan naik-turunnya kepuasan pengunjung; sekitar **95,5%** sisanya dipengaruhi faktor lain di luar 10 fitur tersebut (misal fasilitas, pelayanan, keindahan tempat, teks ulasan).

### 6. Analisis Kesalahan Nyata pada Data Test
- **Contoh Prediksi Sangat Akurat (`row_id=2416`, Ooty Lake — `would_recommend = No`):**
  - Rating asli: **3,30** | Prediksi LR: **3,29** (error hanya **-0,01**) | Prediksi RF: **3,23** (error **-0,07**).
  - *Makna:* Ketika pengunjung memilih `would_recommend = No`, model langsung memisahkan mereka ke klaster prediksi bawah (~3,2–3,3) dengan sangat presisi (terlihat jelas sebagai klaster titik di kiri bawah grafik *Aktual vs Prediksi*).
- **Contoh Kesalahan Terbesar (`row_id=6042`, Pari Mahal, Srinagar — `would_recommend = Yes`, `would_revisit = Yes`):**
  - Rating asli: **2,70** | Prediksi LR: **4,41** (error **+1,71**) | Prediksi RF: **4,33** (error **+1,63**).
  - *Dugaan Penyebab:* (1) **Kontradiksi label** — pengunjung memberi rating sangat rendah tetapi tetap mengisi `Yes` pada rekomendasi; (2) **Ketimpangan distribusi target** — rating < 3,0 sangat langka (< 1%) sehingga model menarik tebakan ke rata-rata tinggi (~4,4); (3) **Hilangnya faktor non-numerik** — alasan kekecewaan pengunjung ada di `review_text` yang tidak dimodelkan.

### 7. Kesimpulan, Keterbatasan & Rekomendasi
- **Model Terbaik:** **Linear Regression** (bukan hanya karena MAE terendah `0,3325`, tetapi juga karena konsistensi Train–Test, bebas overfitting, dan koefisien mudah diinterpretasi dengan `would_recommend` paling dominan `+0,0952`).
- **Status Target Business Understanding:** **Tercapai Sebagian** — secara metodologi berhasil membangun pipeline bebas kebocoran split dan memilih model terbaik, namun secara daya prediksi (`R² = 4,5%`) belum cukup kuat untuk sistem prediksi presisi tinggi.
- **Keterbatasan Utama:** Distribusi target miring/menumpuk di 4,1–4,7; tidak memakai fitur kategori (`category`, `season`, `travel_type`) dan teks ulasan (`review_text`); risiko *post-visit leakage* pada `would_revisit`/`would_recommend`; belum ada tuning `max_depth`/`min_samples_leaf` pada Random Forest.
- **Rekomendasi Lanjutan:** Lakukan *hyperparameter tuning* (`max_depth`, `min_samples_leaf` pada RF atau Ridge/Lasso), tambah *encoding* kategori & ekstraksi teks (NLP), serta bedakan tegas skenario pra-kunjungan vs paska-kunjungan.

---

## Bagian 2 — Glosarium Istilah-Istilah yang Digunakan dalam Proyek

Daftar istilah ini dikelompokkan berdasarkan tahapan Data Science agar mudah diingat saat sesi tanya jawab.

### A. Konsep Dasar & Data
| Istilah | Arti Sederhana | Penerapan di Proyek Ini |
|---|---|---|
| **Business Understanding** | Tahap pertama Data Science untuk merumuskan masalah bisnis, tujuan, target, metrik sukses, dan batasan proyek sebelum ngoding. | Menetapkan target `user_rating`, memilih regresi, dan menetapkan metrik MAE, RMSE, R². |
| **Supervised Learning** | Metode Machine Learning yang belajar dari data yang sudah memiliki "kunci jawaban" (label/target). | Model belajar memprediksi `user_rating` dari 10 kolom fitur. |
| **Regresi (*Regression*)** | Tugas *supervised learning* ketika target yang diprediksi berupa **angka kontinu** (bukan kategori kelas). | Memprediksi `user_rating` yang bernilai desimal kontinu antara 2,40 hingga 5,00. |
| **Target (`y`) / Variabel Dependen** | Nilai atau kolom yang ingin kita prediksi. | Kolom `user_rating`. |
| **Fitur (`X`) / Prediktor / Variabel Independen** | Kolom-kolom masukan yang dipakai model untuk menebak nilai target. | 10 fitur terpilih (`temperature_c`, `humidity_percent`, `rainfall_mm`, `weather_suitability_score`, `crowd_numeric`, `visit_month`, `visit_year`, `entry_fee_inr`, `would_revisit`, `would_recommend`). |
| **EDA (*Exploratory Data Analysis*)** | Proses menjelajahi data lewat statistik deskriptif dan grafik untuk memahami pola, sebaran, missing value, dan korelasi. | Histogram `user_rating`, distribusi 14 variabel numerik, dan heatmap korelasi. |
| **Missing Value (`NaN`)** | Data yang kosong/tidak tercatat pada suatu sel tabel. | 256 kosong pada `user_rating` (dihapus); nilai kosong pada fitur (diimputasi median). |
| **Skewed Distribution (*Negatively Skewed*)** | Sebaran data yang tidak simetris/miring. *Negatively skewed* (miring ke kiri) berarti ekor panjang ada di nilai kecil dan mayoritas data menumpuk di nilai besar. | `user_rating` menumpuk di 4,10–4,70 dengan ekor panjang ke kiri hingga 2,40. |
| **Outlier** | Nilai ekstrem yang jauh berbeda dari mayoritas data lainnya. | Rating sangat rendah seperti 2,40–2,70 atau biaya tiket 500 INR; tidak asal dibuang karena masih wajar secara konteks. |
| **Korelasi (*Pearson Correlation*)** | Ukuran kekuatan & arah hubungan **garis lurus** antara dua variabel numerik, bernilai `-1` sampai `+1` (`0` = tidak ada hubungan linear). | Korelasi tertinggi dengan `user_rating` adalah `would_recommend` (`+0,234`), sedangkan `would_revisit` hanya `+0,001`. |

### B. Preprocessing, Pemisahan Data & Kebocoran Data
| Istilah | Arti Sederhana | Penerapan di Proyek Ini |
|---|---|---|
| **Data Cleaning** | Membersihkan data dari baris tidak valid (target kosong, duplikat) agar siap dilatih. | Menghapus 256 baris tanpa `user_rating` dan cek duplikasi (0 duplikat) → 12.744 baris bersih. |
| **Binary Encoding** | Mengubah kolom kategori yang hanya punya dua nilai (Ya/Tidak) menjadi angka `1` dan `0`. | `would_revisit` dan `would_recommend` di-map `{"Yes": 1.0, "No": 0.0}` di Cell 24. |
| **Data Leakage (Kebocoran Data)** | Kondisi ketika informasi dari data uji atau informasi masa depan (pasca-kejadian) tidak sengaja masuk ke pelatihan model, membuat akurasi terlihat tinggi secara semu. | Dicegah dengan: (1) `GroupShuffleSplit`, (2) `fit` imputer & scaler hanya di `X_train`, (3) membuang `sentiment_score` & `final_recommendation_score`, serta memberi catatan kritis *post-visit leakage* pada `would_recommend`. |
| **Post-Visit Leakage** | Jenis *data leakage* khusus ketika fitur yang dipakai baru tersedia **setelah** kejadian/kunjungan selesai, padahal target ingin diprediksi sebelum kejadian. | `would_revisit` & `would_recommend` baru diisi wisatawan setelah berkunjung. |
| **Train Set & Test Set** | Pembagian data menjadi data untuk melatih model (*train*) dan data terpisah yang "disembunyikan" untuk menguji kemampuan model (*test*). | 80% Train (10.186 baris / 59 destinasi) dan 20% Test (2.558 baris / 15 destinasi). |
| **`GroupShuffleSplit`** | Metode pembagian train–test berbasis kelompok (*group*), sehingga semua baris milik satu kelompok yang sama tidak akan terpecah ke train dan test sekaligus. | Grup = `place_id`. Menjamin 0 irisan destinasi antara train dan test. |
| **Unseen Places** | Destinasi wisata pada data uji yang sama sekali belum pernah dilihat model selama proses pelatihan. | 15 destinasi unik pada `X_test` (seperti Pari Mahal, Ooty Lake, Emerald Lake, Red Fort, Qutub Minar, dll.). |
| **Imputasi Median (`SimpleImputer`)** | Mengisi data kosong pada fitur dengan nilai tengah (*median*) dari fitur tersebut. Dipilih median karena lebih tahan terhadap *skewed data* dibanding rata-rata (*mean*). | `SimpleImputer(strategy="median")` di-`fit_transform` pada `X_train`, lalu `transform` pada `X_test`. |
| **Standardisasi / Z-Score (`StandardScaler`)** | Menyamakan skala fitur numerik dengan rumus $z = \frac{x - \mu}{\sigma}$ sehingga tiap fitur memiliki rata-rata `0` dan standar deviasi `1`. | Digunakan khusus untuk `LinearRegression` agar fitur ratusan (tiket 0–500) tidak mendominasi fitur desimal (skor cuaca 0,1–1,0). |
| **Pipeline** | Rangkaian langkah pemrosesan data dan pemodelan yang terurut dan konsisten dari `X_train` ke `X_test`. | Alur: Cleaning → Encoding → GroupShuffleSplit → SimpleImputer → StandardScaler (LR) → Fit Model. |

### C. Modelling & Parameter
| Istilah | Arti Sederhana | Penerapan di Proyek Ini |
|---|---|---|
| **Linear Regression (OLS — *Ordinary Least Squares*)** | Algoritma regresi klasik yang mencari satu garis/bidang lurus terbaik untuk meminimalkan jumlah kuadrat kesalahan prediksi. Bersifat analitik deterministik (hasil selalu sama). | Model 1; menghasilkan prediksi paling stabil dan menjadi model terbaik (`MAE 0,3325`). |
| **Koefisien Terstandardisasi (*Standardized Coefficient*)** | Bobot tiap fitur pada Linear Regression setelah data di-`StandardScaler`, sehingga besar kecilnya bisa dibandingkan langsung antar fitur. | `would_recommend` memiliki koefisien terbesar (`+0,0952`), diikuti `crowd_numeric` (`+0,0221`). |
| **Decision Tree** | Model berbasis aturan cabang "jika–maka" (*if–else*) yang membagi data berdasarkan ambang batas nilai fitur. | Komponen penyusun utama di dalam Random Forest. |
| **Random Forest Regressor (Ensemble / Bagging)** | Gabungan (*ensemble*) banyak *decision tree* yang masing-masing dilatih pada sampel acak (*bootstrap*) dari data latih, lalu hasil prediksinya dirata-ratakan (*bagging*) untuk mengurangi varians satu pohon. | Model 2 dengan `n_estimators=200`. |
| **Hyperparameter** | Pengaturan arsitektur model yang ditentukan sebelum proses training (bukan dipelajari otomatis dari data). | Contoh: `n_estimators=200` (jumlah pohon), `max_depth=None` (kedalaman pohon bebas), `min_samples_leaf=1`. |
| **`n_estimators`** | Jumlah pohon keputusan yang dibangun di dalam Random Forest. | Diubah dari `100` (dokumentasi awal) menjadi `200` di notebook agar estimasi rata-rata pohon lebih stabil. |
| **`max_depth`** | Batas maksimal kedalaman (tingkat percabangan) tiap pohon keputusan. Jika `None`, pohon tumbuh penuh sampai daun sangat spesifik sehingga rawan overfitting. | Masih `None` di notebook; direkomendasikan dibatasi (mis. 4–8) pada tahap tuning lanjutan. |
| **`n_jobs=-1`** | Pengaturan komputasi paralel di `scikit-learn` agar pelatihan menggunakan seluruh core CPU yang tersedia (lebih cepat). | Dipakai pada `RandomForestRegressor(..., n_jobs=-1)`. |
| **Reproducibility & `random_state`** | Kemampuan eksperimen menghasilkan angka yang persis sama saat dijalankan ulang. `random_state` adalah angka benih (*seed*) untuk mengunci generator acak. | `random_state=42` dikunci di `GroupShuffleSplit` dan `RandomForestRegressor`. |
| **Feature Importance** | Skor persentase seberapa sering/besar suatu fitur berkontribusi mengurangi error saat memecah cabang pohon di Random Forest. | Di versi asli: `latitude`+`longitude` = 41,9% (penyebab overfitting lokasi). Di versi baru: `temperature_c` (19,4%), `rainfall_mm` (16,7%), `weather_suitability` (16,3%), `humidity` (15,7%), `would_recommend` (5,2%). |

### D. Evaluasi, Generalisasi & Pengembangan Lanjutan
| Istilah | Arti Sederhana | Penerapan di Proyek Ini |
|---|---|---|
| **Baseline (Mean Predictor)** | Model acuan paling bodoh/sederhana yang selalu menebak rata-rata target data latih (`y_train.mean()`). Model ML yang baik **wajib** mengalahkan baseline. | Baseline di data test: `MAE 0,3398`, `RMSE 0,4176`, `R² -0,0059`. Di notebook salinan, baik LR maupun RF berhasil mengalahkan baseline. |
| **MAE (*Mean Absolute Error*)** | Rata-rata nilai mutlak selisih antara rating asli dan prediksi: $\text{MAE} = \frac{1}{n}\sum \|y_i - \hat{y}_i\|$. Makin kecil makin baik. | LR = `0,3325` poin rating (terbaik), RF = `0,3363`. |
| **RMSE (*Root Mean Squared Error*)** | Akar dari rata-rata kuadrat kesalahan: $\text{RMSE} = \sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$. Lebih sensitif menghukum kesalahan prediksi yang sangat besar dibanding MAE. | LR = `0,4070`, RF = `0,4124`. |
| **R² Score (Koefisien Determinasi)** | Mengukur seberapa besar proporsi variasi target yang mampu dijelaskan model dibandingkan tebakan rata-rata. `1,0` = sempurna, `0,0` = setara tebakan rata-rata, **negatif** = lebih buruk dari tebakan rata-rata. | LR = `+0,0449` (~4,5% variasi dijelaskan), RF = `+0,0193` (~1,9%). |
| **Residual** | Selisih antara nilai asli dan nilai prediksi untuk satu data ($e_i = y_{\text{test}} - \hat{y}$). Residual negatif berarti model menebak **terlalu tinggi** (*over-predict*). | Histogram residual (Cell 41) berpusat di `0`, dengan ekor kiri negatif saat rating asli rendah (< 3,0) ditebak terlalu tinggi. |
| **Generalisasi (*Generalization*)** | Kemampuan model bekerja dengan baik pada data baru yang belum pernah dilihat saat latihan. | Diukur dari performa pada 15 destinasi *unseen* di `X_test`. |
| **Overfitting** | Kondisi ketika model terlalu menghafal detail/noise data latih sehingga skor di data train sangat tinggi, tetapi anjlok di data test. | Terjadi pada Random Forest (`Train R² = 0,8656` anjlok ke `Test R² = 0,0193`, MAE naik dari `0,1257` ke `0,3363`). |
| **Bias–Variance Trade-off** | Keseimbangan antara kesederhanaan model (*bias* tinggi tapi *variance* rendah, seperti Linear Regression) vs fleksibilitas tinggi (*bias* rendah tapi *variance* tinggi/mudah overfitting, seperti Random Forest tanpa batas kedalaman). | Pada data ini, model *low variance* (Linear Regression) menang dalam generalisasi. |
| **Hyperparameter Tuning / GridSearchCV** | Pencarian sistematis berbagai kombinasi parameter (mis. `max_depth = [3, 5, 8, 10]`) dengan validasi silang untuk menemukan setelan paling optimal. | Rekomendasi pengembangan lanjutan untuk menekan overfitting Random Forest. |
| **Regularisasi (Ridge / Lasso)** | Varian Linear Regression yang menambahkan penalti pada besar koefisien agar model lebih stabil dan tidak sensitif terhadap fitur yang tidak relevan. | Rekomendasi pengembangan lanjutan untuk model linear. |
| **One-Hot Encoding & NLP** | *One-Hot Encoding* mengubah kolom kategori teks (`category`, `season`) menjadi beberapa kolom biner `0/1`; *NLP (Natural Language Processing)* mengekstrak makna dari teks ulasan bebas (`review_text`). | Rekomendasi pengayaan fitur di luar batasan awal praktikum agar R² bisa meningkat lebih jauh. |
