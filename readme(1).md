# Prediksi Rating Pengunjung Destinasi Wisata di India Menggunakan Machine Learning

> **Projek Akhir Praktikum Data Science 2026/2027**  
> **Kelompok 20 — Kelas IF-B (Info-Plesiran)**

---

## 👥 Anggota Kelompok

| No | Nama Lengkap | NIM |
|:--:|:---|:---:|
| 1 | **Fauzan Rifqi Wibowo** | 123240177 |
| 2 | **Muammar Haqqi Wahyatma** | 123240204 |
| 3 | **Rizqy Wildan Azka** | 123240219 |
| 4 | **Kevin Diaz Varel** | 123240220 |

---

## 📌 Ringkasan Eksekutif

Proyek ini bertujuan untuk membangun dan membandingkan model prediktif berbasis **Machine Learning (Regresi)** guna memprediksi kepuasan atau penilaian pengunjung (`user_rating`) terhadap berbagai destinasi wisata di India. Model dibangun menggunakan variabel-variabel numerik objektif (cuaca, waktu kunjungan, koordinat geografis, kepadatan, dan biaya masuk) dengan menerapkan prinsip pencegahan kebocoran data (*data leakage*) yang ketat.

Evaluasi dilakukan menggunakan skema pemisahan berbasis destinasi (`GroupShuffleSplit`), memastikan model diuji pada destinasi yang belum pernah dilihat (*unseen places*) pada saat pelatihan, sehingga kemampuan generalisasi model dapat dinilai secara objektif dan realistis.

---

## 🎯 Business Understanding

### 1. Latar Belakang & Pernyataan Masalah
Industri pariwisata memiliki dinamika kunjungan yang sangat dipengaruhi oleh faktor lingkungan fisik (suhu, kelembapan, curah hujan), waktu (musim, bulan, tahun kunjungan), tingkat keramaian (*crowd level*), serta biaya destinasi. Pengelola destinasi wisata maupun pengambil kebijakan membutuhkan pemahaman berbasis data untuk mengetahui bagaimana faktor-faktor kunjungan tersebut berhubungan dengan kepuasan pengunjung (`user_rating`).

### 2. Rumusan Masalah
1. Bagaimana karakteristik, distribusi, dan kualitas data kunjungan wisata pada dataset?
2. Bagaimana pola sebaran nilai rating pengunjung (`user_rating`)?
3. Seberapa baik fitur-fitur numerik lingkungan dan kunjungan dapat memprediksi rating pengunjung?
4. Di antara **Linear Regression** dan **Random Forest Regression**, model mana yang menghasilkan performa generalisasi terbaik berdasarkan metrik **MAE**, **RMSE**, dan **R²** pada destinasi baru?

### 3. Tujuan Proyek
- Mengidentifikasi kualitas data, menangani *missing values*, dan mencegah potensi *data leakage*.
- Menganalisis korelasi fitur prediktor terhadap variabel target.
- Mengimplementasikan pipeline machine learning dengan *median imputation* dan *standardization*.
- Menguji performa model regresi pada destinasi baru (*unseen destinations*) menggunakan `GroupShuffleSplit` (grup: `place_id`).
- Memberikan rekomendasi model terbaik serta wawasan praktis bagi stakeholder pengelola pariwisata.

### 4. Batasan & Asumsi Proyek
- **Tipe Data Target:** Numerik kontinu (`user_rating`).
- **Ruang Lingkup Fitur:** Dibatasi hanya pada variabel numerik agar selaras dengan kurikulum materi praktikum data science.
- **Pencegahan Data Leakage:** Kolom ID (`row_id`, `place_id`) serta kolom turunan pasca-kunjungan seperti teks ulasan (`review_text`), skor sentimen (`sentiment_score`, `sentiment_label`), niat kembali/rekomendasi (`would_revisit`, `would_recommend`), dan skor rekomendasi akhir (`final_recommendation_score`) **dikeluarkan** dari fitur prediktor.

---

## 📊 Dataset & Eksplorasi Data (EDA)

- **Nama Dataset:** *Indian Tourist Attraction Dataset*
- **Sumber:** [Kaggle - Indian Tourist Attraction Dataset](https://www.kaggle.com/datasets/dakshineswarm/indian-tourist-attraction-dataset)
- **Nama File:** `indian_tourist_places_dataset.csv`
- **Dimensi Data Mentah:** 13.000 baris × 34 kolom
- **Jumlah Destinasi Unik:** 74 destinasi (`place_id`)

### Ringkasan Variabel Target (`user_rating`)
- **Jumlah Data Valid:** 12.744 baris (256 baris missing/kosong dieliminasi).
- **Rentang Nilai:** Min = 2.40, Max = 5.00.
- **Nilai Rata-rata (Mean):** 4.38 (Std Dev: 0.42).
- **Kuartil:** Q1 = 4.10, Median = 4.40, Q3 = 4.70.
- *Catatan:* Distribusi target cenderung miring ke kanan (*negatively skewed* / terkonsentrasi pada rating tinggi 4.0 - 5.0), sehingga evaluasi membutuhkan model pembanding (*baseline dummy model*) agar tidak terjadi ilusi performa.

### Fitur Prediktor Terpilih (10 Fitur Numerik)
| No | Nama Kolom Fitur | Tipe Data | Deskripsi Singkat |
|:--:|:---|:---:|:---|
| 1 | `temperature_c` | Float | Suhu lingkungan saat kunjungan (°C) |
| 2 | `humidity_percent` | Float | Tingkat kelembapan udara (%) |
| 3 | `rainfall_mm` | Float | Curah hujan (mm) |
| 4 | `weather_suitability_score` | Float | Indeks kesesuaian cuaca (skala 0.0 - 1.0) |
| 5 | `crowd_numeric` | Float | Skala tingkat keramaian destinasi (1 - 3) |
| 6 | `visit_month` | Integer | Bulan saat kunjungan dilakukan (1 - 12) |
| 7 | `visit_year` | Integer | Tahun kunjungan (2019 - 2024) |
| 8 | `latitude` | Float | Titik koordinat lintang destinasi |
| 9 | `longitude` | Float | Titik koordinat bujur destinasi |
| 10 | `entry_fee_inr` | Float | Biaya tiket masuk dalam Rupee India (INR) |

---

## 🛠️ Data Preprocessing & Modeling Pipeline

1. **Pembersihan Data (Cleaning):**
   - Menghapus baris dengan nilai target `user_rating` kosong (256 baris dihapus, menyisakan 12.744 baris bersih).
   - Memastikan tidak ada duplikasi baris identik.
2. **Pemisahan Data Berdasarkan Grup (`GroupShuffleSplit`):**
   - Pemisahan dilakukan berdasarkan grup destinasi (`place_id`) dengan rasio 80% train : 20% test (`random_state=42`).
   - **Data Latih (Train Set):** 10.186 baris (59 destinasi unik).
   - **Data Uji (Test Set):** 2.558 baris (15 destinasi unik).
   - **Irisan Destinasi Train-Test: 0** (menjamin tidak ada kebocoran destinasi antara training dan testing).
3. **Pipeline Arsitektur:**
   - **Linear Regression Pipeline:**
     - `SimpleImputer(strategy='median')` dipelajari hanya dari data latih.
     - `StandardScaler()` untuk standarisasi skala fitur numerik.
     - Estimator `LinearRegression()`.
   - **Random Forest Regression Pipeline:**
     - `SimpleImputer(strategy='median')` dipelajari hanya dari data latih.
     - Estimator `RandomForestRegressor(n_estimators=100, random_state=42)`.

```mermaid
flowchart TD
    A["Raw Dataset (13.000 x 34)"] --> B["Data Cleaning: Drop Missing Target (12.744 baris)"]
    B --> C["Feature Selection (10 Fitur Numerik)"]
    C --> D["GroupShuffleSplit by place_id (80% Train / 20% Test)"]
    
    D --> E["Train Data: 10.186 baris (59 destinasi)"]
    D --> F["Test Data: 2.558 baris (15 destinasi)"]
    
    E --> G["Imputasi Median (Fit on Train)"]
    G --> H1["StandardScaler (Linear Regression)"]
    G --> H2["Pass to Estimator (Random Forest)"]
    
    H1 --> I1["Model 1: Linear Regression"]
    H2 --> I2["Model 2: Random Forest Regressor"]
    
    F --> J["Evaluasi Metrik pada Unseen Places (MAE, RMSE, R²)"]
    I1 --> J
    I2 --> J
```

---

## 📈 Hasil Evaluasi & Perbandingan Model

Evaluasi model dihitung pada data uji (*test set*) yang berisi 15 destinasi yang sama sekali tidak ada di data latih:

| Model | MAE (Mean Absolute Error) | RMSE (Root Mean Squared Error) | R² Score | Keterangan |
|:---|:---:|:---:|:---:|:---|
| **Baseline (Mean Predictor)** | 0.3398 | 0.4176 | -0.0059 | Patokan acuan dasar (rata-rata y_train) |
| **Linear Regression** | **0.3350** | **0.4112** | **+0.0246** | 🏆 **Model Terbaik** (Generalisasi lebih stabil) |
| **Random Forest Regressor** | 0.3605 | 0.4454 | -0.1443 | Mengalami overfitting pada destinasi latih |

### Analisis & Temuan Kunci:
1. **Keunggulan Linear Regression:**
   - Linear Regression menghasilkan kesalahan prediksi rata-rata terendah (**MAE = 0.3350 poin rating**) dan **RMSE = 0.4112**, serta skor $R^2$ positif (**0.0246**).
   - Mengingat skala rating berkisar dari 2.4 hingga 5.0, deviasi rata-rata ~0.33 poin menunjukkan prediksi model linear cukup mendekati nilai rating aktual.
2. **Kelemahan Random Forest pada Destinasi Baru:**
   - Random Forest memperoleh $R^2$ negatif (-0.1443) pada data uji *unseen places*. Hal ini terjadi karena algoritma *decision trees* cenderung membagi simpul berdasarkan batas nilai koordinat atau rentang cuaca spesifik dari 59 destinasi latih, sehingga saat diuji pada 15 destinasi baru dengan karakteristik geografis berbeda, pohon keputusan gagal mengekstrapolasi nilai secara akurat.
3. **Kesimpulan Model Terpilih:**
   - **Linear Regression** terpilih sebagai model yang lebih tepat dan dapat diandalkan untuk skenario generalisasi destinasi baru karena memiliki stabilitas variansi yang jauh lebih baik.

---

## 📁 Struktur Direktori Repositori

```text
kel20_IFB_Info-Plesiran/
│
├── indian_tourist_places_dataset.csv   # Dataset utama kunjungan wisata India
├── Project_Akhir.ipynb                 # Notebook lengkap (EDA, Preprocessing, Modeling, Evaluasi)
├── README.md                           # Berkas identitas awal repositori
└── readme(1).md                        # Dokumentasi komprehensif proyek akhir
```

---

## 🚀 Panduan Menjalankan Proyek

### 1. Prasyarat Lingkungan (Prerequisites)
Pastikan sistem telah terinstal **Python 3.8+** beserta pustaka berikut:
- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `jupyter` / `notebook`

Instalasi pustaka yang diperlukan dapat dijalankan via terminal:
```bash
pip install numpy pandas scikit-learn matplotlib notebook
```

### 2. Menjalankan Jupyter Notebook
1. Pastikan file `indian_tourist_places_dataset.csv` berada di direktori yang sama dengan `Project_Akhir.ipynb`.
2. Buka terminal pada folder proyek, lalu jalankan:
   ```bash
   jupyter notebook Project_Akhir.ipynb
   ```
3. Eksekusi seluruh sel secara berurutan (*Kernel -> Restart & Run All*).

---

## 💡 Rekomendasi Pengembangan Lebih Lanjut

1. **Eksplorasi Fitur Kategori & Teks:** Pada pengembangan tahap lanjut di luar batasan fitur numerik dasar, fitur kategori (`category`, `season`, `travel_type`) dapat di-encode menggunakan *One-Hot Encoding* atau *Target Encoding*, serta ulasan teks dapat diekstraksi menggunakan teknik NLP (*Natural Language Processing*).
2. **Tuning Hyperparameter:** Melakukan regularisasi pada Linear Model (Ridge/Lasso) atau membatasi kedalaman pohon (`max_depth`, `min_samples_leaf`) pada Random Forest untuk meredam kecenderungan overfitting.
3. **Penyelarasan Skala Destinasi:** Mengelompokkan destinasi berdasarkan klaster regional atau klaster tipe wisata sebelum dilakukan pemodelan.

---
*Dibuat oleh Tim Kelompok 20 — Praktikum Data Science IF-B 2026/2027*
