# CaloriePredict

Tugas Besar Kecerdasan Buatan, semester ganjil 2026/2027. Aplikasi Streamlit mengestimasi kalori per sesi olahraga dengan regresi linear berganda.

## Deskripsi

CaloriePredict merupakan aplikasi berbasis web untuk memprediksi jumlah kalori yang terbakar selama berolahraga menggunakan algoritma Regresi Linear Berganda. Prediksi dilakukan berdasarkan jenis kelamin, usia, tinggi badan, berat badan, durasi olahraga, detak jantung, dan suhu tubuh.

Aplikasi dikembangkan menggunakan Python dan Streamlit.

**Link aplikasi:** [CaloriePredict](https://caloriepredict-ai.streamlit.app)

## Dataset

Dataset yang digunakan berasal dari Kaggle (fmendes-DAT263x-demos), terdiri dari dua file:

- `exercise.csv` berisi data pengguna dan aktivitas olahraga.
- `calories.csv` berisi jumlah kalori yang terbakar.

Kedua dataset digabungkan berdasarkan `User_ID` dengan total 15.000 sampel. Data dibagi menjadi 80% data latih dan 20% data uji.

## Metode

Tahapan pengerjaan meliputi:

1. Pengumpulan dan preprocessing dataset.
2. Exploratory Data Analysis (EDA).
3. Pelatihan model Regresi Linear.
4. Validasi menggunakan 5-Fold Cross Validation.
5. Evaluasi menggunakan MAE, RMSE, dan R².
6. Implementasi aplikasi menggunakan Streamlit.

## Hasil Pengujian

Model A menggunakan tujuh fitur dalam satuan asli. Validasi silang GroupKFold membagi 12.000 sesi latih menjadi lima lipatan dengan menjaga profil identik dalam lipatan yang sama. Rata-rata MAE mencapai 8,2904 kkal, RMSE 11,2401 kkal dan R² 0,9674. Hasil per lipatan ada di `results/cv_folds.csv` dan `results/cv_model_a.png`.

Setelah validasi, Model A dilatih pada seluruh data latih. Dashboard memakai koefisien dari `results/model.json`. Rata-rata kalori data latih menjadi pembanding konstan untuk evaluasi akhir.

Hasil evaluasi Model A terhadap 3.000 data uji:

| Metrik | Hasil |
|---|---:|
| MAE | 8,5397 kcal |
| RMSE | 11,6333 kcal |
| R² | 0,9662 |

Model masih memiliki keterbatasan dalam memprediksi aktivitas olahraga berdurasi pendek. Sebanyak 149 data uji menghasilkan prediksi negatif yang kemudian ditandai sebagai hasil tidak valid pada aplikasi.

## Struktur Proyek

```text
├── data/
│   ├── calories.csv
│   └── exercise.csv
├── results/
├── src/
│   ├── preprocessing.py
│   ├── eda.py
│   ├── training.py
│   └── evaluation.py
├── dashboard.py
├── requirements.txt
└── README.md
```

## Cara Menjalankan Aplikasi

Clone repository:

```bash
git clone https://github.com/fadhiladii/tubes-ai-prediksi-kalori.git
cd tubes-ai-prediksi-kalori
```

Install library yang dibutuhkan:

```bash
py -m pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
py -m streamlit run dashboard.py
```

Untuk melakukan pengolahan dataset dan pelatihan model ulang, jalankan perintah berikut secara berurutan:

```bash
py src/preprocessing.py
py src/eda.py
py src/training.py
py src/evaluation.py
```
