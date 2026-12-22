# tubes-ai-prediksi-kalori

Tugas Besar Kecerdasan Buatan (Semester Ganjil 2026/2027) — Memprediksi jumlah kalori yang terbakar saat berolahraga berdasarkan durasi aktivitas, usia, berat badan, tinggi badan, detak jantung, dan suhu tubuh (serta kolom pendukung seperti jenis kelamin bila tersedia) menggunakan algoritma **Regresi Linear**.

## Sumber Dataset
- Dataset publik Kaggle dari sumber `fmendes-DAT263x-demos` (`exercise.csv` dan `calories.csv`), digabung berdasarkan `User_ID`.
- File mentah `data/*.csv` diabaikan oleh `.gitignore`; letakkan kedua file CSV secara lokal di folder `data/` sebelum menjalankan skrip.

## Struktur Proyek
- `src/audit_data.py` — audit jumlah sampel, tipe data, missing values, duplikat, dan kewajaran rentang fitur.
- `src/train_linear_regression.py` — penggabungan data, preprocessing dalam pipeline, pelatihan Regresi Linear, dan evaluasi metrik (MAE, RMSE, R²).
- `requirements.txt` — daftar dependensi Python.

## Cara Menjalankan
1. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
