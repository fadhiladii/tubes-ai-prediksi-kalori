# CaloriePredict · TK 4804

Tugas Besar Kecerdasan Buatan, semester ganjil 2026/2027. Aplikasi Streamlit mengestimasi kalori per sesi olahraga dengan regresi linear berganda.

## Data dan metode

Sumber menurut catatan kelompok: Kaggle, fmendes-DAT263x-demos. Gunakan data/exercise.csv dan data/calories.csv. Kedua tabel digabung satu-ke-satu melalui User_ID. ID tidak masuk model. Gender dikodekan perempuan 0 dan laki-laki 1.

Dari 15.000 sesi, 12.000 untuk pelatihan dan 3.000 untuk pengujian. Profil identik berada dalam kelompok yang sama. Validasi silang GroupKFold 5 bagian membandingkan A (gender, usia, tinggi, berat, durasi, detak jantung, suhu tubuh), B (durasi, detak jantung, suhu tubuh) dan C (durasi). Model dengan MAE rata-rata terendah dipilih. Model A menang pada data ini. Lihat results/cv_summary.csv untuk hasil sesuai lingkungan pemrosesan.

## Menjalankan dari direktori utama di Windows

```powershell
py -m pip install -r requirements.txt
py -m streamlit run dashboard.py
```

Dashboard membaca hasil yang disertakan. Untuk mereproduksi analisis, jalankan secara berurutan sebelum membuka dashboard:

```powershell
py src/preprocessing.py
py src/eda.py
py src/training.py
py src/evaluation.py
```

Pelatihan menyimpan model lokal dan mengekspor koefisien ke results/model.json. Evaluasi membaca pickle lokal hasil pelatihan sendiri. Dashboard memakai JSON, statistik agregat dan grafik. File hasil prediksi per sesi dan pickle tidak perlu masuk Git. Untuk Streamlit Community Cloud pilih dashboard.py di akar repository.

## Hasil uji

MAE 8,5397 kcal, RMSE 11,6333 kcal, R² 0,9662. Prediksi konstan berdasarkan rata-rata latih memberikan MAE 54,0862 kcal. Pola residual melengkung menunjukkan keterbatasan model linear. Sebanyak 149 prediksi negatif terjadi pada sesi berdurasi 1–7 menit. Metrik memakai nilai mentah. Aplikasi menandai hasil negatif sebagai tidak valid. Gunakan untuk demonstrasi akademik.
