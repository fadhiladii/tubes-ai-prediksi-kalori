"""Jalankan dengan Python dan pandas. Simpan kedua CSV asli di folder data."""
from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent.parent / "data"
a = pd.read_csv(folder / 'exercise.csv')
b = pd.read_csv(folder / 'calories.csv')
df = a.merge(b, on='User_ID', how='outer', validate='one_to_one', indicator=True)
if not df['_merge'].eq('both').all() or df.isna().any().any():
    raise ValueError('Periksa ID tanpa pasangan atau data kosong.')
df = df.drop(columns='_merge')
df['Gender'] = df['Gender'].str.strip().str.lower().map({'female': 0, 'male': 1})
if df.Gender.isna().any():
    raise ValueError('Kategori Gender tidak dikenal.')
fitur = ['Gender','Age','Height','Weight','Duration','Heart_Rate','Body_Temp']
angka = fitur[1:] + ['Calories']
df[angka] = df[angka].apply(pd.to_numeric, errors='raise')
if (df[angka] <= 0).any().any() or df[angka].isin([float('inf')]).any().any():
    raise ValueError('Periksa nilai numerik.')
print('Baris dengan fitur sama:')
print(df[df.duplicated(fitur, keep=False)].to_string(index=False))
# Tandai pencilan untuk ditinjau, tanpa menghapusnya.
q1, q3 = df[angka].quantile(.25), df[angka].quantile(.75)
batas = 1.5 * (q3 - q1)
print('Jumlah pencilan per kolom menurut IQR:')
print(((df[angka] < q1-batas) | (df[angka] > q3+batas)).sum())
# Acak kelompok fitur, sehingga profil identik selalu satu bagian.
grup = df.groupby(fitur).ngroup()
acak = grup.drop_duplicates().sample(frac=1, random_state=43)
uji = grup.isin(acak.iloc[:round(len(acak)*.2)])
df['Split'] = 'train'
df.loc[uji, 'Split'] = 'test'
assert set(grup[uji]).isdisjoint(grup[~uji])
print(df.Split.value_counts())
df.to_csv(folder / 'caloriepredict_clean.csv', index=False)
