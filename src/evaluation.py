"""Evaluasi model lokal dari training.py tanpa melatih ulang."""
from pathlib import Path
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

root = Path(__file__).resolve().parent.parent
out = root / "results"
df = pd.read_csv(root / "data" / "caloriepredict_clean.csv")
train = df.loc[df.Split == "train"]
test = df.loc[df.Split == "test"].copy()
# Hanya buka pickle yang dibuat sendiri oleh training.py.
with (out / "best_model.pkl").open("rb") as f:
    model = pickle.load(f)
cols = list(model.feature_names_in_)
if len(train) != 12000 or len(test) != 3000 or len(cols) != 7:
    raise ValueError("Periksa pembagian dataset dan model A.")
if not train.merge(test, on=cols).empty:
    raise ValueError("Ada profil identik di data latih dan uji.")
y = test["Calories"]
pred = model.predict(test[cols])
baseline = [train.Calories.mean()] * len(test)
rows = []
for name, p in [("Model A", pred), ("Rata-rata latih", baseline)]:
    rows.append([name, mean_absolute_error(y,p), root_mean_squared_error(y,p), r2_score(y,p)])
scores = pd.DataFrame(rows, columns=["Metode","MAE","RMSE","R2"])
print(scores.round(4).to_string(index=False))
scores.to_csv(out / "test_metrics.csv", index=False)

# Pertahankan keluaran mentah agar kesalahan model tetap terukur.
test["Prediksi"] = pred
test["Residual"] = y - pred
test["Error_absolut"] = test.Residual.abs()
test.to_csv(out / "test_predictions.csv", index=False)
neg = test[test.Prediksi < 0]
print("Jumlah data uji:", len(test))
print("Prediksi negatif:", len(neg), "| Minimum:", round(pred.min(),2))
if len(neg):
    print("Durasi dengan prediksi negatif (menit):", neg.Duration.min(), "-", neg.Duration.max())

fig, (a,b) = plt.subplots(1,2,figsize=(11,5),layout="constrained")
a.scatter(y,pred,s=9,alpha=.28,color="#087e78")
lo, hi = min(pred.min(), y.min()), max(pred.max(),y.max())
a.plot([lo,hi],[lo,hi],"--",color="#ba432c",label="Prediksi sempurna")
a.legend()
a.set(title="Aktual dan prediksi", xlabel="Aktual (kcal)",ylabel="Prediksi (kcal)")
b.scatter(pred,test.Residual,s=9,alpha=.28,color="#265890")
b.axhline(0,ls="--",color="#ba432c")
b.set(title="Residual",xlabel="Prediksi (kcal)",ylabel="Aktual − prediksi (kcal)")
fig.suptitle("CaloriePredict | Model A pada 3.000 data uji")
fig.savefig(out / "test_diagnostics.png",dpi=200)
plt.close(fig)
print("Hasil tersimpan di",out)

pd.DataFrame([dict(total=len(test),negative=len(neg))]).to_csv(out/"counts.csv",index=False)
