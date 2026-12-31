"""Latih dan validasi Model A dengan tujuh fitur."""
from pathlib import Path
import pickle, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_validate

root = Path(__file__).resolve().parent.parent
out = root / "results"
out.mkdir(exist_ok=True)
df = pd.read_csv(root / "data" / "caloriepredict_clean.csv")
train = df.loc[df["Split"] == "train"].reset_index(drop=True)
y = train["Calories"]
fitur = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]
X = train[fitur]
groups = train.groupby(fitur).ngroup()
folds = list(GroupKFold(n_splits=5).split(X, y, groups))
for i, j in folds:
    assert set(groups.iloc[i]).isdisjoint(groups.iloc[j])
print("Data latih:", len(train), "| Profil unik:", groups.nunique())

scores = {"MAE": "neg_mean_absolute_error",
          "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
cv = cross_validate(LinearRegression(), X, y, scoring=scores, cv=folds, error_score="raise")
detail = pd.DataFrame({
    "Model": "A", "Fold": range(1, len(folds) + 1),
    "MAE": -cv["test_MAE"], "RMSE": -cv["test_RMSE"], "R2": cv["test_R2"]
})
detail.to_csv(out / "cv_folds.csv", index=False)
avg = detail.groupby("Model")[list(scores)].mean()
avg.to_csv(out / "cv_summary.csv")
print("Rata-rata validasi lima lipatan:")
print(avg.round(4).to_string())

# Gunakan seluruh data latih untuk menghasilkan koefisien aplikasi.
model = LinearRegression().fit(X, y)
with (out / "best_model.pkl").open("wb") as f:
    pickle.dump(model, f)
export = {"intercept": float(model.intercept_), "weights": dict(zip(fitur, model.coef_.tolist()))}
(out / "model.json").write_text(json.dumps(export, indent=2), encoding="utf-8")

fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
bars = ax.barh(detail["Fold"], detail["MAE"], color="#087E78", height=0.65)
ax.bar_label(bars, fmt="%.4f", padding=5)
ax.set_yticks(detail["Fold"], [f"Lipatan {n}" for n in detail["Fold"]])
ax.invert_yaxis()
ax.set_xlim(0, detail["MAE"].max() * 1.15)
ax.set_xlabel("MAE (kkal)")
ax.set_title("Model A | Validasi silang pada data latih")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(out / "cv_model_a.png", dpi=150)
plt.close(fig)

ref = train.groupby("Duration").Calories.agg(["size","median"])
ref["q1"] = train.groupby("Duration").Calories.quantile(.25)
ref["q3"] = train.groupby("Duration").Calories.quantile(.75)
ref.to_csv(out/"duration.csv")
