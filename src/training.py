"""CaloriePredict: bandingkan tiga regresi dengan fold yang sama."""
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
fitur = {
    "A": ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"],
    "B": ["Duration", "Heart_Rate", "Body_Temp"],
    "C": ["Duration"]
}
# Profil identik harus selalu masuk fold yang sama.
groups = train.groupby(fitur["A"]).ngroup()
folds = list(GroupKFold(n_splits=5).split(train, y, groups))
for i, j in folds:
    assert set(groups.iloc[i]).isdisjoint(groups.iloc[j])
print("Data training:", len(train), "| Profil unik:", groups.nunique())
scores = {"MAE": "neg_mean_absolute_error",
          "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
rows = []
for name, cols in fitur.items():
    cv = cross_validate(LinearRegression(), train[cols], y,
                        scoring=scores, cv=folds, error_score="raise")
    for k in range(len(folds)):
        rows.append(dict(Model=name, Fold=k+1, MAE=-cv["test_MAE"][k],
                         RMSE=-cv["test_RMSE"][k], R2=cv["test_R2"][k]))

detail = pd.DataFrame(rows)
detail.to_csv(out / "cv_folds.csv", index=False)
avg = detail.groupby("Model")[list(scores)].mean()
avg.to_csv(out / "cv_summary.csv")
print("Rata-rata 5 fold:")
print(avg.round(4).to_string())
# Pilih berdasarkan MAE sebelum membuka hasil data uji.
best = avg["MAE"].idxmin()
print("Model pilihan:", best)
for name, cols in fitur.items():
    model = LinearRegression().fit(train[cols], y)
    eq = f"{model.intercept_:.6f}" + "".join(
        f" {w:+.6f}*{x}" for x, w in zip(cols, model.coef_))
    print(f"Model {name}: Calories = {eq}")
    if name == best:
        with (out / "best_model.pkl").open("wb") as f:
            pickle.dump(model, f)
        export = dict(intercept=float(model.intercept_), weights=dict(zip(cols,model.coef_.tolist())))
        (out/"model.json").write_text(json.dumps(export,indent=2),encoding="utf-8")

fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
for ax, metric in zip(axes, scores):
    bars = ax.bar(avg.index, avg[metric], color=[
        "#087E78" if n == best else "#93A9C4" for n in avg.index])
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set_ylim(0, max(avg[metric].max()*1.2, 0.01))
    ax.set_title("R²" if metric == "R2" else metric + " (kcal)")
    ax.set_xlabel("Model")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("CaloriePredict | Rata-rata validasi 5 fold", fontsize=15)
fig.savefig(out / "model_comparison.png", dpi=200)
plt.close(fig)
print("Hasil tersimpan di", out)

ref = train.groupby("Duration").Calories.agg(["size","median"])
ref["q1"] = train.groupby("Duration").Calories.quantile(.25)
ref["q3"] = train.groupby("Duration").Calories.quantile(.75)
ref.to_csv(out/"duration.csv")
