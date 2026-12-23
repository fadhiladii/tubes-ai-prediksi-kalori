from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

root = Path(__file__).resolve().parents[1]
out = root / "results"
out.mkdir(exist_ok=True)
df = pd.read_csv(root/"data/caloriepredict_clean.csv")
d = df.loc[df.Split == "train"].drop(columns=["User_ID","Split"])
d.describe().T.to_csv(out/"descriptive_statistics.csv")
corr = d.corr()
corr.to_csv(out/"correlation_matrix.csv")
r = corr.Calories.drop("Calories").sort_values(key=abs)
r.to_csv(out/"feature_correlation.csv")
sns.set_theme(style="whitegrid")

def save(name):
    plt.tight_layout()
    plt.savefig(out/(name+".png"),dpi=175,bbox_inches="tight")
    plt.close()

plt.figure(figsize=(11,8))
sns.heatmap(corr,annot=True,fmt=".3f",vmin=-1,vmax=1,cmap="coolwarm")
plt.title("Korelasi Pearson pada data latih")
save("heatmap")
fig, ax = plt.subplots(figsize=(10,5))
ax.bar_label(ax.barh(r.index,r.values,color="#14847b"),fmt="%.3f",padding=4)
ax.set(xlim=(-1.15,1.15),title="Korelasi fitur dengan kalori")
save("feature_correlation")

fig, axes = plt.subplots(2,4,figsize=(16,8))
for ax,c in zip(axes.flat,d):
    ax.hist(d[c],bins=2 if c=="Gender" else 30,color="#267cba")
    ax.set_title(c)
    if c=="Gender":
        ax.set_xticks([0,1],["Perempuan","Laki-laki"])
save("histogram")
fig, axes = plt.subplots(2,3,figsize=(15,8))
for ax,c in zip(axes.flat,d.drop(columns=["Gender","Calories"])):
    ax.scatter(d[c],d.Calories,s=4,alpha=.2)
    ax.set(xlabel=c,ylabel="Kalori (kcal)")
save("scatter_plot")
fig, axes = plt.subplots(2,4,figsize=(16,8))
for ax,c in zip(axes.flat,d.drop(columns="Gender")):
    ax.boxplot(d[c])
    ax.set_title(c)
    ax.set_xticks([])
ax = axes[1,3]
ax.boxplot([d.loc[d.Gender==g,"Calories"] for g in [0,1]])
ax.set_xticks([1,2],["Perempuan","Laki-laki"])
ax.set_title("Kalori berdasarkan gender")
save("boxplot")
