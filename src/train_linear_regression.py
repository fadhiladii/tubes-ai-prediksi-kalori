from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path("data")
exercise = pd.read_csv(DATA_DIR / "exercise.csv")
calories = pd.read_csv(DATA_DIR / "calories.csv")

df = pd.merge(exercise, calories, on="User_ID", how="inner").drop_duplicates()

target = "Calories"
feature_cols = [
    "Gender",
    "Duration",
    "Age",
    "Weight",
    "Height",
    "Heart_Rate",
    "Body_Temp",
]

df = df.dropna(subset=feature_cols + [target])
assert len(df) >= 100, f"Sampel kurang dari 100: {len(df)}"

X = df[feature_cols]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), ["Gender"]),
    (
        "num",
        StandardScaler(),
        ["Duration", "Age", "Weight", "Height", "Heart_Rate", "Body_Temp"],
    ),
])

model = Pipeline([
    ("prep", preprocessor),
    ("reg", LinearRegression()),
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Jumlah sampel bersih : {len(df)}")
print(f"MAE                  : {mean_absolute_error(y_test, y_pred):.2f}")
print(f"RMSE                 : {root_mean_squared_error(y_test, y_pred):.2f}")
print(f"R^2                  : {r2_score(y_test, y_pred):.4f}")
