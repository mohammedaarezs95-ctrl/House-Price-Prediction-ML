"""
House Price Prediction - model training and evaluation
Dataset: California Housing (20,640 records; 8 numeric features).
Run: python train_model.py
First run downloads the dataset using scikit-learn.
"""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# 1. Load data
housing = fetch_california_housing(as_frame=True)
df = housing.frame.copy()
df = df.drop_duplicates()

features = list(housing.feature_names)
target = "MedHouseVal"
X = df[features]
y = df[target]

# 2. Basic data checks and preprocessing
# The official dataset documentation reports no missing values. The imputer is
# included as a robust preprocessing step if the data source changes.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

# 3. Train and predict
model.fit(X_train, y_train)
pred = model.predict(X_test)

# 4. Evaluate (target units are $100,000)
mae = mean_absolute_error(y_test, pred)
mse = mean_squared_error(y_test, pred)
rmse = mean_squared_error(y_test, pred) ** 0.5
r2 = r2_score(y_test, pred)

joblib.dump(model, ROOT / "house_price_model.joblib")
metrics = {
    "dataset": "California Housing",
    "rows_after_duplicate_removal": int(len(df)),
    "features": features,
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "MAE_target_units_100k_USD": float(mae),
    "MSE_target_units_squared": float(mse),
    "RMSE_target_units_100k_USD": float(rmse),
    "R2": float(r2),
    "note": "Target values are in units of $100,000. Multiply predictions and MAE/RMSE by 100,000 for USD."
}
with open(OUT / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# 5. EDA charts
df[features + [target]].hist(figsize=(13, 10), bins=30)
plt.tight_layout()
plt.savefig(OUT / "feature_distributions.png", dpi=150)
plt.close()

plt.figure(figsize=(9, 7))
corr = df[features + [target]].corr(numeric_only=True)
plt.imshow(corr, aspect="auto")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr.columns)), corr.columns)
plt.colorbar(label="Correlation")
plt.title("California Housing: Correlation Matrix")
plt.tight_layout()
plt.savefig(OUT / "correlation_matrix.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 6))
plt.scatter(y_test, pred, alpha=0.25)
low = min(float(y_test.min()), float(pred.min()))
high = max(float(y_test.max()), float(pred.max()))
plt.plot([low, high], [low, high])
plt.xlabel("Actual median house value (units of $100,000)")
plt.ylabel("Predicted median house value (units of $100,000)")
plt.title("Actual vs Predicted Values")
plt.tight_layout()
plt.savefig(OUT / "actual_vs_predicted.png", dpi=150)
plt.close()

print("Training completed.")
print(json.dumps(metrics, indent=2))
print(f"Saved model: {ROOT / 'house_price_model.joblib'}")
