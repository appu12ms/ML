import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import os

df = pd.read_csv("FuelConsumption.csv")
print("Dataset Sample:")
print(df.head())

use_cols = [engine_col, cyl_col, cons_col, target_col]
work = df[use_cols].copy().dropna()

X = df[[ENGINESIZE,CYLINDERS, FUELCONSUMPTION_COMB,FUELCONSUMPTION_CITY,FUELCONSUMPTION_HWY]]
y = df['CO2EMISSIONS']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

regressor = LinearRegression()
regressor.fit(X_train, y_train)

print("\nCoefficients (per feature):", dict(zip(X.columns, regressor.coef_)))
print("Intercept:", regressor.intercept_)

y_pred = regressor.predict(X_test)

print("\nModel Evaluation:")
print("Mean Absolute Error:", metrics.mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", metrics.mean_squared_error(y_test, y_pred))
print("Root Mean Squared Error:", metrics.mean_squared_error(y_test, y_pred, squared=False))
print("R² Score:", metrics.r2_score(y_test, y_pred))


plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred, edgecolor="k")
plt.xlabel(f"Actual {target_col}")
plt.ylabel(f"Predicted {target_col}")
plt.title("Actual vs Predicted CO₂ Emissions")

min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--")  

plt.tight_layout()
plt.show()
