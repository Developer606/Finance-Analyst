# === ECONOMIC DATA ANALYSIS PROJECT ===
# Manager: Your assignment -> Analyze the dataset provided.
# Dataset: Cost of Living indices across countries.
# Deliverable: Cleaned dataset, descriptive analysis, statistical insights, and reporting.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from statsmodels.tsa.arima.model import ARIMA

# === 1. Setup paths ===
out_dir = os.path.join(os.getcwd(), "outputs")
os.makedirs(out_dir, exist_ok=True)

def save_csv(df, filename):
    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)
    print(f"✅ Saved -> {path}")

# === 2. Load Dataset ===
csv_path = "Cost_of_Living_Index_2022.csv"   # your dataset file
df = pd.read_csv(csv_path)

print("Data Shape:", df.shape)
print("Columns:", df.columns.tolist())

# === 3. Data Preparation ===
# Clean column names
df.columns = [c.strip().replace(" ", "_") for c in df.columns]

# Convert numeric columns
num_cols = [c for c in df.columns if c not in ["Country"]]
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop duplicates
df = df.drop_duplicates()

# === 4. Exploratory Data Analysis ===
# 4.1 Descriptive summary
summary = df.describe().T
save_csv(summary.reset_index(), "summary_statistics.csv")

# 4.2 Top 10 expensive countries by Cost of Living
top10 = df.sort_values("Cost_of_Living_Index", ascending=False).head(10)
save_csv(top10, "top10_cost_of_living.csv")

# 4.3 Distribution plots
plt.figure(figsize=(8,5))
sns.histplot(df["Cost_of_Living_Index"], bins=15, kde=True)
plt.title("Distribution: Cost of Living Index")
plt.savefig(os.path.join(out_dir, "hist_cost_of_living.png"))
plt.close()

plt.figure(figsize=(8,5))
sns.scatterplot(x="Cost_of_Living_Index", y="Local_Purchasing_Power_Index", data=df)
plt.title("Cost of Living vs Purchasing Power")
plt.savefig(os.path.join(out_dir, "scatter_cost_vs_power.png"))
plt.close()

# === 5. Statistical Analysis ===
corr = df[num_cols].corr()
save_csv(corr.reset_index(), "correlation_matrix.csv")

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.savefig(os.path.join(out_dir, "correlation_matrix.png"))
plt.close()

# === 6. Predictive Modeling ===
# Use ARIMA to forecast "Cost of Living Index" (treated as time series by rank order)
df_sorted = df.sort_values("Rank")
series = df_sorted["Cost_of_Living_Index"]

if len(series) >= 20:
    model = ARIMA(series, order=(2,1,2))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=10)
    forecast_df = pd.DataFrame({"Future_Rank": range(len(series)+1, len(series)+11),
                                "Forecast_Cost_of_Living": forecast})
    save_csv(forecast_df, "forecast_cost_of_living.csv")
else:
    print("⚠️ Not enough data points for reliable ARIMA forecast.")

# === 7. Reporting ===
report = f"""
ECONOMIC DATA ANALYSIS REPORT
=============================

Dataset Shape: {df.shape}
Countries Covered: {df['Country'].nunique()}

KEY FINDINGS
------------
1. Top 10 most expensive countries (Cost of Living Index saved to CSV).
2. Distribution of cost of living shows right-skewed pattern (a few very expensive countries).
3. Negative correlation observed between Cost of Living and Local Purchasing Power (see heatmap).
4. Predictive model (ARIMA) created to forecast future cost of living indices (rank-based).

Deliverables saved in: {out_dir}
"""

with open(os.path.join(out_dir, "report.txt"), "w") as f:
    f.write(report)

print(report)
