import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# =====================================
# LOAD DATA
# =====================================

df = pd.read_csv("Stock Price Data.csv")

# =====================================
# FILTER ONLY TCS
# =====================================

df = df[df["Symbol"] == "TCS"]

# =====================================
# DATE CONVERSION
# =====================================

df["Date"] = pd.to_datetime(
    df["Date"],
    format="%d-%b-%y"
)

# =====================================
# SORT DATA
# =====================================

df = df.sort_values("Date")

# =====================================
# RESET INDEX
# =====================================

df = df.reset_index(drop=True)

# =====================================
# CREATE DAY NUMBER
# =====================================

df["Days"] = (
    df["Date"] - df["Date"].min()
).dt.days

# =====================================
# FEATURES
# =====================================

X = df[
    [
        "Days",
        "Prev Close",
        "Open Price",
        "High Price",
        "Low Price",
        "Total Traded Quantity"
    ]
]

# =====================================
# TARGET
# =====================================

y = df["Close Price"]

# =====================================
# TRAIN TEST SPLIT
# =====================================

split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# =====================================
# MODEL
# =====================================

model = LinearRegression()

model.fit(
    X_train,
    y_train
)

print("\nModel Training Completed")

# =====================================
# PREDICTION
# =====================================

predictions = model.predict(X_test)

# =====================================
# EVALUATION
# =====================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

print("\n========== RESULTS ==========")
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R² Score:", round(r2, 4))

# =====================================
# GRAPH 1
# HISTORICAL TREND
# =====================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Close Price"],
    linewidth=2
)

plt.title(
    "TCS Historical Stock Price Trend"
)

plt.xlabel("Date")
plt.ylabel("Close Price")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/Historical_Trend.png",
    dpi=300
)

plt.show()

# =====================================
# GRAPH 2
# ACTUAL VS PREDICTED
# =====================================

plt.figure(figsize=(8, 8))

plt.scatter(
    y_test,
    predictions,
    alpha=0.7
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linewidth=2
)

plt.title(
    "Actual vs Predicted Close Price"
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/Actual_vs_Predicted.png",
    dpi=300
)

plt.show()

# =====================================
# GRAPH 3
# ERROR DISTRIBUTION
# =====================================

errors = y_test - predictions

plt.figure(figsize=(10, 6))

plt.hist(
    errors,
    bins=20
)

plt.title(
    "Prediction Error Distribution"
)

plt.xlabel("Prediction Error")
plt.ylabel("Frequency")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/Error_Distribution.png",
    dpi=300
)

plt.show()

# =====================================
# NEXT DAY FORECAST
# =====================================

future = X.iloc[-1:].copy()

future["Days"] += 1

next_day_prediction = model.predict(
    future
)

print(
    "\nPredicted Next Day Close Price:",
    round(next_day_prediction[0], 2)
)




