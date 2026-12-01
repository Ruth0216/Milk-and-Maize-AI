import os
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

MILK_FILE = "milk_records.csv"

if not os.path.exists(MILK_FILE):
  milk = pd.DataFrame(columns=["Farmer ID", "Date", "Litres"])
else:
  milk = pd.read_csv(MILK_FILE)

milk = milk[milk["Date"] != "Date"]
milk["Date"] = pd.to_datetime(milk["Date"], format="mixed", errors="coerce")
milk["Litres"] = pd.to_numeric(milk["Litres"], errors="coerce")
milk = milk.dropna(subset=["Farmer ID", "Date", "Litres"])

# Check how many usable rows exist after shifting 2 days per farmer
test_shift = milk.sort_values(["Farmer ID", "Date"]).copy()
test_shift["Previous_Day"] = test_shift.groupby("Farmer ID")["Litres"].shift(1)
test_shift["Two_Days_Before"] = test_shift.groupby("Farmer ID")["Litres"].shift(
    2
)

if len(test_shift.dropna()) < 4:
  print(
      "Adding 10 sample milk records to milk_records.csv for"
      " demonstration..."
  )
  sample_records = pd.DataFrame([
      {"Farmer ID": "F001", "Date": "2026-11-20", "Litres": 12.0},
      {"Farmer ID": "F001", "Date": "2026-11-21", "Litres": 12.5},
      {"Farmer ID": "F001", "Date": "2026-11-22", "Litres": 13.0},
      {"Farmer ID": "F001", "Date": "2026-11-23", "Litres": 12.8},
      {"Farmer ID": "F001", "Date": "2026-11-24", "Litres": 13.5},
      {"Farmer ID": "F001", "Date": "2026-11-25", "Litres": 14.0},
      {"Farmer ID": "F001", "Date": "2026-11-26", "Litres": 13.8},
      {"Farmer ID": "F001", "Date": "2026-11-27", "Litres": 14.2},
      {"Farmer ID": "F001", "Date": "2026-11-28", "Litres": 14.5},
      {"Farmer ID": "F001", "Date": "2026-11-29", "Litres": 15.0},
  ])
  sample_records["Date"] = pd.to_datetime(sample_records["Date"])
  milk = pd.concat([milk, sample_records], ignore_index=True)

  save_df = milk.copy()
  save_df["Date"] = save_df["Date"].dt.strftime("%Y-%m-%d")
  save_df.to_csv(MILK_FILE, index=False)

milk = milk.sort_values(["Farmer ID", "Date"])
milk["Previous_Day"] = milk.groupby("Farmer ID")["Litres"].shift(1)
milk["Two_Days_Before"] = milk.groupby("Farmer ID")["Litres"].shift(2)

data = milk.dropna().copy()
X = data[["Previous_Day", "Two_Days_Before"]]
y = data["Litres"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)

print("Milk Prediction Model Trained!")
print("Mean Absolute Error:", round(mae, 2), "litres")

joblib.dump(model, "milk_model.pkl")
print("Model saved successfully!")
