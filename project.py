import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("vlsi_circuit_area_delay.csv")

#Check for number of missing values in each column
print(df.isnull().sum(), "\n")

# If there are missing we drop them
df = df.dropna()  



# Handle invalid or negative values (if any)
num_cols = ["num_gates", "num_adders", "num_multipliers", "num_registers", "logic_depth", "fan_out", "area", "delay"]
for col in num_cols:
    # we replace any negative value with zero here 
    df[col] = df[col].apply(lambda x: 0 if x < 0 else x)

X = df[["num_gates", "num_adders", "num_multipliers", "num_registers", "logic_depth", "fan_out"]]
y_area = df["area"]
y_delay = df["delay"]


X_train, X_test, y_train, y_test = train_test_split(X, y_area, test_size=0.2, random_state=42)


# linear regression for area
lr_model_area = LinearRegression()
lr_model_area.fit(X_train, y_train)
y_pred_lr_area = lr_model_area.predict(X_test)

mae_lr = mean_absolute_error(y_test, y_pred_lr_area)
r2_lr = r2_score(y_test, y_pred_lr_area)

print("Linear Regression Results for area")
print(f"MAE: {mae_lr:.2f}")
print(f"R² Score: {r2_lr:.3f}\n")


#Decision Tree Regressor

dt_model = DecisionTreeRegressor(max_depth=6, random_state=42)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

mae_dt = mean_absolute_error(y_test, y_pred_dt)
r2_dt = r2_score(y_test, y_pred_dt)

print(" Decision Tree Results for area")
print(f"MAE: {mae_dt:.2f}")
print(f"R² Score: {r2_dt:.3f}\n")


#Random Forest Regressor

rf_model = RandomForestRegressor(n_estimators=120, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print("Random Forest Results for area")
print(f"MAE: {mae_rf:.2f}")
print(f"R² Score: {r2_rf:.3f}\n")

rf = rf_model

plt.bar(X.columns, rf.feature_importances_, color='yellow')
plt.title("Feature Importance - Area Prediction")
plt.xticks(rotation=45)
plt.show()


y_pred = rf.predict(X_test)
plt.scatter(y_test, y_pred, color='orange', edgecolor='k')
plt.xlabel("Actual Area")
plt.ylabel("Predicted Area")
plt.title("Predicted vs Actual (Random Forest)")
plt.grid(True)
plt.show()



# now training and printing for delay
X_train, X_test, y_train, y_test = train_test_split(X, y_delay, test_size=0.2, random_state=42)

# standardising the data points for delay system

# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_test = scaler.transform(X_test)

# linear regressor for delay
lr_model_delay = LinearRegression()
lr_model_delay.fit(X_train, y_train)
y_pred_lr_delay = lr_model_delay.predict(X_test)

mae_lr = mean_absolute_error(y_test, y_pred_lr_delay)
r2_lr = r2_score(y_test, y_pred_lr_delay)

print("Linear Regression Results for delay")
print(f"MAE: {mae_lr:.2f}")
# print(f"R² Score: {r2_lr:.3f}\n")


# decision tree for delay
dt_model_delay = DecisionTreeRegressor( random_state=42)
dt_model_delay.fit(X_train, y_train)
y_pred_dt_delay = dt_model_delay.predict(X_test)

mae_dt_delay = mean_absolute_error(y_test, y_pred_dt_delay)
r2_dt_delay = r2_score(y_test, y_pred_dt_delay)

print("Decision Tree Results for delay (with normalization)")
print(f"MAE: {mae_dt_delay:.2f}")
# print(f"R² Score: {r2_dt_delay:.3f}\n")

# Plot of actual vs predicted delay
plt.scatter(y_test, y_pred_dt_delay, color='skyblue', edgecolors='k')
plt.xlabel("Actual Delay")
plt.ylabel("Predicted Delay")
plt.title("Predicted vs Actual (Decision Tree - Delay)")
plt.grid(True)
plt.show()

# Random Forest  for delay 
from sklearn.ensemble import RandomForestRegressor

rf_model_delay = RandomForestRegressor(n_estimators=120, random_state=42)
rf_model_delay.fit(X_train, y_train)
y_pred_rf_delay = rf_model_delay.predict(X_test)

mae_rf_delay = mean_absolute_error(y_test, y_pred_rf_delay)
r2_rf_delay = r2_score(y_test, y_pred_rf_delay)

print("Random Forest Results for delay (with normalization)")
print(f"MAE: {mae_rf_delay:.2f}")
# print(f"R² Score: {r2_rf_delay:.3f}\n")

# Plot feature importance
plt.bar(X.columns, rf_model_delay.feature_importances_, color='lightgreen')
plt.title("Feature Importance - Delay Prediction (Random Forest)")
plt.xticks(rotation=45)
plt.show()

# Plot predicted vs actual delay
plt.scatter(y_test, y_pred_rf_delay, color='green', edgecolors='k')
plt.xlabel("Actual Delay")
plt.ylabel("Predicted Delay")
plt.title("Predicted vs Actual (Random Forest - Delay)")
plt.grid(True)
plt.show()

print(df.select_dtypes(include=['number']).corr()["delay"].sort_values(ascending=False))

