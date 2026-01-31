import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

data = pd.read_csv("car data.csv")

data['Car_Age'] = 2025 - data['Year']
data.drop(columns=['Car_Name','Year'], inplace=True)

encoder = LabelEncoder()
data['Fuel_Type'] = encoder.fit_transform(data['Fuel_Type'])
data['Selling_type'] = encoder.fit_transform(data['Selling_type'])
data['Transmission'] = encoder.fit_transform(data['Transmission'])

X = data.drop('Selling_Price', axis=1)
y = data['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

plt.figure(figsize=(6,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Car Price Prediction")
plt.grid(True)
plt.show()
