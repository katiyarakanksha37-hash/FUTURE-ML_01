import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
data = pd.read_csv("sales.csv")
data.head()
data.dropna(inplace=True)

data['Date'] = pd.to_datetime(data['Date'])

data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month
data['Day'] = data['Date'].dt.day
X = data[['Year', 'Month', 'Day']]
y = data['Sales']
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("MAE:", mae)
print("RMSE:", rmse)
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label='Actual Sales')
plt.plot(predictions, label='Predicted Sales')
plt.xlabel("Days")
plt.ylabel("Sales")
plt.title("Sales Forecast")
plt.legend()
plt.show()