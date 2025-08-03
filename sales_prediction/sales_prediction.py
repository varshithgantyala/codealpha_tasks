import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load the data
df = pd.read_csv('/home/varshith/projects/codealpha_tasks/sales_prediction/Advertising.csv')

# Display the first 5 rows of the DataFrame and its information
print(df.head())
print(df.info())

# Check for missing values
print(df.isnull().sum())

# Drop the 'Unnamed: 0' column
df = df.drop('Unnamed: 0', axis=1)

# Display the first 5 rows of the DataFrame after dropping the column
print(df.head())

# Separate features (X) and target variable (y)
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# Initialize and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

print("Model training complete.")

# Make predictions on the testing data
y_pred = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2): {r2:.2f}")

# Predict sales for new advertising spending values
new_advertising_spend = pd.DataFrame({
    'TV': [100, 200, 300],
    'Radio': [20, 40, 60],
    'Newspaper': [10, 20, 30]
})

predicted_sales = model.predict(new_advertising_spend)
print("Predicted Sales for new advertising spend:")
print(predicted_sales)

# Get the model coefficients
coefficients = pd.DataFrame({'Feature': X.columns, 'Coefficient': model.coef_})
print("\nModel Coefficients:")
print(coefficients)