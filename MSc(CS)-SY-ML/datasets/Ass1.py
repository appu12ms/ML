# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

# Load the dataset
file_path = '/content/Housing_2.csv'
data = pd.read_csv(file_path)

# Explore the dataset
dataset_info = data.info()
dataset_head = data.head()
dataset_description = data.describe()

# Handle missing values by imputing with the mean
imputer = SimpleImputer(strategy='mean')
data_imputed = pd.DataFrame(imputer.fit_transform(data), columns=data.columns)

# Preprocess the data
target_variable = 'price'
X = data_imputed.drop(columns=[target_variable])
y = data_imputed[target_variable]

# Check for categorical variables and apply encoding if necessary
X = pd.get_dummies(X, drop_first=True)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42)

# Train the Multiple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
# Predictions
predictions = y_pred[:5]
actual_values = y_test.values[:5]

print(dataset_info)
print(dataset_head)
print(dataset_description)
print("Mean Squared Error ",mse)
r2
predictions
actual_values

