import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import numpy as np

RANDOM_SEED = 17

#Question 1
data = pd.read_csv('simple_regression.csv')

print(data.head())

#Question 2
#dimension of x is (100,1), it's 2D because models expect a matrix of features, even if it's only one column
x = data[["X"]]
#dimension is (100,), 1D scalar because the output is a scalar
y = data["y"]

#Question 3
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.3, random_state=RANDOM_SEED) 

#Question 4
missing_train_data = x_train.isnull().sum().sum()
missing_test_data = x_test.isnull().sum().sum()

print("The number of missing X values in the training data is: " + str(missing_train_data))
print("The number of missing X values in the testing data is: " + str(missing_test_data))

#Question 5
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print("Before:")
print(f"x_train_mean: {x_train.mean().values[0]:.4f}, std: {x_train.std().values[0]:.4f}")
print(f"x_test_mean: {x_test.mean().values[0]:.4f}, std: {x_test.std().values[0]:.4f}")


x_train_scaled_df = pd.DataFrame(x_train_scaled,columns=['X'])
x_test_scaled_df = pd.DataFrame(x_test_scaled, columns=['X'])

print("After:")
print(f"Standardized x_train_mean: {x_train_scaled_df.mean().values[0]:.4f}, std: {x_train_scaled_df.std().values[0]:.4f}")
print(f"Standardized x_test_mean: {x_test_scaled_df.mean().values[0]:.4f}, std: {x_test_scaled_df.std().values[0]:.4f}")

# observations: After standardization, the mean and std of trainign data is effectively 0 and 1. 
# Since only fitting is done on training data, the test data is not standardized to 0 and 1 but 
# it is scaled based on the values derived from the training data so it's differnet from before. 

#Question 6

model = LinearRegression()
model.fit(x_train_scaled, y_train)

print(f"The model slope is: {model.coef_[0]:.4f}.")
print(f"The model intercept is: {model.intercept_:.4f}.")

#Question 7
# slope of 75 shows a strong positive relationship between x and y. For every unit increase of x, y roughly increases by 75.
# With an x value of 0, the intercept is estimated to be 5.9. The meaning of the value depends on the context of the data. 

#Question 8
y_hat = model.predict(x_test_scaled)

MSE = mean_squared_error(y_test, y_hat)
RMSE = MSE**0.5

print(f"The mean squared error is: {MSE:.4f}.")
print(f"The root mean squared error is: {RMSE:.4f}.")

#Question 9
new_x = pd.DataFrame({'X': [0.83]})
new_x_scaled = scaler.transform(new_x)
new_y_prediction = model.predict(new_x_scaled)
print(f"The predicted value for 0.83 is: {new_y_prediction[0]:.4f}")

#Question 10 

x_values = np.linspace(x_test.min(), x_test.max(), 100)
x_line = []
y_line = []
for item in x_values:
    y = model.coef_[0]*item[0]+model.intercept_
    y_line.append(y)
    x_line.append(item[0])


plt.scatter(x_test, y_test, color="blue", label = "y_test")
plt.scatter(x_test, y_hat, color = "red", label = "y_hat")
plt.plot(x_line,y_line, color = "green", label = "Regression Line")
plt.legend()
plt.show()