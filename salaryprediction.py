import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model  import LinearRegression
import matplotlib.pyplot as plt
#sample dataset
data = pd.DataFrame({
    'YearsExperience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Salary': [40000, 45000, 50000, 60000, 65000, 70000, 80000, 85000, 90000, 100000]
} )
print(data.head())
#separate features and targets
X = data[['YearsExperience']]
y = data['Salary']  
#split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#train the model
model = LinearRegression()
model.fit(X_train, y_train)
#make predictions
predictions = model.predict(X_test)
print("Predicted salaries:", predictions)
print("Actual salaries:   ", y_test.values)
#visualize results
plt.scatter(X, y, color='blue')       # Original data
plt.plot(X, model.predict(X), color='red')  # Model prediction line
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Salary Prediction')
plt.show()