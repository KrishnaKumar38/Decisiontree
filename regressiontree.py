from sklearn.datasets import fetch_california_housing
from sklearn.tree import DecisionTreeRegressor, plot_tree
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt


# Load dataset
housing = fetch_california_housing()
X, y = housing.data, housing.target

# Create Decision Tree Regressor
reg = DecisionTreeRegressor(criterion="squared_error", max_depth=3, random_state=42)
reg.fit(X, y)

# Plot the tree
plt.figure(figsize=(14,6))
plot_tree(reg, filled=True, feature_names=housing.feature_names)
plt.show()

# Prediction example
print("Prediction for first sample:", reg.predict([X[0]]))
