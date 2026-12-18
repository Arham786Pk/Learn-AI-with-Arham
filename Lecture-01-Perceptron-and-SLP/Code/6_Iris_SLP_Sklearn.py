# Deep Learning Journey - Lecture 1
# Author: Hafiz Muhammad Arham Baig
# LinkedIn: https://www.linkedin.com/in/hafiz-arham/
# GitHub: https://github.com/Arham786Pk

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron

# 1. Load data
iris = load_iris()
X = iris.data
y = iris.target

# 2. Train / Test split (same split as Iris_SLP.py)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Create the model
model = Perceptron(random_state=0)

# 4. Train
model.fit(X_train, y_train)
print("Epochs used:", model.n_iter_)
print("W =")
print(np.round(model.coef_, 2))
print("b =", np.round(model.intercept_, 2))

# 5. Test
y_pred = model.predict(X_test)
print("Predicted:", y_pred[:5])
print("Correct:  ", y_test[:5])
accuracy = model.score(X_test, y_test) * 100
print("Test accuracy:", round(accuracy, 2), "%")
