# Deep Learning Journey - Lecture 1
# Author: Hafiz Muhammad Arham Baig
# LinkedIn: https://www.linkedin.com/in/hafiz-arham/
# GitHub: https://github.com/Arham786Pk

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# 1. Load data
iris = load_iris()
X = iris.data
y = iris.target
print("X shape:", X.shape)
print("Features:", iris.feature_names)
print("Classes:", iris.target_names)
print("First 3 flowers:")
print(X[:3])

# 2. Labels: Setosa = 1, others = 0
y = np.where(y == 0, 1, 0)

# 3. Train / Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train:", len(X_train), "| Test:", len(X_test))

# 4. Initialization
w = np.zeros(4)
b = 0.0
lr = 0.1

# 5. Step function
def step(z):
    return 1 if z >= 0 else 0

# 6. Training loop (train data only)
for epoch in range(100):
    errors = 0
    for i in range(len(X_train)):
        z = np.dot(w, X_train[i]) + b
        y_hat = step(z)
        e = y_train[i] - y_hat
        w = w + lr * e * X_train[i]
        b = b + lr * e
        if e != 0:
            errors = errors + 1
    print("Epoch", epoch + 1, "| errors =", errors)
    if errors == 0:
        break

print("Final w =", w)
print("Final b =", round(b, 2))

# 7. Test (unseen data)
correct = 0
for i in range(len(X_test)):
    z = np.dot(w, X_test[i]) + b
    y_hat = step(z)
    if y_hat == y_test[i]:
        correct = correct + 1
accuracy = correct / len(X_test) * 100
print("Test: correct", correct, "out of", len(X_test))
print("Test accuracy:", accuracy, "%")

# 8. Graph: petal length vs petal width
plt.figure()
plt.scatter(X[y == 1][:, 2], X[y == 1][:, 3], color="green", label="Setosa")
plt.scatter(X[y == 0][:, 2], X[y == 0][:, 3], color="red", label="Not Setosa")
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.title("Iris: Setosa vs Rest")
plt.legend()
plt.grid(True)
plt.show()
