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
print("Classes:", iris.target_names)

# 2. One-hot encoding (labels -> vectors)
Y = np.zeros((len(y), 3))
for i in range(len(y)):
    Y[i][y[i]] = 1
print("First label:", y[0], "-> one-hot:", Y[0])

# 3. Train / Test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print("Train:", len(X_train), "| Test:", len(X_test))

# 4. Initialization (3 neurons, 4 weights each)
W = np.zeros((3, 4))
b = np.zeros(3)
lr = 0.1

# 5. Step function
def step(z):
    return 1 if z >= 0 else 0

# 6. Training loop
for epoch in range(25):
    errors = 0
    for i in range(len(X_train)):
        wrong = False
        for k in range(3):
            z = np.dot(W[k], X_train[i]) + b[k]
            y_hat = step(z)
            e = Y_train[i][k] - y_hat
            W[k] = W[k] + lr * e * X_train[i]
            b[k] = b[k] + lr * e
            if e != 0:
                wrong = True
        if wrong:
            errors = errors + 1
    if (epoch + 1) % 10 == 0:
        print("Epoch", epoch + 1, "| errors =", errors)
    if errors == 0:
        print("Converged at epoch", epoch + 1)
        break

print("Final W =")
print(np.round(W, 2))
print("Final b =", np.round(b, 2))

# 7. Test
correct = 0
for i in range(len(X_test)):
    output = np.zeros(3)
    for k in range(3):
        z = np.dot(W[k], X_test[i]) + b[k]
        output[k] = step(z)
    if np.array_equal(output, Y_test[i]):
        correct = correct + 1
    if i < 5:
        print("Output:", output, "| Correct:", Y_test[i])
accuracy = correct / len(X_test) * 100
print("Test: correct", correct, "out of", len(X_test))
print("Test accuracy:", round(accuracy, 2), "%")

# 8. Graph: petal length vs petal width (3 classes)
plt.figure()
plt.scatter(X[y == 0][:, 2], X[y == 0][:, 3], color="green", label="Setosa")
plt.scatter(X[y == 1][:, 2], X[y == 1][:, 3], color="red", label="Versicolor")
plt.scatter(X[y == 2][:, 2], X[y == 2][:, 3], color="blue", label="Virginica")
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.title("Iris: 3 classes")
plt.legend()
plt.grid(True)
plt.show()
