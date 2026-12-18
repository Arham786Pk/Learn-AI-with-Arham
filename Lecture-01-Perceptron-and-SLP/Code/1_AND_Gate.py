# Deep Learning Journey - Lecture 1
# Author: Hafiz Muhammad Arham Baig
# LinkedIn: https://www.linkedin.com/in/hafiz-arham/
# GitHub: https://github.com/Arham786Pk

import numpy as np
import matplotlib.pyplot as plt

# 1. Data (AND)
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])
y = np.array([0, 0, 0, 1])

# 2. Initialization
w = np.zeros(2)
b = 0.0
lr = 0.1

# 3. Step function
def step(z):
    return 1 if z >= 0 else 0

# 4. Training loop
for epoch in range(100):
    errors = 0
    for i in range(len(X)):
        z = round(np.dot(w, X[i]) + b, 10)
        y_hat = step(z)
        e = y[i] - y_hat
        w = w + lr * e * X[i]
        b = b + lr * e
        if e != 0:
            errors = errors + 1
    print("Epoch", epoch + 1, "| w =", w, "| b =", round(b, 2), "| errors =", errors)
    if errors == 0:
        break

# 5. Test
print("Final predictions:")
for i in range(len(X)):
    z = round(np.dot(w, X[i]) + b, 10)
    print(X[i], "->", step(z))

# 6. Visualization
plt.figure()

# 6a. Points: green = 1, red = 0
for i in range(len(X)):
    if y[i] == 1:
        plt.scatter(X[i][0], X[i][1], color="green", s=200)
    else:
        plt.scatter(X[i][0], X[i][1], color="red", s=200)

# 6b. Decision boundary: w1*x1 + w2*x2 + b = 0
if w[1] != 0:
    x1 = np.array([-0.5, 1.5])
    x2 = -(w[0] * x1 + b) / w[1]
    plt.plot(x1, x2, color="blue")
else:
    plt.axvline(x=-b / w[0], color="blue")

# 6c. Graph settings
plt.xlim(-0.5, 1.5)
plt.ylim(-0.5, 1.5)
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Perceptron decision boundary")
plt.grid(True)
plt.show()

# 7. Save the model
np.savez("AND__GATE_Model.npz", w=w, b=b)
print("Model saved!")
