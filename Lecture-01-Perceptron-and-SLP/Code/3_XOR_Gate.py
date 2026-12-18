# Deep Learning Journey - Lecture 1
# Author: Hafiz Muhammad Arham Baig
# LinkedIn: https://www.linkedin.com/in/hafiz-arham/
# GitHub: https://github.com/Arham786Pk

import numpy as np

# 1. Data (XOR)
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])
y = np.array([0, 1, 1, 0])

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
correct = 0
for i in range(len(X)):
    z = round(np.dot(w, X[i]) + b, 10)
    y_hat = step(z)
    print(X[i], "->", y_hat, "| Right answer:", y[i])
    if y_hat == y[i]:
        correct = correct + 1
print("Correct: ", correct, "out of", len(X))
