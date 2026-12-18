# Deep Learning Journey - Lecture 1
# Author: Hafiz Muhammad Arham Baig
# LinkedIn: https://www.linkedin.com/in/hafiz-arham/
# GitHub: https://github.com/Arham786Pk

import numpy as np

# 1. Load the saved model
data = np.load("AND__GATE_Model.npz")
w = data["w"]
b = float(data["b"])
print("Loaded model | w =", w, "| b =", round(b, 2))

# 2. Step function
def step(z):
    return 1 if z >= 0 else 0

# 3. Prediction (inference) - no training
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])
print("Predictions:")
for i in range(len(X)):
    z = round(np.dot(w, X[i]) + b, 10)
    print(X[i], "->", step(z))
