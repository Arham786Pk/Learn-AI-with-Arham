# Lecture 1: From One Neuron to One Layer

### Perceptron and Single Layer Perceptron: concepts, maths, pictures and code from scratch

**Author:** Hafiz Muhammad Arham Baig · [LinkedIn](https://www.linkedin.com/in/hafiz-arham/) · [GitHub](https://github.com/Arham786Pk)

📘 **[Open the lecture notes (PDF, 33 pages)](Notes/Lecture_1_Notes.pdf)** · ⬇️ **[Download PDF](https://github.com/Arham786Pk/Learn-AI-with-Arham/raw/main/Lecture-01-Perceptron-and-SLP/Notes/Lecture_1_Notes.pdf)** · 💻 **[Code](Code)** · ⬅️ **[All lectures and the full journey](../README.md)**

---

This lecture starts from zero. We build one artificial neuron, teach it to learn from its mistakes, look at what it learned as a straight line, prove exactly where it fails, and then put several neurons side by side to classify real flowers. Everything is calculated by hand first and then written in plain Python and NumPy, without any machine learning library.

**Prerequisites:** basic school maths (multiply, add, straight lines) and a little Python.

**Where this lecture sits in the journey:** this is Stage 1 of [Learn AI with Arham](../README.md#the-journey-what-we-will-learn), the foundation for everything that follows: the Multi-Layer Perceptron, backpropagation, CNNs, LSTMs and Transformers all start from the neuron built here.

## What this lecture covers

| Chapter | Topic | Key ideas |
|:-:|---|---|
| 1 | What is machine learning? | Rules written by us vs rules learned from examples |
| 2 | The artificial neuron | Inputs, weights, bias, weighted sum, step function, the cinema example, bias = −threshold |
| 3 | How a perceptron learns | Error, the update rule, *why* every update moves in the right direction, **learning rate** (what, where, why, too small vs too big), parameters vs hyperparameters, epochs, convergence theorem |
| 4 | First project: the AND gate | Every calculation of epoch 1 by hand, all 6 epochs to check yourself, the final answer, code, saving and loading a model |
| 5 | The decision boundary | Where the line comes from, slope and cuts, how bias shifts and weights rotate the line, how to draw it, line → plane → hyperplane |
| 6 | XOR: where one line fails | Linear separability, a short algebraic proof that no perceptron can learn XOR, why this result is historically famous |
| 7 | Real data: Iris with a perceptron | Setosa vs the rest, train/test split, 100% test accuracy |
| 8 | Single Layer Perceptron (SLP) | One-vs-rest, one-hot encoding, weight matrix, 15 parameters, why all mistakes are "unclear answers", why training never settles |
| 9 | The same model with scikit-learn | What `Perceptron().fit()` does inside, shuffling, choosing the biggest score |
| 10 | Limitations | The 8 limits that lead to deep learning; accuracy vs confidence vs loss |
| 11–13 | Formula sheet, key terms, practice questions | Everything in one place, with answers |

## Key formulas

| Name | Formula |
|---|---|
| Weighted sum | $z = w_1x_1 + w_2x_2 + \dots + w_nx_n + b = \mathbf{w}\cdot\mathbf{x} + b$ |
| Step function | $\hat{y} = 1$ if $z \ge 0$, otherwise $\hat{y} = 0$ |
| Error | $e = y - \hat{y}$ |
| Weight update | $w_{\text{new}} = w_{\text{old}} + \eta \cdot e \cdot x$ |
| Bias update | $b_{\text{new}} = b_{\text{old}} + \eta \cdot e$ |
| Effect of one update | $z_{\text{new}} = z_{\text{old}} + \eta \cdot e \cdot (x_1^2 + \dots + x_n^2 + 1)$ |
| Decision boundary | $\mathbf{w}\cdot\mathbf{x} + b = 0$ |
| SLP parameters | classes × (features + 1) |

## Code

Run the files from inside the `Code` folder, in this order:

| File | What it does | Result you should get |
|---|---|---|
| [`1_AND_Gate.py`](Code/1_AND_Gate.py) | Trains a perceptron on the AND gate from zero (η = 0.1) and saves it | 6 epochs, w = [0.2, 0.1], b = −0.3, predictions 0, 0, 0, 1 |
| [`2_AND_LoadModel.py`](Code/2_AND_LoadModel.py) | Loads the saved model and predicts without training | Predictions 0, 0, 0, 1 |
| [`3_XOR_Gate.py`](Code/3_XOR_Gate.py) | The same rule on XOR, to see it fail | Never reaches 0 errors, 2 of 4 correct |
| [`4_Iris_Perceptron.py`](Code/4_Iris_Perceptron.py) | Setosa vs the rest on the Iris dataset (4 features) | 2 epochs, 30/30 = 100% test accuracy |
| [`5_Iris_SLP.py`](Code/5_Iris_SLP.py) | Single Layer Perceptron, 3 neurons for 3 species | 23/30 = 76.67% test accuracy |
| [`6_Iris_SLP_Sklearn.py`](Code/6_Iris_SLP_Sklearn.py) | The same task with `sklearn.linear_model.Perceptron` | 14 epochs, 80% test accuracy |

```bash
cd Lecture-01-Perceptron-and-SLP/Code
python 1_AND_Gate.py
```

Files 1, 4 and 5 open a graph window; close it to let the program continue (file 1 saves the model after the window is closed).

## After this lecture you can

- explain how a neuron turns inputs into a decision, with every symbol and number
- train a perceptron by hand and in code, and explain why the learning rule works
- draw and read a decision boundary, and say when one straight boundary is not enough
- prove that XOR is impossible for a single perceptron
- build a Single Layer Perceptron for several classes and explain exactly why it fails

## Next lecture

**Lecture 2: Multi-Layer Perceptron.** One line was not enough for XOR. What happens when neurons work in layers?

---

<div align="center">

**Created by Hafiz Muhammad Arham Baig** · [LinkedIn](https://www.linkedin.com/in/hafiz-arham/) · [GitHub](https://github.com/Arham786Pk)

</div>
