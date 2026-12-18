<div align="center">

# Learn AI with Arham

### From your very first neuron to modern deep learning, with the maths, the pictures and the code

[![Lectures](https://img.shields.io/badge/lectures-1%20available-4FD6A0?style=for-the-badge)](#lectures)
[![Python](https://img.shields.io/badge/Python-3.12-6CB4FF?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/from%20scratch-NumPy-FFC857?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Free](https://img.shields.io/badge/price-free-C79BFF?style=for-the-badge)](#lectures)

**[LinkedIn](https://www.linkedin.com/in/hafiz-arham/) · [GitHub](https://github.com/Arham786Pk)**

</div>

---

Most AI courses either hide the maths or drown you in it. This one does neither.

**Learn AI with Arham** is a free, step-by-step course that starts from a single artificial neuron and climbs, one honest step at a time, to the deep learning models behind today's AI. Every idea is built **from scratch**: you see where a formula comes from, you calculate it **by hand with real numbers**, you **see it** as a picture, and then you **write the code yourself** in plain Python and NumPy, before any library does it for you.

By the end, you will not only *use* neural networks. You will be able to **explain them, derive them and teach them**.

## What makes this course different

| | |
|---|---|
| **Starts from zero** | Basic school maths and a little Python are enough. Every symbol is explained the first time it appears. |
| **Real mathematics, made easy** | Every formula is derived step by step, then checked with real numbers, so nothing is "just trust me". |
| **Worked by hand** | Training is traced line by line (score, output, error, update) until you can do it yourself on paper. |
| **Visual intuition** | Decision lines, planes and training animations show what the numbers mean, in the spirit of 3Blue1Brown. |
| **Code from scratch** | Each model is first written in pure NumPy, then compared with a ready-made library to see what it hides. |
| **In-depth, not shallow** | Limitations, what-if questions, history and common confusions are covered, not skipped. |
| **Teach-ready notes** | Each lecture comes with beautifully designed PDF notes, a formula sheet, key terms and practice questions with answers. |

## Lectures

| # | Lecture | What you will learn | Material |
|:-:|---|---|---|
| **1** | **[From One Neuron to One Layer](Lecture-01-Perceptron-and-SLP)**<br>Perceptron and Single Layer Perceptron | The artificial neuron, weights and bias, the step function, the perceptron learning rule and why it works, learning rate and epochs, the AND gate trained by hand, decision boundaries (line, plane, hyperplane), linear separability and the XOR proof, Iris classification, one-vs-rest and one-hot encoding, scikit-learn comparison, and the 8 limitations that lead to deep learning | [Notes (PDF)](Lecture-01-Perceptron-and-SLP/Notes/Lecture_1_Notes.pdf) · [Code](Lecture-01-Perceptron-and-SLP/Code) |
| **2** | Multi-Layer Perceptron | Coming soon | |

### Roadmap

The course follows one clear path. Everything after the base network is taught as *"what changes from the network you already know"*.

1. **Foundations:** neuron, Perceptron, Single Layer Perceptron ✅
2. **The base network:** Multi-Layer Perceptron, activation functions, loss, forward pass, backpropagation, optimizers, initialization, regularization
3. **Frameworks:** PyTorch and TensorFlow/Keras, side by side
4. **Deep architectures:** CNN, RNN, LSTM, GRU, Autoencoder, Siamese Network, GAN, Transformer, Capsule Network
5. **Other families:** RBF Network, Self-Organizing Map, Deep Belief Network, Spiking Neural Network

⭐ **Star this repository** to follow along as new lectures are added.

## How to use this repository

Each lecture folder contains:

- `Notes/`: the complete PDF notes (concepts, maths, worked examples, pictures, formula sheet, practice questions)
- `Code/`: every program used in the lecture, numbered in the order it is taught
- `README.md`: what the lecture covers, the key formulas and the results you should get

**Recommended way to study a lecture:** read the notes chapter by chapter, solve the worked examples on paper, then type the code yourself (do not copy-paste) and check that your output matches the notes.

### Run the code

```bash
git clone https://github.com/Arham786Pk/Learn-AI-with-Arham.git
cd Learn-AI-with-Arham
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd Lecture-01-Perceptron-and-SLP/Code
python 1_AND_Gate.py
```

Tested with Python 3.12, NumPy 2.5, Matplotlib 3.11 and scikit-learn 1.10.

## Repository structure

```
Learn-AI-with-Arham/
├── README.md
├── requirements.txt
└── Lecture-01-Perceptron-and-SLP/
    ├── README.md
    ├── Notes/
    │   └── Lecture_1_Notes.pdf
    └── Code/
        ├── 1_AND_Gate.py
        ├── 2_AND_LoadModel.py
        ├── 3_XOR_Gate.py
        ├── 4_Iris_Perceptron.py
        ├── 5_Iris_SLP.py
        ├── 6_Iris_SLP_Sklearn.py
        └── AND__GATE_Model.npz
```

## About the author

**Hafiz Muhammad Arham Baig** is learning AI from the ground up to research depth, and sharing every step so that others can learn it the same way: clearly, honestly and with the maths included.

- LinkedIn: [linkedin.com/in/hafiz-arham](https://www.linkedin.com/in/hafiz-arham/)
- GitHub: [github.com/Arham786Pk](https://github.com/Arham786Pk)

If these lectures help you, **star the repo**, share it with someone who wants to learn AI, and feel free to open an issue with questions or suggestions.

<div align="center">

**Created by Hafiz Muhammad Arham Baig**

</div>
