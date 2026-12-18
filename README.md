<div align="center">

# Learn AI with Arham

### Learn Artificial Intelligence, Machine Learning and Deep Learning from scratch: neural networks explained with clear maths, visual intuition and Python/NumPy code

[![Lectures](https://img.shields.io/badge/lectures-1%20available-4FD6A0?style=for-the-badge)](#lectures)
[![Python](https://img.shields.io/badge/Python-3.12-6CB4FF?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/from%20scratch-NumPy-FFC857?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Free](https://img.shields.io/badge/price-free-C79BFF?style=for-the-badge)](#lectures)

**[LinkedIn](https://www.linkedin.com/in/hafiz-arham/) · [GitHub](https://github.com/Arham786Pk) · [Start with Lecture 1](Lecture-01-Perceptron-and-SLP)**

</div>

---

## Why this repository exists

AI is everywhere right now. New models and new tools arrive every week, and almost everyone is using them. But very few people know what is happening **behind the screen**: the mathematics, the logic, and how a few lines of code turn numbers into a decision.

Using AI tools is useful. Understanding them is what makes an **AI engineer**.

**Learn AI with Arham** is my journey from the very first artificial neuron to the deep learning models behind modern AI, such as CNNs, LSTMs and Transformers, learned properly and shared in public. Every lecture is built **from scratch**: you see where each formula comes from, you calculate it **by hand with real numbers**, you **see it** as a picture, and then you **write the code yourself** in Python and NumPy before any library does it for you.

The course is free. You can join at any lecture, but the best way is to start at Lecture 1 and walk the path with me.

## The journey: what we will learn

The path below is the full plan. One lecture is added at a time, and each new model is taught as *"what changes from the network you already know"*, so nothing feels like a jump.

| Stage | Topic | What you will learn | Status |
|:-:|---|---|:-:|
| **1** | **Foundations** | What machine learning is, the artificial neuron, weights and bias, the Perceptron and its learning rule, decision boundaries, the XOR problem, the Single Layer Perceptron | ✅ [Lecture 1](Lecture-01-Perceptron-and-SLP) |
| **2** | **Multi-Layer Perceptron (MLP)** | Hidden layers, activation functions (sigmoid, tanh, ReLU, softmax), loss functions, forward propagation, **backpropagation**, gradient descent, optimizers (SGD, Momentum, Adam), weight initialization, overfitting and regularization (L2, dropout), batch normalization, a full MNIST digit classifier from scratch | Next |
| **3** | **Deep learning frameworks** | PyTorch and TensorFlow/Keras: tensors, automatic differentiation, training loops, datasets, GPUs, rebuilding our NumPy models in a framework | Planned |
| **4** | **Convolutional Neural Networks (CNN)** | Convolution, filters, padding, stride, pooling, feature maps, classic architectures, image classification and computer vision | Planned |
| **5** | **Sequence models: RNN, LSTM, GRU** | Memory in networks, vanishing gradients, gates, time series and text, sequence-to-sequence ideas | Planned |
| **6** | **Autoencoders and Siamese Networks** | Encoding and decoding, compression, denoising, embeddings, similarity learning and verification | Planned |
| **7** | **Generative Adversarial Networks (GAN)** | Generator vs discriminator, adversarial training, generating new images | Planned |
| **8** | **Transformers** | Attention, self-attention, multi-head attention, positional encoding, encoder and decoder: the architecture behind large language models (LLMs) such as GPT and BERT | Planned |
| **9** | **Capsule Networks** | Capsules, routing by agreement, what CNNs miss | Planned |
| **10** | **Other neural network families** | Radial Basis Function Networks (RBFN), Self-Organizing Maps (SOM), Deep Belief Networks (DBN), Spiking Neural Networks (SNN) | Planned |

⭐ **Star or watch this repository** to get each new lecture as it is added.

## How we learn: the method

Every lecture follows the same honest path, from intuition to code:

1. **Intuition first:** a simple real-life example and a short note on where the idea came from.
2. **The maths, step by step:** every symbol explained the first time it appears, every formula derived, nothing hidden behind "just trust me".
3. **Worked by hand:** the model is trained on paper with real numbers (score, output, error, update), and full answer tables let you check yourself.
4. **Visual intuition:** decision lines, planes, hyperplanes and training animations show what the numbers mean.
5. **Code from scratch:** the same model written in plain Python and NumPy, line by line, on real datasets.
6. **Compare with a library:** the same task with scikit-learn, PyTorch or TensorFlow, to see what the library does for you.
7. **Limits and what-ifs:** what breaks, why it breaks, and what happens if we change the learning rate, the data or the model.
8. **Practice:** formula sheet, key terms and practice questions with answers, from easy to interview level.

**You need:** basic school maths (add, multiply, straight lines) and a little Python. Everything else is taught.

**This course is for:** students, developers and anyone who uses AI and wants to truly understand machine learning and neural networks from the ground up, and also for teachers who want clear, ready-to-teach material.

## Lectures

| # | Lecture | What you will learn | Material |
|:-:|---|---|---|
| **1** | **[From One Neuron to One Layer](Lecture-01-Perceptron-and-SLP)**<br>Perceptron and Single Layer Perceptron | The artificial neuron, weights and bias, the step function, the perceptron learning rule and why it works, learning rate and epochs, the AND gate trained by hand, decision boundaries (line, plane, hyperplane), linear separability and the XOR proof, Iris classification, one-vs-rest and one-hot encoding, scikit-learn comparison, and the 8 limitations that lead to deep learning | [Notes (PDF, 33 pages)](Lecture-01-Perceptron-and-SLP/Notes/Lecture_1_Notes.pdf) · [Download PDF](https://github.com/Arham786Pk/Learn-AI-with-Arham/raw/main/Lecture-01-Perceptron-and-SLP/Notes/Lecture_1_Notes.pdf) · [Code](Lecture-01-Perceptron-and-SLP/Code) |
| **2** | **Multi-Layer Perceptron** | Coming next | |

## How to use this repository

Each lecture folder contains:

- `Notes/`: the complete PDF notes (concepts, maths, worked examples, pictures, formula sheet, practice questions)
- `Code/`: every program used in the lecture, numbered in the order it is taught
- `README.md`: what the lecture covers, the key formulas and the results you should get

**Recommended way to study a lecture:** read the notes chapter by chapter, solve the worked examples on paper, then type the code yourself (do not copy-paste) and check that your output matches the notes.

If the PDF preview on GitHub is slow to load, use the **Download PDF** link and open it on your device.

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

New lectures are added as `Lecture-02-...`, `Lecture-03-...` with the same layout.

## About the author

**Hafiz Muhammad Arham Baig** is learning AI from the ground up to research depth, and sharing every step so that others can learn it the same way: clearly, honestly and with the maths included.

- LinkedIn: [linkedin.com/in/hafiz-arham](https://www.linkedin.com/in/hafiz-arham/)
- GitHub: [github.com/Arham786Pk](https://github.com/Arham786Pk)

If these lectures help you, **star the repo**, share it with someone who wants to learn AI, and feel free to open an issue with questions or suggestions.

---

**Topics:** artificial intelligence, machine learning, deep learning, neural networks, neural network from scratch, perceptron, single layer perceptron, multi-layer perceptron, backpropagation, gradient descent, activation functions, CNN, RNN, LSTM, GRU, autoencoder, GAN, transformers, attention, Python, NumPy, PyTorch, TensorFlow, scikit-learn, mathematics for machine learning, AI course, deep learning tutorial, lecture notes.

<div align="center">

**Created by Hafiz Muhammad Arham Baig**

</div>
