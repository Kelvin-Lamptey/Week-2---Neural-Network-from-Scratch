# Neural Network from Scratch (XOR Problem)

A complete, educational, and production-ready implementation of a Multi-Layer Perceptron (MLP) built entirely from scratch using only Python and NumPy. This project is designed to demonstrate the fundamental mathematics and mechanics of forward propagation, activation functions, loss computation, backpropagation, and gradient descent by solving the non-linearly separable XOR (Exclusive OR) problem.

---

## Table of Contents
1. [Theoretical Overview](#theoretical-overview)
2. [Network Architecture](#network-architecture)
3. [Mathematical Formulations](#mathematical-formulations)
   - [Forward Propagation](#forward-propagation)
   - [Backpropagation](#backpropagation)
4. [File Structure](#file-structure)
5. [Installation & Setup](#installation--setup)
6. [Running the Project](#running-the-project)
7. [Visualizations](#visualizations)

---

## Theoretical Overview
The XOR problem is a classic classification problem in machine learning. Given two binary inputs, the XOR function outputs `1` if the inputs are different, and `0` if they are the same:

| Input 1 ($x_1$) | Input 2 ($x_2$) | Target ($y$) |
|:---:|:---:|:---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

A single-layer perceptron (which can only learn linear decision boundaries) cannot solve the XOR problem because the classes are not linearly separable. To solve it, we require at least one hidden layer with a non-linear activation function, forming a Multi-Layer Perceptron (MLP).

---

## Network Architecture
The network designed in this project has the following structure:
1. **Input Layer**: 2 nodes ($x_1, x_2$).
2. **Hidden Layer**: 3 nodes (with Sigmoid/ReLU activation and trainable weights/biases).
3. **Output Layer**: 1 node (with Sigmoid activation to output a probability in $[0, 1]$).

---

## Mathematical Formulations

### Forward Propagation
For a given layer $l$:
$$z^{[l]} = a^{[l-1]} W^{[l]} + b^{[l]}$$
$$a^{[l]} = g(z^{[l]})$$

Where:
- $a^{[l-1]}$ is the activation input from the previous layer ($a^{[0]} = X$).
- $W^{[l]}$ is the weight matrix for layer $l$.
- $b^{[l]}$ is the bias vector for layer $l$.
- $g(\cdot)$ is the activation function (e.g., Sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}$).

### Backpropagation
Using the chain rule, we compute the gradient of the loss function $L$ with respect to the weights and biases of each layer to update them using gradient descent:

1. **Output Layer Error ($l=2$ representing Output)**:
   $$\delta^{[2]} = \frac{\partial L}{\partial a^{[2]}} \odot g'(z^{[2]})$$
   $$\frac{\partial L}{\partial W^{[2]}} = (a^{[1]})^T \delta^{[2]}$$
   $$\frac{\partial L}{\partial b^{[2]}} = \sum \delta^{[2]}$$

2. **Hidden Layer Error ($l=1$ representing Hidden)**:
   $$\delta^{[1]} = (\delta^{[2]} (W^{[2]})^T) \odot g'(z^{[1]})$$
   $$\frac{\partial L}{\partial W^{[1]}} = (a^{[0]})^T \delta^{[1]}$$
   $$\frac{\partial L}{\partial b^{[1]}} = \sum \delta^{[1]}$$

3. **Gradient Descent Updates**:
   $$W^{[l]} \leftarrow W^{[l]} - \alpha \frac{\partial L}{\partial W^{[l]}}$$
   $$b^{[l]} \leftarrow b^{[l]} - \alpha \frac{\partial L}{\partial b^{[l]}}$$

Where $\alpha$ is the learning rate.

---

## File Structure
```text
├── .gitignore
├── requirements.txt
├── README.md
└── networks_scratch.ipynb
```

- **`.gitignore`**: Excludes typical Python caches and environment files.
- **`requirements.txt`**: Declares dependencies (`numpy`, `matplotlib`, `ipykernel`).
- **`networks_scratch.ipynb`**: Explains and executes the neural network class implementations, training loops, and visualizations.

---

## Installation & Setup

1. **Clone or Navigate to the Repository Directory**:
   ```bash
   cd "Week 2 - Neural Network from Scratch"
   ```

2. **Create a Virtual Environment** (Optional but Recommended):
   ```bash
   python -m venv venv
   # Activate on Windows:
   venv\Scripts\activate
   # Activate on macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Project

To run the interactive notebook, start a Jupyter session:
```bash
jupyter notebook
```
Then select and run all cells in [networks_scratch.ipynb](file:///c:/Users/kelvi/Documents/Code/F/Week%202%20-%20Neural%20Network%20from%20Scratch/networks_scratch.ipynb).

---

## Visualizations
The notebook generates:
- **Loss Curve**: Illustrates the loss converging toward 0 over epochs.
- **Decision Boundary**: A 2D contour plot mapping the network's classifications, demonstrating the non-linear decision boundary solving XOR.
