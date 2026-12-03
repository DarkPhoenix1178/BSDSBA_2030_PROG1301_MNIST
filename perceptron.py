import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train.reshape(60000, 784)
X_test = X_test.reshape(10000, 784)

X_train = X_train / 255.0
X_test = X_test / 255.0

np.random.seed(42)
input_size = 784
num_classes = 10

weights = np.zeros((input_size, num_classes))
bias = np.zeros(num_classes)
learning_rate = 0.01

def predict(X, weights, bias):
    scores = np.dot(X, weights) + bias
    return np.argmax(scores, axis=1)

def train_perceptron(X, y, weights, bias,
                     learning_rate, epochs):
    accuracy = np.zeros(epochs)
    for epoch in range(epochs):
        indices = np.random.permutation(len(X))

        X = X[indices]
        y = y[indices]

        correct = 0

        for i in range(len(X)):
            x = X[i]
            actual = y[i]
            scores = np.dot(x, weights) + bias
            predicted = np.argmax(scores)

            if predicted != actual:
                weights[:, actual] += learning_rate * x
                weights[:, predicted] -= learning_rate * x
                bias[actual] += learning_rate
                bias[predicted] -= learning_rate

            else:
                correct += 1

        accuracy[epoch] = correct / len(X) * 100

    return accuracy, weights, bias

epochs = 15

train_accuracy, weights, bias = train_perceptron(
    X_train,
    y_train,
    weights,
    bias,
    learning_rate,
    epochs
)

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, epochs + 1),
    train_accuracy,
    marker='o',
    linestyle='-',
    color='blue'
)

plt.title("Perceptron Training Accuracy vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Training Accuracy (%)")

plt.xticks(range(1, epochs + 1))

plt.show()

# Varying Learning Rate

rates = np.linspace(0.002, 0.02, 10)
test_accuracy = np.zeros(len(rates))

for i, rate in enumerate(rates):
    a, w, b = train_perceptron(
        X_train,
        y_train,
        weights,
        bias,
        rate,
        epochs
    )

    predicts = predict(X_test, weights, bias)
    test_accuracy[i] = np.mean(predicts == y_test) * 100

plt.figure(figsize=(8, 5))

plt.plot(
    rates,
    test_accuracy,
    marker='o',
    linestyle='-',
    color='blue'
)

plt.title("Testing Accuracy vs Learning Rate")
plt.xlabel("Learning Rate")
plt.ylabel("Testing Accuracy (%)")

plt.xticks(rates)
plt.show()

# Testing

predictions = predict(X_test, weights, bias)
accuracy = np.mean(predictions == y_test) * 100

# Confusion Matrix for this Test

cm = np.zeros((10, 10), dtype=int)

for actual, predicted in zip(y_test, predictions):
    cm[actual, predicted] += 1

plt.figure(figsize=(10, 8))

plt.imshow(cm, interpolation='nearest', cmap='Blues')

plt.title("MNIST Perceptron Confusion Matrix")
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")

plt.colorbar()

plt.xticks(np.arange(10))
plt.yticks(np.arange(10))

for i in range(10):
    for j in range(10):
        plt.text(
            j, i, str(cm[i, j]),
            ha='center',
            va='center',
            color='white' if cm[i, j] > cm.max() / 2 else 'black'
        )

plt.tight_layout()
plt.show()

print("Testing Accuracy:", accuracy, "%")
plt.figure(figsize=(12, 5))

for i in range(15):
    plt.subplot(3, 5, i + 1)
    plt.imshow(
        X_test[i].reshape(28, 28),
        cmap="gray"
    )
    plt.title(
        f"Predicted: {predictions[i]}\n"
        f"Actual: {y_test[i]}"
    )
    plt.axis("off")

plt.tight_layout()
plt.axis("off")
plt.show()