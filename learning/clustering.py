import cupy as cp
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.datasets import fetch_openml

from matplotlib.widgets import Button
from scipy.ndimage import zoom, shift, center_of_mass
from sklearn.metrics import confusion_matrix
from matplotlib.colors import PowerNorm


# Configuration
PATCH_SIZE = 7
STRIDE = 1
K = 256
ITERATIONS = 20
SAMPLE_PATCHES = 100_000
HISTOGRAM_BATCH = 256
PREDICTION_BATCH = 64
NEIGHBORS = 3


# 0. Load MNIST
def load_mnist():
    path = Path("mnist.npz")

    if path.exists():
        print("Loading local MNIST dataset...", flush=True)

        with np.load(path) as data:
            return (
                data["x_train"],
                data["x_test"],
                data["y_train"],
                data["y_test"]
            )

    print("Loading MNIST from OpenML...", flush=True)

    data = fetch_openml(
        "mnist_784",
        version=1,
        as_frame=False,
        cache=True
    )

    X = data.data.reshape(-1, 28, 28)
    y = data.target.astype("int32")

    return X[:60000], X[60000:], y[:60000], y[60000:]


# 1. Patch extraction
def extract_patches(images, size=None, stride=None):
    size = PATCH_SIZE if size is None else size
    stride = STRIDE if stride is None else stride

    patches = []
    h, w = images.shape[1:]

    for i in range(0, h - size + 1, stride):
        for j in range(0, w - size + 1, stride):
            patch = images[:, i:i+size, j:j+size]
            patches.append(patch.reshape(len(images), -1))

    return cp.stack(patches, axis=1)


# 2. Squared Euclidean distance
def squared_distances(a, b):
    distances = a @ b.T

    distances *= -2
    distances += cp.sum(a ** 2, axis=1)[:, None]
    distances += cp.sum(b ** 2, axis=1)[None, :]

    return cp.maximum(distances, 0, out=distances)


# 3. Find closest centroid
def closest_centroid(patches, centroids):
    distances = squared_distances(patches, centroids)

    return cp.argmin(distances, axis=1)


# 4. Sample patches for K-means training
def sample_patches(images):
    indices = cp.random.choice(
        len(images),
        min(2000, len(images)),
        replace=False
    )

    sampled_images = images[indices]

    patches = extract_patches(sampled_images)
    patches = patches.reshape(-1, PATCH_SIZE ** 2)

    indices = cp.random.choice(
        len(patches),
        min(SAMPLE_PATCHES, len(patches)),
        replace=False
    )

    return patches[indices]


# 5. K-means clustering
def kmeans(all_patches, K=None, iterations=None):
    K = globals()["K"] if K is None else K
    iterations = ITERATIONS if iterations is None else iterations

    indices = cp.random.choice(
        len(all_patches), K, replace=False
    )

    centroids = all_patches[indices].copy()
    identity = cp.eye(K, dtype=cp.float32)

    for it in range(iterations):
        labels = closest_centroid(all_patches, centroids)

        # One-hot encode cluster assignments
        membership = identity[labels]

        # Count members per cluster
        counts = membership.sum(axis=0)

        # Calculate sum of patches per cluster
        sums = membership.T @ all_patches

        # Calculate average patch per cluster
        new_centroids = sums / cp.maximum(
            counts[:, None], 1
        )

        # Reinitialize empty clusters
        replacements = all_patches[
            cp.random.randint(len(all_patches), size=K)
        ]

        centroids = cp.where(
            counts[:, None] > 0,
            new_centroids,
            replacements
        )
        '''
        print(
            f"K-means iteration: {it + 1}/{iterations}",
            flush=True
        )'''

    return centroids


# 6. Normalize histogram
def normalize(histogram):
    histogram = histogram / cp.maximum(
        histogram.sum(axis=1, keepdims=True), 1e-8
    )

    return cp.sqrt(histogram)


# 7. Generate spatial histograms
def spatial_histograms(images, centroids):
    patches = extract_patches(images)

    labels = closest_centroid(
        patches.reshape(-1, patches.shape[-1]),
        centroids
    )

    labels = labels.reshape(len(images), -1)

    K = len(centroids)

    encoded = cp.eye(
        K, dtype=cp.float32
    )[labels]

    # Global histogram
    global_hist = encoded.sum(axis=1)

    # Restore spatial arrangement of patches
    h, w = images.shape[1:]

    rows = (h - PATCH_SIZE) // STRIDE + 1
    cols = (w - PATCH_SIZE) // STRIDE + 1

    grid = encoded.reshape(
        len(images), rows, cols, K
    )

    mid_h = rows // 2
    mid_w = cols // 2

    # Four regional histograms
    top_left = grid[
        :, :mid_h, :mid_w
    ].sum(axis=(1, 2))

    top_right = grid[
        :, :mid_h, mid_w:
    ].sum(axis=(1, 2))

    bottom_left = grid[
        :, mid_h:, :mid_w
    ].sum(axis=(1, 2))

    bottom_right = grid[
        :, mid_h:, mid_w:
    ].sum(axis=(1, 2))

    # Combine global and regional features
    return cp.concatenate([
        normalize(global_hist) * 0.5,
        normalize(top_left),
        normalize(top_right),
        normalize(bottom_left),
        normalize(bottom_right)
    ], axis=1)


# 8. Generate histograms in batches
def generate_histograms(images, centroids):
    histograms = cp.empty(
        (len(images), len(centroids) * 5),
        dtype=cp.float32
    )

    for start in range(0, len(images), HISTOGRAM_BATCH):
        end = min(start + HISTOGRAM_BATCH, len(images))

        histograms[start:end] = spatial_histograms(
            images[start:end], centroids
        )

        print(
            f"\rGenerating histograms: {end}/{len(images)}",
            end="",
            flush=True
        )

    print()

    return histograms


# 9. Distance-weighted KNN
def predict(test_histograms, train_histograms, y_train,
            k=None):

    k = NEIGHBORS if k is None else k

    predictions = cp.empty(
        len(test_histograms), dtype=cp.int32
    )

    identity = cp.eye(10, dtype=cp.float32)

    for start in range(
        0, len(test_histograms), PREDICTION_BATCH
    ):
        end = min(
            start + PREDICTION_BATCH,
            len(test_histograms)
        )

        batch = test_histograms[start:end]

        distances = squared_distances(
            batch, train_histograms
        )

        votes = cp.zeros(
            (len(batch), 10), dtype=cp.float32
        )

        rows = cp.arange(len(batch))

        for _ in range(k):
            # Find nearest remaining training image
            neighbors = cp.argmin(distances, axis=1)

            nearest_distances = distances[rows, neighbors]

            labels = y_train[neighbors]

            # Closer neighbors receive higher weights
            weights = 1 / cp.sqrt(
                nearest_distances + 1e-8
            )

            votes += identity[labels] * weights[:, None]

            # Exclude already selected neighbors
            distances[rows, neighbors] = cp.inf

        predictions[start:end] = cp.argmax(
            votes, axis=1
        )

        print(
            f"\rPredicting: {end}/{len(test_histograms)}",
            end="",
            flush=True
        )

    print()

    return predictions


# 10. Visualize learned centroids
def visualize_centroids(centroids):
    cols = 16
    rows = (len(centroids) + cols - 1) // cols

    fig, axes = plt.subplots(
        rows, cols, figsize=(16, rows),
        squeeze=False
    )

    cpu_centroids = cp.asnumpy(centroids)

    for i, ax in enumerate(axes.flat):
        ax.axis("off")

        if i < len(centroids):
            ax.imshow(
                cpu_centroids[i].reshape(
                    PATCH_SIZE, PATCH_SIZE
                ),
                cmap="gray",
                vmin=0,
                vmax=1
            )

            ax.set_title(str(i), fontsize=8)

    fig.suptitle("Learned Visual Vocabulary")
    plt.tight_layout()


# 11. Visualize predictions
def visualize_predictions(images, actual, predictions):
    fig, axes = plt.subplots(
        4, 5, figsize=(12, 10)
    )

    images = cp.asnumpy(images[:20])
    actual = cp.asnumpy(actual[:20])
    predictions = cp.asnumpy(predictions[:20])

    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap="gray")

        ax.set_title(
            f"Actual: {actual[i]}\n"
            f"Prediction: {predictions[i]}",
            color=(
                "green"
                if actual[i] == predictions[i]
                else "red"
            )
        )

        ax.axis("off")

    fig.suptitle("MNIST Classification Results")
    plt.tight_layout()


# 12. Confusion Matrix
def visualize_confusion_matrix(actual, predictions):
    actual = cp.asnumpy(actual)
    predictions = cp.asnumpy(predictions)

    matrix = confusion_matrix(
        actual, predictions, labels=range(10)
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(
        matrix,
        cmap="Blues",
        norm=PowerNorm(gamma=0.35)
    )

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Count")

    ax.set_title("Bag of Patches - Confusion Matrix")
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("Actual Digit")

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(range(10))
    ax.set_yticklabels(range(10))

    # Write values inside each cell
    max_value = matrix.max()

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]

            if value > max_value * 0.5:
                text_color = "white"
            else:
                text_color = "black"

            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                color=text_color,
                fontsize=10
            )

    plt.tight_layout()

    fig.savefig(
        "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )


# 13. Main program
def main():
    print("GPU devices:", cp.cuda.runtime.getDeviceCount())

    cp.random.seed(42)

    # Load MNIST dataset
    X_train, X_test, y_train, y_test = load_mnist()

    # Transfer to GPU and normalize pixels
    print("Transferring data to GPU...", flush=True)

    X_train = cp.asarray(
        X_train, dtype=cp.float32
    ) / 255.0

    X_test = cp.asarray(
        X_test, dtype=cp.float32
    ) / 255.0

    y_train = cp.asarray(y_train, dtype=cp.int32)
    y_test = cp.asarray(y_test, dtype=cp.int32)

    print("Training images:", X_train.shape)
    print("Testing images:", X_test.shape)

    # Sample training patches
    print("\nSampling patches...")

    all_patches = sample_patches(X_train)

    print("Sampled patches:", all_patches.shape)

    # Unsupervised learning
    print("\nTraining K-means...")

    centroids = kmeans(all_patches)

    print("Centroids:", centroids.shape)

    # Generate training histograms
    print("\nGenerating training histograms...")

    train_histograms = generate_histograms(
        X_train, centroids
    )

    print("Training histograms:", train_histograms.shape)

    # Generate testing histograms
    print("\nGenerating testing histograms...")

    test_histograms = generate_histograms(
        X_test, centroids
    )

    print("Testing histograms:", test_histograms.shape)

    # Classification
    print("\nRunning weighted KNN...")

    predictions = predict(
        test_histograms,
        train_histograms,
        y_train
    )

    # Evaluation
    correct = cp.sum(predictions == y_test)
    accuracy = cp.mean(predictions == y_test)

    print("\n--- Results ---")
    print(f"Correct: {correct.item()}/{len(y_test)}")
    print(f"Accuracy: {accuracy.item():.2%}")

    # Visualization
    visualize_centroids(centroids)

    visualize_predictions(
        X_test, y_test, predictions
    )

    visualize_confusion_matrix(
        y_test, predictions
    )

    draw_digit(
        centroids,
        train_histograms,
        y_train
    )


def preprocess_drawing(canvas):
    rows, cols = np.where(canvas > 0.1)

    if len(rows) == 0:
        return None

    # Remove unnecessary blank space
    digit = canvas[
        rows.min():rows.max() + 1,
        cols.min():cols.max() + 1
    ]

    # Resize while preserving aspect ratio
    scale = 20 / max(digit.shape)
    digit = zoom(digit, scale, order=1)

    # Place digit inside a 28x28 image
    image = np.zeros((28, 28), dtype=np.float32)

    h, w = digit.shape
    y = (28 - h) // 2
    x = (28 - w) // 2

    image[y:y+h, x:x+w] = digit

    # Center the digit using its center of mass
    cy, cx = center_of_mass(image)

    image = shift(
        image,
        (13.5 - cy, 13.5 - cx),
        order=1
    )

    return image


def draw_digit(centroids, train_histograms, y_train):
    canvas = np.zeros((28, 28), dtype=np.float32)

    drawing = False
    previous = None

    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    plt.subplots_adjust(bottom=0.2)

    ax_draw, ax_preview = axes

    drawing_image = ax_draw.imshow(
        canvas,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    preview_image = ax_preview.imshow(
        canvas.copy(),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax_draw.set_title("Draw a digit")
    ax_preview.set_title("Model input")

    ax_draw.axis("off")
    ax_preview.axis("off")

    # Brush coordinates
    yy, xx = np.indices(canvas.shape)

    # Draw a single brush stroke
    def paint(x, y):
        brush = np.exp(
            -((xx - x)**2 + (yy - y)**2) / 2
        )

        np.maximum(canvas, brush, out=canvas)

    # Mouse pressed
    def on_press(event):
        nonlocal drawing, previous

        if event.inaxes != ax_draw or event.button != 1:
            return

        drawing = True
        previous = (event.xdata, event.ydata)

        paint(*previous)

        drawing_image.set_data(canvas)
        fig.canvas.draw_idle()

    # Mouse moved
    def on_move(event):
        nonlocal previous

        if not drawing:
            return

        if event.inaxes != ax_draw:
            previous = None
            return

        x, y = event.xdata, event.ydata

        if previous is None:
            previous = (x, y)

        px, py = previous

        # Fill gaps between mouse positions
        distance = np.hypot(x - px, y - py)
        steps = max(2, int(distance * 3))

        for t in np.linspace(0, 1, steps):
            paint(
                px + (x - px) * t,
                py + (y - py) * t
            )

        previous = (x, y)

        drawing_image.set_data(canvas)
        fig.canvas.draw_idle()

    # Mouse released
    def on_release(event):
        nonlocal drawing, previous

        drawing = False
        previous = None

    # Predict the drawn digit
    def classify(event):
        processed = preprocess_drawing(canvas)

        if processed is None:
            return

        preview_image.set_data(processed)

        # Transfer image to GPU
        image = cp.asarray(
            processed[None, :, :],
            dtype=cp.float32
        )

        # Convert image into a spatial histogram
        histogram = spatial_histograms(
            image, centroids
        )

        # Predict using the existing trained model
        prediction = predict(
            histogram,
            train_histograms,
            y_train
        ).item()

        ax_preview.set_title(
            f"Prediction: {prediction}",
            fontsize=20,
            color="green"
        )

        print(f"Predicted digit: {prediction}")

        fig.canvas.draw_idle()

    # Clear canvas
    def clear(event):
        canvas.fill(0)

        drawing_image.set_data(canvas)
        preview_image.set_data(canvas)

        ax_preview.set_title("Model input")

        fig.canvas.draw_idle()

    # Buttons
    predict_button = Button(
        plt.axes([0.25, 0.05, 0.2, 0.07]),
        "Predict"
    )

    clear_button = Button(
        plt.axes([0.55, 0.05, 0.2, 0.07]),
        "Clear"
    )

    predict_button.on_clicked(classify)
    clear_button.on_clicked(clear)

    # Mouse events
    fig.canvas.mpl_connect(
        "button_press_event", on_press
    )

    fig.canvas.mpl_connect(
        "motion_notify_event", on_move
    )

    fig.canvas.mpl_connect(
        "button_release_event", on_release
    )

    plt.show(block=True)


if __name__ == "__main__":
    main()
