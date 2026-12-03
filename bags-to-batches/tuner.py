import cupy as cp
import numpy as np
import itertools
import random
import time
import csv

from pathlib import Path
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, BoundaryNorm

import clustering as model


# SEARCH SETTINGS
PATCH_SIZES = [3, 5, 7, 9, 11, 13, 15]
CLUSTERS = [32, 64, 128, 256, 512]
STRIDES = [1, 2, 3, 4, 5]
ITERATIONS = [1, 2, 3, 4, 5, 6, 8, 10, 20, 30, 50]

MAX_TRIALS = 1925
RUN_FINAL = False

TRAIN_SIZE = 12000
VALIDATION_SIZE = 1500
SAMPLE_PATCHES = 30000

RESULTS_FILE = Path("mnist_tuning_v1.csv")

FIELDS = [
    "patch_size",
    "K",
    "stride",
    "iterations",
    "accuracy",
    "seconds"
]


# 1. Generate configurations
def generate_configurations():
    configurations = list(itertools.product(
        PATCH_SIZES,
        CLUSTERS,
        STRIDES,
        ITERATIONS
    ))

    random.Random(42).shuffle(configurations)

    baseline = (7, 128, 3, 30)

    if baseline in configurations:
        configurations.remove(baseline)
        configurations.insert(0, baseline)

    return configurations[:MAX_TRIALS]


# 2. Test one configuration
def run_trial(config, X_train, y_train, X_val, y_val,
              sample_count):

    patch_size, K, stride, iterations = config

    model.PATCH_SIZE = patch_size
    model.STRIDE = stride
    model.SAMPLE_PATCHES = sample_count

    cp.random.seed(42)
    cp.cuda.Stream.null.synchronize()

    start = time.perf_counter()

    # Sample patches
    print("\nSampling patches...", flush=True)
    patches = model.sample_patches(X_train)

    # Learn visual vocabulary
    print("Training K-means...", flush=True)

    centroids = model.kmeans(
        patches,
        K=K,
        iterations=iterations
    )

    # Generate features
    print("\nGenerating training histograms...", flush=True)

    train_histograms = model.generate_histograms(
        X_train, centroids
    )

    print("\nGenerating validation histograms...", flush=True)

    val_histograms = model.generate_histograms(
        X_val, centroids
    )

    # Classification
    print("\nRunning KNN...", flush=True)

    predictions = model.predict(
        val_histograms,
        train_histograms,
        y_train,
        k=3
    )

    accuracy = cp.mean(
        predictions == y_val
    ).item()

    cp.cuda.Stream.null.synchronize()

    elapsed = time.perf_counter() - start

    return accuracy, elapsed


# 3. Load previous experiments
def load_results():
    results = {}

    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, newline="") as file:
            for row in csv.DictReader(file):
                config = (
                    int(row["patch_size"]),
                    int(row["K"]),
                    int(row["stride"]),
                    int(row["iterations"])
                )

                results[config] = (
                    float(row["accuracy"]),
                    float(row["seconds"])
                )

    return results


# 4. Save completed experiment
def save_result(config, accuracy, elapsed):
    new_file = (
        not RESULTS_FILE.exists()
        or RESULTS_FILE.stat().st_size == 0
    )

    with open(RESULTS_FILE, "a", newline="") as file:
        writer = csv.writer(file)

        if new_file:
            writer.writerow(FIELDS)

        writer.writerow([
            *config,
            accuracy,
            elapsed
        ])


# 5. Format time
def format_time(seconds):
    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


# 6. Display progress
def display_progress(completed, total):
    percentage = completed / total
    width = 40

    filled = int(width * percentage)

    bar = "#" * filled + "-" * (width - filled)

    print(
        f"[{bar}] {percentage:.2%} "
        f"({completed}/{total})",
        flush=True
    )


# 7. Display rankings
def display_results(results):
    ranked = sorted(
        results.items(),
        key=lambda item: (
            -item[1][0], item[1][1]
        )
    )

    print("\n" + "=" * 76)
    print("HYPERPARAMETER SEARCH RESULTS")
    print("=" * 76)

    print(
        f"{'Rank':<6}"
        f"{'Patch':<8}"
        f"{'K':<8}"
        f"{'Stride':<8}"
        f"{'Iter':<8}"
        f"{'Accuracy':<12}"
        f"{'Time (s)':<12}"
    )

    for rank, (config, result) in enumerate(ranked, 1):
        patch, K, stride, iterations = config
        accuracy, elapsed = result

        print(
            f"{rank:<6}"
            f"{patch:<8}"
            f"{K:<8}"
            f"{stride:<8}"
            f"{iterations:<8}"
            f"{accuracy:<12.2%}"
            f"{elapsed:<12.2f}"
        )

    return ranked[0][0]


def visualize_results(results):
    if not results:
        return

    configs = np.array(list(results.keys()))

    accuracies = np.array([
        result[0] * 100 for result in results.values()
    ])

    times = np.array([
        result[1] for result in results.values()
    ])

    # ==========================================
    # FIGURE 1: STATISTICAL ANALYSIS
    # ==========================================

    fig, axes = plt.subplots(
        2, 3, figsize=(18, 10),
        layout="constrained"
    )

    parameters = [
        "Patch Size",
        "Number of Clusters (K)",
        "Stride",
        "Iterations"
    ]

    for i, name in enumerate(parameters):
        ax = axes.flat[i]

        values = np.unique(configs[:, i])

        means = []
        maximums = []

        for value in values:
            mask = configs[:, i] == value

            means.append(accuracies[mask].mean())
            maximums.append(accuracies[mask].max())

        ax.scatter(
            configs[:, i],
            accuracies,
            alpha=0.25,
            color="gray",
            label="Individual Trials"
        )

        ax.plot(
            values,
            means,
            marker="o",
            color="royalblue",
            label="Mean Accuracy"
        )

        ax.plot(
            values,
            maximums,
            marker="s",
            color="seagreen",
            label="Best Accuracy"
        )

        ax.set_title(f"{name} vs Accuracy")
        ax.set_xlabel(name)
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(values)
        ax.grid(alpha=0.2)
        ax.legend()

    # Execution time vs accuracy
    ax = axes.flat[4]

    scatter = ax.scatter(
        times,
        accuracies,
        c=configs[:, 0],
        cmap="viridis",
        alpha=0.8,
        s=50
    )

    ax.set_title("Execution Time vs Accuracy")
    ax.set_xlabel("Execution Time (s)")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.2)

    fig.colorbar(
        scatter, ax=ax, label="Patch Size"
    )

    # Top 10 configurations
    ax = axes.flat[5]

    ranked = sorted(
        results.items(),
        key=lambda item: (
            -item[1][0], item[1][1]
        )
    )[:10][::-1]

    labels = []
    scores = []

    for config, result in ranked:
        patch, K, stride, iterations = config

        labels.append(
            f"P={patch}, K={K}, S={stride}, I={iterations}"
        )

        scores.append(result[0] * 100)

    bars = ax.barh(
        labels, scores, color="royalblue"
    )

    bars[-1].set_color("seagreen")

    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_xlim(0, 110)

    ax.set_title("Top 10 Configurations")
    ax.set_xlabel("Accuracy (%)")
    ax.grid(axis="x", alpha=0.2)

    fig.suptitle(
        "MNIST Hyperparameter Analysis",
        fontsize=20,
        fontweight="bold"
    )

    fig.savefig(
        "mnist_tuning_analysis.png",
        dpi=300
    )

    # ==========================================
    # PREPARE DATA FOR CONTOUR AND 3D PLOTS
    # ==========================================

    # Keep the best result across iteration counts
    grouped = {}

    for config, result in results.items():
        patch, K, stride, iterations = config
        accuracy, elapsed = result

        key = (patch, K, stride)

        if key not in grouped or accuracy > grouped[key]:
            grouped[key] = accuracy

    configs = np.array(list(grouped.keys()))

    accuracy = np.array(
        list(grouped.values())
    ) * 100

    patches = configs[:, 0]
    clusters = configs[:, 1]
    strides = configs[:, 2]

    # Logarithmic spacing for K
    log_clusters = np.log2(clusters)

    unique_patches = np.unique(patches)
    unique_clusters = np.unique(clusters)
    unique_strides = np.unique(strides)

    best = np.argmax(accuracy)
    best_stride = strides[best]

    vmin = accuracy.min()
    vmax = max(accuracy.max(), vmin + 0.01)

    accuracy_norm = Normalize(vmin, vmax)

    levels = np.linspace(vmin, vmax, 40)

    # ==========================================
    # FIGURE 2: CONTOUR PLOTS
    # ==========================================

    fig, axes = plt.subplots(
        1,
        len(unique_strides),
        figsize=(5 * len(unique_strides), 5),
        squeeze=False,
        layout="constrained"
    )

    for ax, stride in zip(axes.flat, unique_strides):
        mask = strides == stride

        x = patches[mask]
        y = log_clusters[mask]
        z = accuracy[mask]

        coordinates = np.column_stack((x, y))

        # Check whether contour interpolation is possible
        if len(x) >= 3 and np.linalg.matrix_rank(
            coordinates - coordinates.mean(axis=0)
        ) == 2:

            ax.tricontourf(
                x, y, z,
                levels=levels,
                cmap="viridis",
                norm=accuracy_norm
            )

            ax.tricontour(
                x, y, z,
                levels=levels[::5],
                colors="white",
                linewidths=0.4,
                alpha=0.4
            )

        # Actual experimental measurements
        ax.scatter(
            x, y,
            c=z,
            cmap="viridis",
            norm=accuracy_norm,
            edgecolors="black",
            s=30
        )

        local_best = np.argmax(z)

        ax.scatter(
            x[local_best],
            y[local_best],
            color="red",
            marker="*",
            edgecolors="white",
            s=200,
            zorder=5
        )

        ax.set_title(
            f"Stride = {stride}\n"
            f"Best: {z[local_best]:.2f}%"
        )

        ax.set_xlabel("Patch Size")
        ax.set_ylabel("Number of Clusters (K)")

        ax.set_xticks(unique_patches)

        ax.set_yticks(
            np.log2(unique_clusters),
            unique_clusters
        )

    fig.colorbar(
        plt.cm.ScalarMappable(
            cmap="viridis",
            norm=accuracy_norm
        ),
        ax=axes.ravel().tolist(),
        label="Accuracy (%)"
    )

    fig.suptitle(
        "Hyperparameter Accuracy Contours",
        fontsize=18,
        fontweight="bold"
    )

    fig.savefig(
        "mnist_contour.png",
        dpi=300
    )

    # ==========================================
    # FIGURE 3: 3D OPTIMIZATION LANDSCAPE
    # ==========================================

    fig = plt.figure(
        figsize=(14, 10),
        layout="constrained"
    )

    ax = fig.add_subplot(111, projection="3d")

    # Surface for the best-performing stride
    mask = strides == best_stride

    coordinates = np.column_stack((
        patches[mask],
        log_clusters[mask]
    ))

    if mask.sum() >= 3 and np.linalg.matrix_rank(
        coordinates - coordinates.mean(axis=0)
    ) == 2:

        ax.plot_trisurf(
            patches[mask],
            log_clusters[mask],
            accuracy[mask],
            cmap="viridis",
            norm=accuracy_norm,
            alpha=0.40,
            linewidth=0.2,
            antialiased=True
        )

    # Discrete colors for stride
    stride_cmap = plt.get_cmap(
        "plasma", len(unique_strides)
    )

    stride_indices = np.searchsorted(
        unique_strides, strides
    )

    stride_norm = BoundaryNorm(
        np.arange(len(unique_strides) + 1) - 0.5,
        stride_cmap.N
    )

    scatter = ax.scatter(
        patches,
        log_clusters,
        accuracy,
        c=stride_indices,
        cmap=stride_cmap,
        norm=stride_norm,
        s=65,
        edgecolors="black",
        depthshade=False
    )

    # Highlight the best actual measurement
    ax.scatter(
        patches[best],
        log_clusters[best],
        accuracy[best],
        color="red",
        marker="*",
        edgecolors="black",
        s=300,
        label=f"Best: {accuracy[best]:.2f}%"
    )

    # Only one colorbar: stride
    colorbar = fig.colorbar(
        scatter,
        ax=ax,
        shrink=0.6,
        pad=0.1,
        ticks=np.arange(len(unique_strides))
    )

    colorbar.set_ticklabels(unique_strides)
    colorbar.set_label("Stride")

    ax.set_xlabel("Patch Size", labelpad=10)
    ax.set_ylabel("Number of Clusters (K)", labelpad=10)
    ax.set_zlabel("Accuracy (%)", labelpad=10)

    ax.set_xticks(unique_patches)

    ax.set_yticks(
        np.log2(unique_clusters),
        unique_clusters
    )

    ax.set_title(
        "3D Hyperparameter Optimization Landscape\n"
        f"Surface: Stride = {best_stride}",
        fontsize=16,
        fontweight="bold"
    )

    ax.view_init(elev=25, azim=-135)

    ax.legend()

    fig.savefig(
        "mnist_3d.png",
        dpi=300
    )

    plt.show()


# 8. Main program
def main():
    print(
        "GPU devices:",
        cp.cuda.runtime.getDeviceCount()
    )

    # Load cached MNIST dataset
    print("Loading MNIST...", flush=True)

    X, X_test, y, y_test = model.load_mnist()

    indices = np.arange(len(X))

    # Separate training and validation
    train_idx, val_idx = train_test_split(
        indices,
        test_size=5000,
        random_state=42,
        stratify=y
    )

    # Smaller training subset for tuning
    train_idx, _ = train_test_split(
        train_idx,
        train_size=TRAIN_SIZE,
        random_state=42,
        stratify=y[train_idx]
    )

    # Smaller validation subset
    val_idx, _ = train_test_split(
        val_idx,
        train_size=VALIDATION_SIZE,
        random_state=42,
        stratify=y[val_idx]
    )

    # Transfer to GPU
    print("Transferring data to GPU...", flush=True)

    X_train = cp.asarray(
        X[train_idx], dtype=cp.float32
    ) / 255

    X_val = cp.asarray(
        X[val_idx], dtype=cp.float32
    ) / 255

    y_train = cp.asarray(
        y[train_idx], dtype=cp.int32
    )

    y_val = cp.asarray(
        y[val_idx], dtype=cp.int32
    )

    # Load experiment configurations
    configurations = generate_configurations()
    results = load_results()

    total = len(configurations)

    if total == 0:
        print("No configurations selected.")
        return

    completed = sum(
        config in results for config in configurations
    )

    print("\n" + "=" * 60)
    print("MNIST HYPERPARAMETER SEARCH")
    print("=" * 60)

    print("Configurations:", total)
    print("Training images:", len(X_train))
    print("Validation images:", len(X_val))
    print("Sampled patches:", SAMPLE_PATCHES)
    print("Previously completed:", completed)

    display_progress(completed, total)

    search_start = time.perf_counter()

    # Automatic testing
    for i, config in enumerate(configurations, start=1):

        print("\n" + "=" * 60)
        print(f"EXPERIMENT {i}/{total}")
        print("=" * 60)

        if config in results:
            print("Skipping completed:", config)
            continue

        patch, K, stride, iterations = config

        print(f"Patch size: {patch} x {patch}")
        print(f"Clusters:   {K}")
        print(f"Stride:     {stride}")
        print(f"Iterations: {iterations}")

        # Run experiment
        accuracy, elapsed = run_trial(
            config,
            X_train,
            y_train,
            X_val,
            y_val,
            SAMPLE_PATCHES
        )

        # Save experiment immediately
        results[config] = (accuracy, elapsed)

        save_result(config, accuracy, elapsed)

        # Calculate progress
        completed_results = {
            c: results[c]
            for c in configurations
            if c in results
        }

        completed = len(completed_results)

        average_time = sum(
            result[1]
            for result in completed_results.values()
        ) / completed

        remaining = total - completed
        estimated_time = remaining * average_time

        best_config = max(
            completed_results,
            key=lambda c: (
                completed_results[c][0],
                -completed_results[c][1]
            )
        )

        best_accuracy = completed_results[best_config][0]

        total_elapsed = time.perf_counter() - search_start

        # Display experiment results
        print("\n--- EXPERIMENT RESULTS ---")

        print(f"Accuracy:        {accuracy:.2%}")
        print(f"Execution time:  {elapsed:.2f}s")
        print(f"Best accuracy:   {best_accuracy:.2%}")
        print(f"Best config:     {best_config}")
        print(f"Average time:    {average_time:.2f}s")

        print(
            f"Elapsed time:    "
            f"{format_time(total_elapsed)}"
        )

        print(
            f"Estimated time:  "
            f"{format_time(estimated_time)} remaining"
        )

        print()

        display_progress(completed, total)

    # Select best configuration
    current_results = {
        config: results[config]
        for config in configurations
    }

    best = display_results(current_results)

    print("\n" + "=" * 60)
    print("BEST CONFIGURATION")
    print("=" * 60)

    print("Patch size:", best[0])
    print("K:", best[1])
    print("Stride:", best[2])
    print("Iterations:", best[3])

    print(
        f"Validation accuracy: "
        f"{current_results[best][0]:.2%}"
    )

    print(
        f"Total search time: "
        f"{format_time(time.perf_counter() - search_start)}"
    )

    print("Results saved to:", RESULTS_FILE.resolve())

    if not RUN_FINAL:
        visualize_results(current_results)
        return

    # Final evaluation with full MNIST
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)

    print("Training images: 60000")
    print("Testing images: 10000")

    # Release tuning arrays
    del X_train, X_val, y_train, y_val

    cp.get_default_memory_pool().free_all_blocks()

    X_full = cp.asarray(X, dtype=cp.float32) / 255
    y_full = cp.asarray(y, dtype=cp.int32)

    X_test = cp.asarray(
        X_test, dtype=cp.float32
    ) / 255

    y_test = cp.asarray(
        y_test, dtype=cp.int32
    )

    accuracy, elapsed = run_trial(
        best,
        X_full,
        y_full,
        X_test,
        y_test,
        100000
    )

    print("\n" + "=" * 60)
    print("FINAL MNIST RESULTS")
    print("=" * 60)

    print(f"Test accuracy:  {accuracy:.2%}")
    print(f"Execution time: {elapsed:.2f}s")
    visualize_results(current_results)


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\n\nExperiment interrupted.")
        print("Completed experiments have been saved.")
        print("Rerun tuner.py to resume.")