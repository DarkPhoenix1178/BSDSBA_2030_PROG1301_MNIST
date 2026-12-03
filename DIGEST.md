# Handwritten digit recognition on MNIST: three approaches

## Summary

We classified MNIST digits with a perceptron, a bag of patches with clustering, and a Pandemonium architecture.

| | Perceptron | Bag of patches | Pandemonium |
|---|---|---|---|
| Test accuracy (10,000 images) | 88.05% | 98.26% | 98.09% |
| Training images | 60,000 | 60,000 | 50,000 (10,000 held for validation) |
| What is learned | one weight per pixel per digit | 256 patch "words" | 2,000 feature detectors and their weights |
| How it decides | highest weighted pixel sum | vote of the 3 most similar training images | loudest of 10 weighted sums of detector outputs |
| What you can trace | which pixels count for a digit | which training images voted | which detectors pushed toward a digit |

Bag of patches and Pandemonium are far ahead of the perceptron. The 0.17-point gap between those two is too small to rank them: their training sets differ and each figure comes from a single run.

**How the figures were obtained.** The Pandemonium figure is from `pandemonium architecture/final_model.py`. For the other two, we ran the submitted scripts unchanged on the repository's MNIST files. Bag of patches was run on CPU with numpy standing in for CuPy, so a GPU run may differ slightly. The perceptron figure is for a fresh 15-epoch training run (see its notes).

## 1. Perceptron (`perceptron.py`)

**Method.** Each digit has a weight for each of the 784 pixels, plus a bias. The prediction is the digit with the highest score. After a wrong prediction, the image is added to the true digit's weights and subtracted from the guessed digit's. Training runs for 15 epochs.

**Results.** Accuracy during training rose from 84.9% in the first epoch to 88.8% in the fifteenth. A fresh 15-epoch model scores **88.05%** on test.

**Notes.**
- The script as written prints 89.11%. Its learning-rate loop keeps training the same weights from one rate to the next, so that figure follows many more than 15 epochs, and the rates are not compared independently.
- Starting from zero weights, the learning rate only rescales the weights. Fresh runs at 0.002 and 0.01 both scored 88.05%.
- The model and training use numpy. Data loading uses TensorFlow's MNIST helper and the plots use matplotlib.

## 2. Bag of patches and clustering (`bags-to-batches/`)

**Method.**
1. Cut images into overlapping 7×7 patches.
2. Group sampled patches into 256 clusters with k-means. The cluster centres form a visual vocabulary.
3. Describe each image by how often each visual word appears, over the whole image and in each of four quarters.
4. Classify with the 3 nearest training images, closer ones counting more.

**Tuning.** `tuner.py` tried all 1,925 combinations of patch size, cluster count, stride and k-means iterations, using 12,000 training and 1,500 validation images. The best validation accuracy was 98.47% (patch 7, 256 clusters, stride 1; 6 and 20 iterations tied). Stride mattered strongly: mean accuracy fell from 94.3% at stride 1 to 69.9% at stride 5.

**Result.** **98.26%** on test (174 wrong).

## 3. Pandemonium (`pandemonium architecture/Pandemonium.py`)

Based on Selfridge, *Pandemonium: A Paradigm for Learning*.

### Method

| Level | Role |
|---|---|
| Data demons | hold the 784 pixels |
| Subdemons | feature detectors on fixed rectangles, each giving a value from 0 to 1 |
| Cognitive demons | one per digit, a weighted sum of all subdemon outputs (its "shriek") |
| Decision demon | picks the loudest shriek |

Subdemon kinds compare the average ink in rectangles: `density` (how much ink), `greater` (A more than B), `equal` (A about the same as B) and `max` (A the darkest of three). The model uses only numpy and standard Python.

**Selection.** Each generation drops the least useful subdemons and refills the pool with mutated copies of survivors (rectangle edges shifted) or conjugates (two survivors joined by a logic function from the paper's Table 1).

### Learning method

| Method, same 300 subdemons | Validation accuracy | Training time |
|---|---|---|
| Hill-climbing, 5,000 images (the paper's method) | 89.0% | 86 s |
| Gradient descent, 5,000 images | 91.0% | under 1 s |
| Gradient descent, 50,000 images | 94.6% | 1.4 s |

Times exclude computing the subdemon outputs. We used gradient descent for the final model. Graph: [methods](pandemonium%20architecture/results/1_learning_method/methods.png).

### Choosing the settings

We changed one setting at a time from a 300-subdemon baseline (94.8%), with three random seeds each, on validation data. The number of subdemons mattered most (87.3% at 50, 97.2% at 2,000), then training set size and subdemon kinds. Graphs: [configuration study](pandemonium%20architecture/results/2_configuration_study/).

| Final setting | Value |
|---|---|
| Subdemons | 2,000 (`greater`, `equal`, `max`) |
| Sharpness / bell width | 20 / 0.2 |
| Largest rectangle side | 10 pixels |
| Gradient descent | learning rate 0.05, 20 epochs |
| Selection | 5 generations, dropping 40% each |

### Results

| Set | Accuracy | Wrong |
|---|---|---|
| Training | 99.87% | 67 of 50,000 |
| Validation | 97.81% | 219 of 10,000 |
| Test | 98.09% | 191 of 10,000 |

A repeat run with the same seed gave identical figures.

- **Common mistakes** (validation): 9 read as 7 (12 times), then 4 as 9, 5 as 3 and 7 as 9 (10 each).
- **Confidence:** when ranked by how far the winning demon outshouts the next, the least confident fifth of validation images is 90.0% accurate and the two most confident fifths are 100%.
- **Tracing:** the winner's lead splits exactly into one share per subdemon, showing which detectors drove a decision. See [model inspection](pandemonium%20architecture/results/3_model_inspection/).

### Robustness

The model was trained on clean digits and tested on distorted copies of the test images.

| Distortion | Rotated | Sheared | Resized | All three |
|---|---|---|---|---|
| Mild (±15°, ±0.25, 0.7 to 1.2×) | 97.05% | 97.76% | 92.75% | 90.51% |
| Extreme (±45°, ±0.6, 0.5 to 1.4×) | 81.91% | 95.33% | 81.14% | 61.76% |

Size changes are especially damaging. The likely reason is that each detector looks at a fixed place. In a separate test with 300-subdemon models, `density` detectors were the most fragile under resizing, but removing them did not solve the problem. Some extreme images are also cut off or hard to read. Graphs: [robustness](pandemonium%20architecture/results/4_robustness/). We did not run these tests on the other two classifiers.

### Differences from the paper and limits

- Selfridge's example task was Morse code. The rectangle detectors for digit images are our design.
- Gradient descent replaces hill-climbing in the final model.
- A subdemon's worth also accounts for how much its output varies.
- We did not build the paper's control demons, competing pandemoniums or unsupervised learning.
- The best values for subdemon count, learning rate and drop fraction were the largest tried, so they may not be optimal.
- Selection added about 0.9 points with gradient descent. With hill-climbing it showed no gain.
- The test images were reused, distorted, for the robustness checks. No model choice was changed as a result.

## Running the code

| Command | Needs | Does |
|---|---|---|
| `python perceptron.py` | numpy, matplotlib, TensorFlow | trains and plots the perceptron |
| `python bags-to-batches/clustering.py` | CuPy and an NVIDIA GPU, scikit-learn, SciPy, matplotlib | bag of patches, with a drawing window |
| `python bags-to-batches/tuner.py` | as above | settings search |
| `python "pandemonium architecture/final_model.py"` | numpy | trains and scores the final Pandemonium |
| `python "pandemonium architecture/analyze.py"` | numpy, matplotlib, the saved model | confusion matrix, confidence, traces |
| `python "pandemonium architecture/experiments.py"` | numpy, matplotlib | Pandemonium settings study |
| `python "pandemonium architecture/distortion_test.py"` (add `--extreme`) | numpy, matplotlib, the saved model | distortion tests |
