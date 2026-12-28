# Melanoma Detection

**Teaching a computer to tell nine skin conditions apart**

Melanoma is a dangerous skin cancer, and finding it early saves lives. This notebook trains a neural network on about 2,357 photos of nine skin conditions.

## Contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [Architecture](#architecture)
- [High-level design](#high-level-design)
- [Low-level design](#low-level-design)
- [Design decisions](#design-decisions)
- [How to run](#how-to-run)
- [Where to start reading](#where-to-start-reading)
- [Known limits](#known-limits)
- [Glossary](#glossary)

## The problem

Melanoma causes about 75% of skin cancer deaths, and finding it early saves lives. Telling it from harmless spots by eye is difficult and takes a specialist's time.

The training photos bring a problem of their own: there are only about 2,357 for nine conditions, and some conditions have far fewer than others.

## The solution

Train a neural network to sort photos into nine conditions, in three rounds. Each round tries to fix what went wrong before:

1. **A plain network**, to see where we stand. It scored low.
2. **Changed photos** (flipped, turned, zoomed), so that it cannot learn single photos by heart. This did not help enough.
3. **Balanced data:** 500 extra photos for every condition, and longer training.

This is a course project and not a medical tool.

## Architecture

```mermaid
flowchart LR
    n_img["Photos<br/>ISIC data set"]
    n_load["Load<br/>80 / 20"]
    n_m1["Model 1<br/>first try"]
    n_m2["Model 2<br/>turned photos"]
    n_bal["Balance<br/>500 more each"]
    n_m3["Model 3<br/>balanced data"]
    n_eval["Compare<br/>two curves"]
    n_img --> n_load
    n_load --> n_m1
    n_load --> n_m2
    n_load --> n_bal
    n_bal --> n_m3
    n_m1 --> n_eval
    n_m2 --> n_eval
    n_m3 --> n_eval
```

## High-level design

### Main parts

| Part | What it is responsible for | Code |
|---|---|---|
| **Photos** | Nine folders, one per condition. |  |
| **Load** | Learn on most photos, check on the rest. | [`Saket_Gupta_nn.ipynb`](Saket_Gupta_nn.ipynb) |
| **Model 1** | A plain network, scores low. | [`Saket_Gupta_nn.ipynb`](Saket_Gupta_nn.ipynb) |
| **Model 2** | Changes photos while learning. | [`Saket_Gupta_nn.ipynb`](Saket_Gupta_nn.ipynb) |
| **Balance** | Adds photos to every class. | [`Saket_Gupta_nn.ipynb`](Saket_Gupta_nn.ipynb) |
| **Model 3** | Trained longer on the larger set. | [`Saket_Gupta_nn.ipynb`](Saket_Gupta_nn.ipynb) |
| **Compare** | Learning score against check score. | [`Saket_Gupta_nn.ipynb`](Saket_Gupta_nn.ipynb) |

### Layers

| Layer | Purpose | Where |
|---|---|---|
| The project | Everything is in one notebook | [`Saket_Gupta_nn.ipynb`](Saket_Gupta_nn.ipynb) |

### Tech stack

| Technology | Used for |
|---|---|
| Jupyter Notebook | Code, results and notes together |
| TensorFlow / Keras | Builds and trains the network |
| Augmentor | Makes changed copies of photos |
| matplotlib | Charts of the learning progress |

## Low-level design

### Step by step: the notebook from top to bottom

1. Load the photos at 180 x 180 dots in groups of 32.
2. Train a first network for 20 rounds; it scores low.
3. Turn and change photos while learning; the notes say this did not help.
4. Count the photos per class; they are very uneven.
5. Set check photos aside first, then add 500 new photos per class.
6. Train again for up to 50 rounds.
7. Compare the learning and check scores.

### Network of the third model

```mermaid
flowchart LR
    A[Photo 180 x 180 x 3] --> B[Conv 32] --> C[Conv 64] --> D[Conv 128] --> E[Conv 256] --> F[Dense 128] --> G[Dense 64] --> H[9 conditions, softmax]
```

Dropout follows each block: 0.25, and 0.5 after the last convolution.

### Training settings

| Setting | Value |
|---|---|
| Groups of photos | 32 |
| Optimiser | Adam. Learning slows down when the check score stops improving for 5 rounds |
| Rounds | 20 for models 1 and 2, up to 50 for model 3 |
| Changes to photos (model 2) | Flip, turn, zoom, contrast |
| Added photos (model 3) | 500 per condition with Augmentor |

### The order that matters

Check photos are set aside **first**, and only the rest are copied and changed. In the other order, a turned copy of a check photo would be used for learning, and the score would look much too good.

## Design decisions

| Decision | Why |
|---|---|
| Set check photos aside before making copies | Otherwise a turned copy of a check photo is used for learning, and the score looks too good |
| Balance the classes | A model that sees few examples of a class tends to ignore it |
| Slow the learning down when progress stops | Small steps find a better answer at the end |

## How to run

```bash
pip install notebook tensorflow Augmentor pandas matplotlib
jupyter notebook Saket_Gupta_nn.ipynb
```

The photos (the ISIC skin cancer set) are **not in the repository**. Put the folder next to the notebook, and adjust the path near the top if yours differs. A graphics card makes training much faster.

## Where to start reading

| File | What you will find |
|---|---|
| [`Saket_Gupta_nn.ipynb`](Saket_Gupta_nn.ipynb) | The work, from top to bottom |

## Known limits

- The last part must be run again. The 85% in the notes came from an older version that mixed copies into the check photos, so it is too high.
- The photos are not in the repository and must be downloaded separately.
- Overall accuracy is not enough for medicine. Missed melanomas matter most and are not measured here.

## Glossary

| Word | Meaning |
|---|---|
| **CNN** | A network that finds shapes in pictures |
| **Epoch** | One full pass through all learning photos |
| **Overfitting** | Learning the photos by heart |
| **Underfitting** | Not learning enough |
| **Augmentation** | Making changed copies of photos |
| **Validation set** | Photos used only to check |
| **Dropout** | Switching off random parts while learning, to avoid learning by heart |
| **Class imbalance** | Some conditions have far more photos than others |
