# Deep Learning: Skin Lesion Classification on DermaMNIST

![Project Banner](path/to/banner_image.png)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Section 1: CNN from Scratch](#section-1-cnn-from-scratch)
3. [Section 2: Transfer Learning (ResNet18)](#section-2-transfer-learning-resnet18)
4. [Section 3: Vision Transformer (ViT)](#section-3-vision-transformer-vit)
5. [Final Comparison & Recommendations](#final-comparison--recommendations)
6. [Results](#results)

---

## Project Overview

This project investigates and compares three distinct deep learning paradigms for the task of **skin lesion classification** using the [DermaMNIST](https://medmnist.com/) dataset — a standardised benchmark derived from the HAM10000 collection and part of the MedMNIST suite.

### Dataset: DermaMNIST (Skin Cancer MNIST)

| Property | Details |
|---|---|
| Modality | Dermatoscopy |
| Classes | 7 (actinic keratoses, basal cell carcinoma, benign keratosis, dermatofibroma, melanoma, melanocytic nevi, vascular lesions) |
| Image size | 28 × 28 × 3 (RGB) |
| Train / Val / Test split | 7,007 / 1,003 / 2,005 |
| Task | Multi-class classification |

### Goal

The central objective is to **compare three architectures** on their ability to generalise to the DermaMNIST classification task:

1. **Custom CNNs built from scratch** — exploring progressive regularisation and architectural improvements.
2. **Transfer Learning with ResNet18** — leveraging ImageNet pre-trained weights via feature extraction and fine-tuning.
3. **Vision Transformers (ViT)** — applying attention-based, patch-level modelling as an alternative to convolutional inductive biases.

![Architecture Overview](path/to/architecture_overview.png)

---

## Section 1: CNN from Scratch

### 1.1 Motivation

Training a convolutional network from scratch on DermaMNIST provides a controlled baseline that makes the contribution of each added component fully interpretable. Each step in the evolution below was evaluated against the previous version to isolate its effect.

### 1.2 Model Evolution

#### Baseline

The baseline architecture stacks successive convolutional blocks (Conv2d → ReLU → MaxPool) followed by fully-connected layers. It establishes the lower-bound performance against which all subsequent improvements are measured.

![Baseline CNN Architecture](path/to/baseline_cnn.png)

#### Step 1 — Batch Normalisation

Batch Normalisation (BN) is inserted after every convolutional layer, normalising feature maps across the mini-batch:

$$\hat{x}^{(k)} = \frac{x^{(k)} - \mu_\mathcal{B}}{\sqrt{\sigma^2_\mathcal{B} + \epsilon}}$$

where $\mu_\mathcal{B}$ and $\sigma^2_\mathcal{B}$ are the batch mean and variance. BN accelerates training, acts as a mild regulariser, and reduces sensitivity to weight initialisation.

#### Step 2 — Weight Decay

$L_2$ regularisation (weight decay) is added to the optimiser to penalise large weights and reduce overfitting. Two values are explored:

- $\lambda = 1 \times 10^{-3}$
- $\lambda = 1 \times 10^{-4}$

The regularised loss becomes:

$$\mathcal{L}_{\text{reg}} = \mathcal{L}_{\text{CE}} + \lambda \sum_{l} \|\mathbf{W}^{(l)}\|^2_F$$

#### Step 3 — Dropout

Dropout is applied to the fully-connected layers to prevent co-adaptation of neurons. Two dropout schedules are explored:

- **Uniform dropout** at $p = 0.5$ across all FC layers.
- **Graduated dropout** transitioning from $p = 0.2$ in earlier layers to $p = 0.7$ in the final layer, providing lighter regularisation near the feature extractor and stronger regularisation near the classifier head.

#### Step 4 — Layer Normalisation

Layer Normalisation (LN) is evaluated as an alternative to Batch Normalisation. Unlike BN, LN normalises across the feature dimension of each individual sample, making it batch-size agnostic:

$$\hat{x}_i = \frac{x_i - \mu_i}{\sqrt{\sigma^2_i + \epsilon}}$$

This is particularly relevant for smaller batch sizes and was tested to compare convergence behaviour against BN.

#### Step 5 — Filter Configuration Experiments

A range of filter configurations and channel widths are explored to identify the best capacity-to-overfitting trade-off:

- **Channel scaling**: channel counts swept from **16 up to 1024** across the convolutional backbone.
- **Bottleneck layers**: $1 \times 1$ convolutions used to reduce and then expand channel dimensionality, minimising parameter count while preserving representational power.

![Filter Configuration Experiments](path/to/filter_configs.png)

### 1.3 Learning Rate Scheduling

All CNN-from-scratch experiments use the `ReduceLROnPlateau` scheduler. The learning rate is reduced by a multiplicative factor $\gamma$ when the monitored validation metric (e.g., validation loss) has not improved for `patience` epochs:

$$\eta_{t+1} = \gamma \cdot \eta_t \quad \text{if no improvement for } p \text{ epochs}$$

This adaptive strategy prevents premature convergence and avoids large oscillations in the loss landscape near local minima.

---

## Section 2: Transfer Learning (ResNet18)

### 2.1 Background

ResNet18 is a residual network pre-trained on ImageNet (1.2 M images, 1,000 classes). Its residual connections address the vanishing gradient problem through identity skip connections:

$$\mathbf{y} = \mathcal{F}(\mathbf{x}, \{W_i\}) + \mathbf{x}$$

Transferring this knowledge to DermaMNIST exploits low-level features (edges, textures) already encoded in the convolutional backbone.

![ResNet18 Architecture](path/to/resnet18_architecture.png)

### 2.2 Feature Extraction

In the **feature extraction** regime, the ResNet18 backbone is completely **frozen** (all parameters set to `requires_grad = False`). Only the **classifier head** — a newly initialised fully-connected layer matching the 7-class output dimension — is trained.

```
ResNet18 Backbone (frozen)
    └── FC Head (trainable) → 7-class output
```

This approach is effective when the source and target domains share substantial low-level features, and when the target dataset is small, as it avoids catastrophic overfitting.

### 2.3 Fine-Tuning

In the **fine-tuning** regime, after an initial warm-up of the classifier head, the **last two residual blocks** of the ResNet18 backbone are **unfrozen** and trained jointly with the head at a reduced learning rate. This allows the higher-level convolutional features to specialise to the texture and colour patterns of skin lesions:

```
ResNet18 Backbone
    ├── Layer 1 (frozen)
    ├── Layer 2 (frozen)
    ├── Layer 3 (unfrozen, low LR) ← fine-tuned
    ├── Layer 4 (unfrozen, low LR) ← fine-tuned
    └── FC Head (trainable)
```

### 2.4 Feature Extraction vs. Fine-Tuning

| Aspect | Feature Extraction | Fine-Tuning |
|---|---|---|
| Trainable params | Head only | Head + last 2 layers |
| Risk of overfitting | Low | Moderate |
| Convergence speed | Fast | Slower |
| Expected accuracy | Moderate | Higher |
| Best used when | Small dataset / similar domain | Enough data / target-specific features needed |

![Feature Extraction vs Fine-Tuning](path/to/fe_vs_ft_comparison.png)

---

## Section 3: Vision Transformer (ViT)

### 3.1 Architecture Overview

The Vision Transformer adapts the Transformer encoder — originally designed for NLP — to image data by treating an image as a **sequence of fixed-size patches**.

![ViT Architecture](path/to/vit_architecture.png)

#### Patch Embedding

Each input image of size $H \times W \times C$ is divided into $N$ non-overlapping patches of size $P \times P$:

$$N = \frac{H \times W}{P^2}$$

Each patch is linearly projected into a **192-dimensional latent space** via a learned embedding matrix $\mathbf{E} \in \mathbb{R}^{(P^2 \cdot C) \times D}$, where $D = 192$:

$$\mathbf{z}_0 = [\mathbf{x}^1_p \mathbf{E};\ \mathbf{x}^2_p \mathbf{E};\ \ldots;\ \mathbf{x}^N_p \mathbf{E}] + \mathbf{E}_{pos}$$

#### Class Token

A learnable **class token** $\mathbf{x}_{\text{cls}}$ is prepended to the sequence of patch embeddings. After passing through the Transformer encoder, the representation at the class token position is used for final classification:

$$\mathbf{y} = \text{MLP}_{\text{head}}\!\left(\mathbf{z}^0_L\right)$$

where $\mathbf{z}^0_L$ is the class token output of the final Transformer layer $L$.

#### Positional Embeddings

Since the Transformer has no inherent notion of spatial order, **learnable 1D positional embeddings** $\mathbf{E}_{pos} \in \mathbb{R}^{(N+1) \times D}$ are added to the patch embeddings, encoding position information for each patch (and the class token) in the sequence.

### 3.2 Multi-Head Self-Attention (MHSA)

The core of the Transformer encoder is the **Multi-Head Self-Attention** mechanism, which enables every patch to attend to every other patch, capturing **global dependencies** in a single layer:

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}$$

where $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ are the query, key, and value projections of the input, and $d_k$ is the dimension of each head. Multiple heads are run in parallel and their outputs concatenated:

$$\text{MHSA}(\mathbf{X}) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\,\mathbf{W}^O$$

### 3.3 Global vs. Local Receptive Fields

| Property | CNN (from scratch / ResNet) | Vision Transformer (ViT) |
|---|---|---|
| Receptive field | **Local** — grows layer-by-layer via convolutions | **Global** — every patch attends to all others from layer 1 |
| Inductive bias | Strong (translation equivariance, locality) | Weak (requires more data to learn spatial structure) |
| Long-range dependencies | Difficult; requires deep stacking | Naturally captured via self-attention |
| Parameter efficiency | High (weight sharing) | Moderate (scales with sequence length) |
| Interpretability | Feature maps, Grad-CAM | Attention rollout maps |

> **Key insight:** The global receptive field of ViT allows it to relate distant skin lesion features (e.g., asymmetry between opposite sides of a lesion) in a single attention step — something that would require many convolutional layers in a traditional CNN.

![Attention Maps](path/to/attention_maps.png)

---

## Final Comparison & Recommendations

### Summary

| Approach | Key Strengths | Key Limitations |
|---|---|---|
| **CNN from Scratch** | Full control; interpretable ablations; lightweight | Prone to overfitting; limited capacity on 28×28 images |
| **Transfer Learning (ResNet18)** | Strong pre-trained features; fast convergence; robust | Requires domain alignment; risk of negative transfer |
| **Vision Transformer (ViT)** | Global context; scalable; state-of-the-art potential | Data-hungry; computationally heavier; less inductive bias |

### Recommendations

1. **For production / clinical deployment** — favour **fine-tuned ResNet18** as it offers the best balance of accuracy, training stability, and computational cost on DermaMNIST's relatively small size.
2. **For research on limited data** — **CNN from scratch with BN + graduated Dropout + ReduceLROnPlateau** provides a well-regularised, interpretable baseline.
3. **For scaling to larger datasets** — **ViT** is the recommended path, as its global attention mechanism and scalability outperform CNNs when sufficient training data is available or when combined with self-supervised pre-training.

### Closing Remarks

This study demonstrates that no single architecture dominates across all evaluation axes. The choice of model depends on the interplay between dataset size, computational budget, interpretability requirements, and target accuracy. The progression from a hand-crafted CNN baseline to pre-trained transfer learning and finally to attention-based transformers reflects the broader trajectory of the deep learning field applied to medical imaging.

---

## Results

> **Note:** Replace the placeholder values below with your actual experimental results.

### Performance Summary

| Model | Configuration | Val Accuracy (%) | Test Accuracy (%) | Notes |
|---|---|---|---|---|
| CNN Baseline | No regularisation | — | — | |
| CNN + BN | Batch Normalisation | — | — | |
| CNN + BN + WD | $\lambda = 1\times10^{-3}$ | — | — | |
| CNN + BN + WD | $\lambda = 1\times10^{-4}$ | — | — | |
| CNN + BN + Dropout | $p = 0.5$ uniform | — | — | |
| CNN + BN + Dropout | $p = 0.2 \to 0.7$ graduated | — | — | |
| CNN + LN | Layer Normalisation | — | — | |
| ResNet18 (Feature Extraction) | Frozen backbone | — | — | |
| ResNet18 (Fine-Tuning) | Last 2 layers unfrozen | — | — | |
| ViT | $D=192$, patch-based | — | — | |

![Results Comparison Plot](path/to/results_comparison.png)
