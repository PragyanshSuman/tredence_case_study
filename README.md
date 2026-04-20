# 🧠✂️ Self-Pruning Neural Network

> **87.7% test accuracy on CIFAR-10 — with 79.1% of all weights pruned.**
> That's a **4.8× model compression** at the cost of just **2% accuracy.**
> The network learned to prune itself. No post-training step. No manual intervention.

---

## The Core Idea — In One Sentence

Instead of deciding *after* training which weights to remove, this network **learns during training** which of its own connections are unnecessary — and eliminates them automatically.

---

## How It Works

Every weight in every dense layer is paired with a learnable **gate score** parameter of the same shape. During the forward pass:

```
gates         = sigmoid(gate_scores)          # always in (0, 1)
pruned_weight = weight × gates                # element-wise mask
output        = pruned_weight @ input + bias  # standard linear op
```

During **training**, gates are soft (differentiable sigmoid) — gradients flow freely.
At **inference**, gates are snapped to hard binary: `gate ≥ 0.5 → 1 (keep), else 0 (prune)`.

The reported sparsity is therefore the **true deployment sparsity** — not an approximation.

---

## Why L1 on Sigmoid Gates Drives Sparsity

The total loss has three terms:

```
Total Loss = CrossEntropy  +  λ × SparsityLoss  +  β × EntropyLoss
```

| Term | Formula | Effect |
|---|---|---|
| `SparsityLoss` | `mean(sigmoid(gate_scores))` | Constant gradient of **−λ** on every gate, regardless of current value → drives gates to **exactly zero** (true L1 property) |
| `EntropyLoss` | `mean(−g·log g − (1−g)·log(1−g))` | Penalises gates stuck at 0.5 (uncertain) → pushes gates toward crisp **0 or 1** |

> **Why L1 and not L2?**
> L2 penalty gives a gradient proportional to the gate value — near zero, the gradient vanishes and weights get *small* but never *exactly zero*. L1 gives a **constant** gradient at every value, so it keeps pushing until the gate hits zero. This is what creates true sparsity.

### λ Warm-Up Schedule

Aggressive pruning early in training can irreversibly destroy important connections before the model has learned what's useful. To prevent this:

- **Epochs 0–5 (warmup):** λ = 0. The network learns to classify freely.
- **Epochs 5–15 (ramp):** λ rises linearly from 0 to target.
- **Epochs 15–60 (stable):** λ = target. Steady sparsity pressure.

This decouples learning representations from learning sparsity — a key design decision.

---

## Architecture

```
Input: CIFAR-10 image (3 × 32 × 32)
│
├── Conv Block 1: Conv2d(3→64) → BN → ReLU → Conv2d(64→64) → BN → ReLU → MaxPool  → (64, 16, 16)
├── Conv Block 2: Conv2d(64→128) → BN → ReLU → Conv2d(128→128) → BN → ReLU → MaxPool → (128, 8, 8)
├── Conv Block 3: Conv2d(128→256) → BN → ReLU → MaxPool                               → (256, 4, 4)
│
├── Flatten → 4,096
│
├── ✂️  PrunableLinear(4096 → 1024)  [4,194,304 gates]
├──     ReLU → Dropout(0.4)
├── ✂️  PrunableLinear(1024 → 512)   [524,288 gates]
├──     ReLU → Dropout(0.3)
└── ✂️  PrunableLinear(512 → 10)     [5,120 gates]

Total learnable gates: 4,723,712
```

> Convolutions handle spatial feature extraction. Pruning is applied only to the dense classifier — where unstructured weight removal yields the most compression without structural constraints.

---

## Results

All runs: 60 epochs, Adam optimizer, cosine LR annealing, seed = 42 (fully reproducible).

| λ (Lambda) | Test Accuracy | Hard Sparsity | Active Parameters | Compression |
|:----------:|:-------------:|:-------------:|:-----------------:|:-----------:|
| `1e-05` | **89.6%** | 16.7% | 3,933,238 / 4,723,712 | 1.2× |
| `1e-04` | **89.3%** | 15.8% | 3,976,511 / 4,723,712 | 1.2× |
| `1e-03` | **87.7%** | **79.1%** | **986,837 / 4,723,712** | **4.8×** |

**Key takeaway:** At `λ=1e-03`, the network pruned **3.7 million weights** and kept fewer than 1 million active — while retaining **87.7% test accuracy**. A 2% accuracy cost for a 4.8× reduction in active parameters.

---

## Output Plots

### 1 · Sparsity vs Accuracy Tradeoff

![Sparsity vs Accuracy Tradeoff](outputs/sparsity_accuracy_tradeoff.png)

**What this shows:** Each point is a trained model. Moving right = more weights pruned. Moving down = lower accuracy.
The `λ=1e-03` point in the bottom-right is the key result: **79% sparsity, 87.7% accuracy** — the network has successfully learned to be sparse without collapsing.
The `λ=1e-05` and `λ=1e-04` points overlap (both ~16% sparsity) — at low λ, the sparsity pressure is not strong enough to dominate the task loss, and the network retains most of its weights.

---

### 2 · Training Curves (Accuracy & Sparsity over Epochs)

![Training Curves](outputs/training_curves.png)

**What this shows:** Two things are happening simultaneously during `λ=1e-03` training:
- **Accuracy** rises through the warmup phase, dips slightly as sparsity pressure kicks in (epochs 5–15), then recovers as the network adapts to operating with fewer weights.
- **Sparsity** is low until the LR enters its cosine tail (~epoch 50), then **collapses dramatically** — rising from 31.8% at epoch 50 to **79.9% at epoch 55**. As the learning rate drops to near-zero, the task gradient weakens and the constant sparsity gradient takes over, driving gates below threshold.

> This late-stage collapse is the system working as designed: the network first learns *what* to represent, then aggressively prunes what it no longer needs.

---

### 3 · Gate Value Distribution (Best Model: λ=1e-03)

![Gate Distribution](outputs/gate_distribution.png)

**What this shows — and why it matters:**
A successful self-pruning model should show a **bimodal gate distribution**:
- A large spike at **0** → pruned weights (gate forced to zero by L1 + entropy pressure)
- A cluster near **1** → surviving weights (gate committed to "keep")
- Minimal mass near **0.5** → the entropy bonus actively penalises uncertainty

The spike at 0 is the direct visual proof that the L1 mechanism works. If gates merely shrank (L2 behaviour), you'd see a smooth continuous distribution — not this bimodal shape.

---

## Quickstart

```bash
git clone https://github.com/your-username/self-pruning-nn
cd self-pruning-nn
pip install -r requirements.txt

# Full sweep — 3 lambdas × 60 epochs (GPU recommended)
python self_pruning_nn.py

# Smoke test — 2 epochs to verify pipeline
python self_pruning_nn.py --dry-run

# Custom sweep
python self_pruning_nn.py --lambdas 1e-6 1e-5 1e-4 1e-3 --epochs 80
```

**Device auto-detection:** `cuda → mps → cpu`. No flags needed.

---

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--lambdas` | `1e-5 1e-4 1e-3` | Space-separated λ values to sweep |
| `--beta` | `0.01` | Entropy regularisation weight |
| `--epochs` | `60` | Training epochs per lambda |
| `--warmup` | `5` | Epochs before sparsity loss activates |
| `--ramp` | `10` | Epochs to linearly ramp λ: 0 → target |
| `--lr` | `1e-3` | Peak learning rate (cosine-annealed) |
| `--batch` | `128` | Batch size |
| `--seed` | `42` | Global random seed — fully reproducible |
| `--device` | `auto` | `auto` / `cpu` / `cuda` / `mps` |
| `--dry-run` | — | 2-epoch smoke test |

---

## Design Decisions

| Decision | Rationale |
|---|---|
| **Mean not sum for SparsityLoss** | Scale-invariant — adding layers or changing widths doesn't require re-tuning λ |
| **Entropy bonus (β)** | Prevents gates from staying at 0.5; forces crisp bimodal distribution at inference |
| **Hard gates only at eval** | Training uses soft sigmoid (differentiable); inference uses step function (true sparsity) |
| **Warmup + ramp** | Separates "learn to classify" from "learn to be sparse" — avoids irreversible early pruning |
| **cosine LR annealing** | Decoupled from λ schedule; independently tunable |
| **Label smoothing (ε=0.05)** | Prevents overconfidence; improves generalisation on CIFAR-10 |
| **Gradient clipping (max norm=1)** | Stabilises training when gate gradients spike during λ ramp-up |

---

## Repository Structure

```
self-pruning-nn/
├── self_pruning_nn.py          # Full implementation (single file, well-commented)
├── requirements.txt            # torch, torchvision, matplotlib, numpy
├── outputs/
│   ├── REPORT.md               # Auto-generated results report
│   ├── gate_distribution.png   # Bimodal gate histogram
│   ├── training_curves.png     # Accuracy & sparsity over epochs
│   └── sparsity_accuracy_tradeoff.png
└── README.md
```

---

## Requirements

```
torch>=2.1.0
torchvision>=0.16.0
matplotlib>=3.7.0
numpy>=1.24.0
```

CIFAR-10 is downloaded automatically on first run into `./data/`.

---

*Built as a case study for Tredence Analytics — AI Engineering Internship 2025.*
*Seed 42 is fixed. Every number in this README is reproducible.*