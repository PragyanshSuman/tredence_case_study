# Self-Pruning Neural Network 🧠✂️

Most people prune a neural network *after* it's trained. I wanted to know — what if the network figured out *during* training which of its own weights were useless, and removed them itself?

That's exactly what this does.

**Result: 87.7% accuracy on CIFAR-10 with 79% of all weights pruned. A 4.8× lighter model at the cost of just 2% accuracy.**

---

## The Idea

Every weight in every dense layer gets a paired **gate** — a learnable scalar that multiplies the weight's output. If the gate goes to zero, that weight effectively doesn't exist anymore.

```python
gates         = sigmoid(gate_scores)      # soft, differentiable during training
pruned_weight = weight × gates            # zero gate = zero contribution
output        = pruned_weight @ x + bias  # standard linear op
```

At inference, gates are snapped to hard binary (`≥ 0.5 → 1, else → 0`). So the sparsity you see is the real deployment sparsity — not a soft approximation.

---

## Why This Actually Works

**The loss function has three parts:**

```
Total Loss = Cross-Entropy  +  λ × SparsityLoss  +  β × EntropyLoss
```

**SparsityLoss** is the mean of all gate values. Minimising it creates a *constant* gradient of `−λ` pushing every gate toward zero — regardless of how small the gate already is. This is the key L1 property. An L2 penalty would give a gradient that vanishes near zero, leaving gates at small-but-not-zero values. L1 gets them to *exactly* zero.

**EntropyLoss** penalises gates sitting near 0.5 (maximum uncertainty) and rewards gates that commit to 0 or 1. This forces a crisp bimodal distribution — which ensures what the network prunes during training stays pruned at inference.

**The warm-up schedule** keeps λ at zero for the first 5 epochs and ramps it linearly over the next 10. The network learns to classify first, then learns to be sparse. Without this, early aggressive pruning destroys important connections before the network knows what's important.

---

## Architecture

```
CIFAR-10 image (3×32×32)
│
├── Conv Block 1 → (64, 16, 16)
├── Conv Block 2 → (128, 8, 8)
├── Conv Block 3 → (256, 4, 4)
│
├── Flatten → 4,096
│
├── ✂️ PrunableLinear(4096 → 1024)   ← 4.2M gates here
├── ✂️ PrunableLinear(1024 → 512)    ← 524K gates here
└── ✂️ PrunableLinear(512 → 10)      ← 5K gates here

Total gates: 4,723,712
```

Convolutions are kept fixed — pruning targets only the dense classifier, where compression matters most.

---

## Results

60 epochs per run · Adam + cosine LR · seed = 42 (fully reproducible)

| λ | Test Accuracy | Weights Pruned | Active Params | Compression |
|:---:|:---:|:---:|:---:|:---:|
| 1e-05 | 89.6% | 16.7% | 3.93M / 4.72M | 1.2× |
| 1e-04 | 89.3% | 15.8% | 3.98M / 4.72M | 1.2× |
| **1e-03** | **87.7%** | **79.1%** | **987K / 4.72M** | **4.8×** |

At `λ=1e-03`: the network pruned 3.7 million weights and still classified 9 out of 10 CIFAR-10 images correctly.

---

## Plots

### Sparsity vs. Accuracy — The Tradeoff

![Sparsity vs Accuracy Tradeoff](outputs/sparsity_accuracy_tradeoff.png)

The λ=1e-03 point in the bottom-right is the key result. Low-λ runs barely prune (16%) — the task loss wins. High-λ forces real compression while accuracy holds reasonably well. This is the tradeoff the λ sweep is designed to expose.

---

### Training Curves — How It Evolves Over 60 Epochs

![Training Curves](outputs/training_curves.png)

The most interesting thing here is the sparsity curve for λ=1e-03. It sits around 25–30% for most of training, then **jumps to nearly 80% in the final 5 epochs**. As the learning rate hits its cosine minimum, the task gradient nearly disappears — and the constant sparsity gradient takes over. The network had learned what mattered; it just needed the LR to quiet down before it committed to removing the rest.

---

### Gate Distribution — Proof the Mechanism Works

![Gate Distribution](outputs/gate_distribution.png)

A bimodal distribution — a spike at 0 and a cluster near 1 — means the gates have committed. "Prune this" or "keep this." No ambiguity. If L2 regularisation had been used instead, you'd see a smooth distribution of small values, not this shape. The spike at 0 is the direct visual proof that L1 on sigmoid gates drives true sparsity.

---

## Quickstart

```bash
git clone https://github.com/PragyanshSuman/tredence_case_study
cd tredence_case_study
pip install -r requirements.txt

# Full run — reproduces the results above
python self_pruning_nn.py

# Quick check — 2 epochs to verify everything runs
python self_pruning_nn.py --dry-run

# Custom sweep
python self_pruning_nn.py --lambdas 1e-4 1e-3 1e-2 --epochs 80
```

GPU is auto-detected (`cuda → mps → cpu`). No flags needed.

---

## CLI Options

| Flag | Default | What it does |
|---|---|---|
| `--lambdas` | `1e-5 1e-4 1e-3` | λ values to sweep |
| `--beta` | `0.01` | Entropy loss weight |
| `--epochs` | `60` | Epochs per run |
| `--warmup` | `5` | Epochs before sparsity loss activates |
| `--ramp` | `10` | Epochs to ramp λ from 0 to target |
| `--lr` | `1e-3` | Peak learning rate |
| `--batch` | `128` | Batch size |
| `--seed` | `42` | Random seed |
| `--device` | `auto` | `auto` / `cpu` / `cuda` / `mps` |
| `--dry-run` | — | 2-epoch smoke test |

---

## A Few Design Choices Worth Mentioning

**Mean, not sum, for SparsityLoss** — makes λ scale-invariant. Changing layer widths doesn't require re-tuning λ since the loss always represents the average gate activation across the network.

**Hard gates only at eval** — soft sigmoid during training keeps gradients flowing. Snapping to binary at eval gives you the real deployment sparsity number, not an optimistic approximation.

**Gradient clipping (max norm = 1)** — gate gradients can spike during the ramp phase. Clipping keeps training stable without needing careful per-parameter tuning.

---

## Files

```
├── self_pruning_nn.py       # Everything in one file, well-commented
├── requirements.txt
├── README.md
└── outputs/
    ├── REPORT.md
    ├── gate_distribution.png
    ├── training_curves.png
    └── sparsity_accuracy_tradeoff.png
```

---

*Built for the Tredence Analytics AI Engineering Internship — 2025 Cohort.*
*seed=42 is fixed. Every number above is reproducible.*
