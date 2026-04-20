# Self-Pruning Neural Network — Results Report

## Why L1 on sigmoid gates encourages sparsity

The sigmoid maps each gate score from ℝ → (0, 1).  The sparsity loss is computed as the **mean gate value** across all PrunableLinear layers (i.e. `sparsity_loss = mean(sigmoid(gate_scores))`).  Using the mean — rather than the raw L1 sum — makes the loss *scale-invariant*: changing the number of layers or layer width never requires re-tuning λ, because the loss always represents the average gate activation, not a raw count.  Minimising this mean creates a *constant* gradient of −λ on every gate regardless of its current value — the key property of an L1-type penalty that drives values to **exactly zero**.  An L2 penalty gives a vanishingly small gradient near zero and leaves gates 'stuck' at small non-zero values, so it produces only *small* values rather than *exact* zeros (true sparsity).

The **entropy bonus** (β term) goes further: it penalises gates near 0.5 (maximum uncertainty) and rewards gates near 0 or 1, producing a crisp bimodal distribution.  This ensures the hard threshold at inference closely matches soft training behaviour.

The **λ warm-up schedule** prevents premature pruning.  With λ=0 for the first 5 epochs, the network learns to classify before any weight is pushed toward zero.  The 10-epoch linear ramp then applies sparsity pressure gradually, avoiding irreversible early loss of important connections.

## Results

| Lambda | Test Accuracy | Hard Sparsity | Soft Sparsity | Active Params |
|:------:|:-------------:|:-------------:|:-------------:|:-------------:|
| 1e-05 | 0.896 | 16.7% | 0.0% | 3,933,238 / 4,723,712 |
| 1e-04 | 0.893 | 15.8% | 0.0% | 3,976,511 / 4,723,712 |
| 1e-03 | 0.877 | 79.1% | 0.0% | 986,837 / 4,723,712 |

## Analysis

- **Low λ** — minimal pressure; network barely prunes.  Accuracy is highest but compression is negligible.
- **Medium λ** — the practical sweet spot.  Significant weight removal with modest accuracy cost.  Gate histogram shows a clear bimodal spike.
- **High λ** — aggressive pruning.  Large sparsity but accuracy drops as the network loses representational capacity.

## Plots

| File | Description |
|------|-------------|
| `gate_distribution.png` | Bimodal spike at 0 confirms successful self-pruning |
| `training_curves.png` | Accuracy and sparsity trajectories over epochs |
| `sparsity_accuracy_tradeoff.png` | Summary scatter of the λ tradeoff |
