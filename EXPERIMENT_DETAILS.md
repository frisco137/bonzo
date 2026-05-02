# Self-Modeling Transformers: Experiment Suite Documentation

**Project**: Self-Referential Auxiliary Losses in Neural Networks  
**Date**: April 2026  
**Directory**: `beta_models/hybrid/t3/`  
**Hardware**: NVIDIA RTX 4500 Ada Generation (23.5 GB)  
**Total Suite Runtime**: 77 minutes (all 7 experiments)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [The Auxiliary Loss — Formal Definition](#2-the-auxiliary-loss--formal-definition)
3. [Shared Infrastructure](#3-shared-infrastructure)
4. [Experiment 01 — Grokking Sweep](#4-experiment-01--grokking-sweep)
5. [Experiment 02 — Projection Ablations](#5-experiment-02--projection-ablations)
6. [Experiment 03 — Activation Norm Controls](#6-experiment-03--activation-norm-controls)
7. [Experiment 04 — Representation Rank Dynamics](#7-experiment-04--representation-rank-dynamics)
8. [Experiment 06 — Gradient Conflict Analysis](#8-experiment-06--gradient-conflict-analysis)
9. [Experiment 07 — Induction Heads (Transformer)](#9-experiment-07--induction-heads-transformer)
10. [Experiment 08 — MicroGPT (Language Modeling)](#10-experiment-08--microgpt-language-modeling)
11. [Rank Diagnostic](#11-rank-diagnostic)
12. [How to Run](#12-how-to-run)
13. [Output File Map](#13-output-file-map)
14. [Key Metrics Glossary](#14-key-metrics-glossary)

---

## 1. Project Overview

This experiment suite investigates a modification to neural network training: adding a **self-referential auxiliary loss** that asks a network to predict its own internal representations. Unlike contrastive losses (SimCLR, BYOL) or reconstruction losses (autoencoders), this loss operates on the network's *current hidden state* without any external target, separate encoder, or momentum network.

The suite comprises 7 experiments (63 total training runs across 3 seeds) testing the auxiliary loss on modular arithmetic grokking, projection function ablations, activation norm controls, rank dynamics, gradient conflict measurement, induction head formation, and language modeling.

---

## 2. The Auxiliary Loss — Formal Definition

Given a neural network `f` with parameters `θ`, input `x`, and hidden representation `h = f_hidden(x; θ)`:

```
L_total = L_CE(f(x; θ), y) + λ · L_aux(h, proj(h))
```

where:
- `L_CE` = cross-entropy loss (task loss)
- `L_aux` = MSE loss between `h` and `proj(h)`
- `proj(h)` = a transformation of `h` (default: L2 normalization `h / ‖h‖`)
- `λ` = weighting coefficient (typically 0.01–0.10)

**Critical detail**: `proj(h)` is computed *on the same `h`* that receives gradients from `L_CE`. There is **no stop-gradient** on either branch. This means `∇_θ L_aux` flows through both `h` and `proj(h)`, creating a self-referential gradient structure.

### Why no stop-gradient matters

With stop-gradient on `proj(h)`:
```
L_aux = MSE(h, proj(h.detach()))   ← target is frozen
```
This merely pushes `h` toward the unit sphere — a simple norm constraint. No gradient conflict arises because the target doesn't push back.

Without stop-gradient:
```
L_aux = MSE(h, proj(h))   ← both branches are live
```
Here, `∂L_aux/∂θ` has two pathways: one through the "prediction" `h` and one through the "target" `proj(h)`. These gradients create conflicting update directions with `∇L_CE`. Experiment 06 measures this conflict directly (see results: cos ≈ −0.999 throughout training).

---

## 3. Shared Infrastructure

### 3.1 MLP Architecture (Experiments 01–04, 06)

```
Embedding(P=97, dim=128) × 2  →  concat  →  Linear(256, 512)  →  ReLU  →  Linear(512, 97)
                                                                    ↑
                                                              h (hidden rep)
```

- **Embedding dim**: 128 per input token
- **Hidden dim**: 512
- **Output**: 97 classes (mod 97)
- **Total parameters**: ~330K

### 3.2 Modular Arithmetic Dataset

- **Task**: (a + b) mod 97, for all a, b ∈ {0, ..., 96}
- **Total examples**: 97² = 9,409
- **Train/test split**: 50/50 random split (4,704 / 4,705)
- **Why this task**: Standard benchmark for grokking (Power et al., 2022). The model memorizes training data almost immediately (100% train acc by epoch ~500) but takes thousands of additional epochs to generalize. This extended "grokking gap" makes it ideal for studying regularization mechanisms.

### 3.3 Optimizer

- **AdamW** with lr=1e-3, weight_decay=1e-3 (unless stated otherwise)
- No learning rate schedule (constant LR)
- Full-batch training (entire training set per step)

### 3.4 Metrics

| Metric | Definition | Intuition |
|--------|-----------|-----------|
| **Effective Rank** | exp(H(σ̃)) where σ̃ᵢ = σᵢ / Σσⱼ and H is Shannon entropy | "How many dimensions does the representation actually use?" High rank = distributed, low rank = compressed |
| **Participation Ratio** | (Σσᵢ)² / Σσᵢ² | Similar to effective rank but less sensitive to small singular values |
| **‖W‖_F** | √(Σᵢ ‖Wᵢ‖²) over all parameter matrices | Total magnitude of learned weights |
| **Grokking Onset** | First epoch where test accuracy ≥ 90% | Measures how quickly delayed generalization occurs |
| **cos(∇L_CE, ∇L_aux)** | Cosine similarity between task and aux gradients | Positive = aligned, negative = conflicting, near-zero = orthogonal |

### 3.5 Random Seeds

All experiments use seeds **[42, 137, 2024]** for reproducibility. Results are reported as mean ± std across seeds.

---

## 4. Experiment 01 — Grokking Sweep

**Script**: `01_grokking_sweep.py`  
**Runtime**: 18.9 min  
**Status**: ✅ SUCCESS

### Variants

| Variant Name | Weight Decay | λ | Detach? | Purpose |
|-------------|-------------|---|---------|---------|
| `baseline_wd1e-3` | 1e-3 | 0.0 | N/A | No-intervention baseline |
| `aux_0.01` | 1e-3 | 0.01 | No | Low aux strength |
| `aux_0.02` | 1e-3 | 0.02 | No | Medium-low aux strength |
| `aux_0.05` | 1e-3 | 0.05 | No | Default aux strength |
| `aux_0.10` | 1e-3 | 0.10 | No | High aux strength |
| `detach_0.05` | 1e-3 | 0.05 | **Yes** | Causal control — removes gradient conflict |
| `high_l2_wd5e-2` | **5e-2** | 0.0 | N/A | Weight-decay-only control at high regularization |

### Training Configuration
- **Epochs**: 50,000
- **Logging frequency**: Every 500 epochs
- **Seeds**: [42, 137, 2024]
- **Total training runs**: 7 × 3 = 21

### Tracked Metrics (per log step)
- Train accuracy, test accuracy
- Effective rank of hidden representations (computed over full dataset)
- Weight Frobenius norm (all parameters)
- Total gradient norm
- CE loss value, aux loss value
- Grokking onset epoch (test acc ≥ 90%)

### Results (3 seeds, mean±std)

| Variant | Grok Onset (epoch) | Final Test Acc | Final Eff Rank |
|---------|-------------------|----------------|----------------|
| `baseline_wd1e-3` | **Never** | 1.7±0.4% | 135±4 |
| `aux_0.01` | 8,500±408 | 99.9±0.0% | 435±2 |
| `aux_0.02` | 7,333±471 | 100.0±0.0% | 438±2 |
| `aux_0.05` | **6,000±408** | 100.0±0.0% | 442±2 |
| `aux_0.10` | 5,167±624 | 98.7±0.4% | 445±3 |
| `detach_0.05` | **Never** | 1.6±0.4% | 140±7 |
| `high_l2_wd5e-2` | 30,167±850 | 98.4±0.4% | 125±8 |

**Key observations**:
- Higher λ → faster grokking onset (monotonic: 8.5k → 5.2k across λ=0.01–0.10)
- Detach variant never groks — removing bidirectional gradient flow eliminates the effect entirely
- High L2 (wd=5e-2) groks at epoch ~30k, roughly 5× slower than aux λ=0.05
- Aux models have *higher* effective rank (~440) than baseline (~135)

### Outputs
- `results/01_grokking_sweep.json` — full per-epoch metrics for all 21 runs
- `plots/01_grokking_sweep.png` — test accuracy, effective rank, weight norm (3-panel, mean±std)
- `plots/01_grokking_onset.png` — bar chart of grokking onset epoch by variant

---

## 5. Experiment 02 — Projection Ablations

**Script**: `02_projection_ablations.py`  
**Runtime**: 18.6 min  
**Status**: ✅ SUCCESS

### Projections Tested

| Projection | Formula | Has Learnable Params? | Geometric Interpretation |
|-----------|---------|----------------------|-------------------------|
| `proj_l2` | h / ‖h‖ | No | Project onto unit sphere |
| `proj_linear` | Wh (orthogonal init) | Yes (d×d matrix) | Linear remapping of representation space |
| `proj_lowrank` | W₂W₁h (bottleneck) | Yes (d→d/4→d) | Compress then reconstruct through rank-128 bottleneck |
| `proj_mlp` | ReLU-MLP(h) | Yes (d→d/2→d) | Nonlinear learned transformation |
| `proj_standardize` | (h − μ) / σ | No | Per-feature zero-mean, unit-variance standardization |
| `proj_softmax` | softmax(h) | No | Project onto probability simplex |

### Configuration
- **λ**: 0.05 (fixed for all projections)
- **Epochs**: 50,000
- **Seeds**: [42, 137, 2024]
- **Optimizer**: AdamW, lr=1e-3, wd=1e-3 (projection parameters also optimized)
- **Total runs**: 6 × 3 = 18

### Control Design
The projections span a spectrum: parameter-free norm-contracting (l2, softmax, standardize), learnable linear (linear, lowrank), and learnable nonlinear (mlp). This determines whether the effect requires a specific geometric constraint or generalizes across self-prediction targets.

### Tracked Metrics
- Train accuracy, test accuracy, effective rank
- CE loss, aux loss
- Grokking onset epoch

### Results (3 seeds, mean±std)

| Projection | Grok Onset | Final Test Acc | Final Eff Rank | Stable? |
|-----------|-----------|---------------|----------------|--------|
| `proj_l2` | **6,167±764** | 99.9% | ~441 | ✅ Stable |
| `proj_softmax` | **5,667±764** | 79.4% (decays late) | ~378 | ⚠️ Unstable |
| `proj_mlp` | 30,167 (partial) | 93.9% | ~73 | Slow convergence |
| `proj_lowrank` | ~21k (1 of 3 seeds) | 78.9% | ~26 | Rank collapse |
| `proj_linear` | Never (≥90%) | 84.2% | ~3 | Rank collapse |
| `proj_standardize` | **Never** | 0.8% | ~489 | No grokking |

**Key observations**:
- `proj_l2` and `proj_softmax` (both parameter-free, norm-contracting) trigger fast grokking
- Learnable projections (linear, lowrank, MLP) cause severe rank collapse (rank → 3–26)
- `proj_softmax` is unstable: test accuracy peaks ~99% at epoch 20–30k, then decays to 60–89%
- `proj_standardize` completely fails; zero-mean unit-variance standardization does not work

### Outputs
- `results/02_projection_ablations.json`
- `plots/02_projection_ablations.png` — test accuracy and rank by projection type

---

## 6. Experiment 03 — Activation Norm Controls

**Script**: `03_activation_norm_control.py`  
**Runtime**: 16.2 min  
**Status**: ✅ SUCCESS

### Motivation

Since `proj_l2(h) = h/‖h‖`, the loss `MSE(h, h/‖h‖)` is related to penalizing ‖h‖ deviation from unity. Experiment 03 compares the full self-prediction loss against pure norm-constraining baselines.

### Variants

| Variant | Architecture Modification | Aux Loss | λ |
|---------|--------------------------|----------|---|
| `baseline` | Standard MLP | None | 0.0 |
| `aux_l2_norm` | Standard MLP | MSE(h, h/‖h‖) | 0.05 |
| `norm_penalty` | Standard MLP | (‖h‖ − 1)² | 0.05 |
| `layernorm` | + LayerNorm(h, no affine) before fc2 | None | 0.0 |
| `batchnorm` | + BatchNorm1d(h) before fc2 | None | 0.0 |
| `specnorm` | SpectralNorm on fc1, fc2 | None | 0.0 |

### Key Comparison
- `norm_penalty` constrains ‖h‖→1 explicitly; `aux_l2_norm` constrains it via self-prediction with bidirectional gradients
- `layernorm`/`batchnorm`/`specnorm` test standard architectural normalization techniques

### Additional Metric
- **Mean ‖h‖** and **std ‖h‖** over training

### Results (3 seeds)

| Variant | Grok Onset | Final Test Acc | ‖h‖ at 50k | Grokking? |
|---------|-----------|---------------|------------|----------|
| `baseline` | Never | 1.5% | 560±75 | ❌ |
| `aux_l2_norm` | **6,000±500** | **99.5%** | **1.07±0.04** | ✅ |
| `norm_penalty` | Never | **81.9%** | **1.00±0.01** | ❌ |
| `layernorm` | 23,333±289 | 99.5% | 5.6±1.5 | ✅ (slow) |
| `batchnorm` | Never | 60.9% | 7.4±2.7 | ❌ |
| `specnorm` | **8,167±289** | **100.0%** | 87.9±2.3 | ✅ |

**Key observations**:
- `norm_penalty` achieves ‖h‖=1.00±0.01 (tighter norm control than aux_l2_norm) but reaches only 82% — does NOT grok
- `specnorm` groks at 8k with 100% accuracy despite ‖h‖≈88 (no norm constraint)
- `layernorm` groks but 4× slower than aux_l2_norm (23k vs 6k)
- `batchnorm` reaches ~61% and stalls

### Outputs
- `results/03_activation_norm_controls.json`
- `plots/03_activation_norm_controls.png` — 4-panel: test acc, rank, ‖h‖ dynamics, grokking onset

---

## 7. Experiment 04 — Representation Rank Dynamics

**Script**: `04_rank_dynamics.py`  
**Runtime**: 5.2 min  
**Status**: ✅ SUCCESS

### Analysis Methods

1. **Singular Value Decomposition (SVD)** of the hidden representation matrix H ∈ ℝ^{n×d} at every 1000 epochs
2. **Full SVD spectrum snapshots** at epochs {5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000}
3. **Weight matrix SVD** (top-20 singular values of fc1.weight, fc2.weight, emb.weight)

### Spectral Metrics

| Metric | Formula | Diagnostic Role |
|--------|---------|-----------------|
| Effective rank | exp(−Σ p̃ᵢ log p̃ᵢ) where p̃ᵢ = σᵢ/Σσⱼ | How many dimensions are "active" |
| Participation ratio | (Σσᵢ)²/Σσᵢ² | Robust version of effective rank |
| Condition number κ | σ_max / σ_min (nonzero) | How "stretched" the representation manifold is |

### Variants
- `baseline` (wd=1e-3, λ=0)
- `aux_0.05` (wd=1e-3, λ=0.05)
- 3 seeds each, 50k epochs

### Results (3 seeds, @ epoch 50k)

| Metric | Baseline | Aux λ=0.05 |
|--------|----------|----------|
| Test Accuracy | 1.7% | 99.9–100% |
| Effective Rank | ~140 (↓ from 365) | ~441 (↑ from 434) |
| Participation Ratio | ~24 (↓ from 214) | ~368 (↑ from 350) |
| Condition Number κ | **64,000–110,000** | **33–37** |

**Key observations**:
- Baseline rank *decreases* from 365→140 over training (memorization concentrates energy)
- Aux model rank *increases* from 434→441 (representations spread uniformly)
- Condition number is the clearest signal: baseline κ explodes to ~100k, aux stays at ~35

### Outputs
- `results/04_rank_dynamics.json` (includes full spectrum snapshots)
- `plots/04_rank_dynamics.png` — 6-panel: test acc, eff rank, participation ratio, condition number, SV spectra at epoch 5k and 25k

---

## 8. Experiment 06 — Gradient Conflict Analysis

**Script**: `06_gradient_analysis.py`  
**Runtime**: 5.9 min  
**Status**: ✅ SUCCESS

### Methodology

At every 100 epochs, the script:
1. Computes `∇_θ L_CE` (backprop L_CE with `retain_graph=True`, then snapshot all gradients)
2. Zeros gradients
3. Computes `∇_θ (λ·L_aux)` (backprop aux loss, snapshot gradients)
4. Zeros gradients
5. Computes the **combined** gradient `∇_θ (L_CE + λ·L_aux)` for the actual optimizer step

### Gradient Metrics

| Metric | Formula | Interpretation |
|--------|---------|---------------|
| **Cosine similarity** | cos(∇L_CE, ∇L_aux) | +1: perfectly aligned (redundant). 0: orthogonal (independent). −1: perfectly opposing (maximal conflict) |
| **Norm ratio** | ‖∇L_CE‖ / ‖∇L_aux‖ | Which loss dominates the combined gradient |
| **Aligned magnitude** | ‖proj_{∇CE}(∇aux)‖ | Component of aux gradient in the CE direction |
| **Orthogonal magnitude** | ‖∇aux − proj_{∇CE}(∇aux)‖ | Component of aux gradient perpendicular to CE |

### Decomposition

The aux gradient is decomposed into:
```
∇L_aux = (∇L_aux · ∇L_CE / ‖∇L_CE‖²) · ∇L_CE  +  ∇L_aux⊥
           ↑ aligned component                      ↑ orthogonal component  
```

### Results (3 seeds)

```
cos(∇L_CE, ∇L_aux) ≈ −0.997 to −0.999   (all seeds, all epochs from 5k–50k)
```

The CE and aux gradients are almost **perfectly anti-aligned** throughout training. The aligned component is strongly negative (opposing CE), while the orthogonal component is small relative to the aligned component.

### Outputs
- `results/06_gradient_analysis.json`
- `plots/06_gradient_analysis.png` — 6-panel: cos sim, gradient norms, norm ratio, decomposition, test acc, eff rank

---

## 9. Experiment 07 — Induction Heads (Transformer)

**Script**: `07_induction_heads.py`  
**Runtime**: 5.1 min  
**Status**: ✅ SUCCESS

### Task Description

**Associative recall / sequence copying**: Given a sequence `[..., A, B, ..., A, ?]`, the model must predict `B` (the token that followed `A` earlier in the context). This requires forming an *induction head*: a two-layer attention circuit where:
- Layer 1 head attends to the previous token (shift-by-one attention)
- Layer 2 head copies from the position identified by Layer 1

This is the canonical test for induction head formation (Olsson et al., 2022).

### Data Generation
- Sequences of length 16, vocab size 64
- Key-value pair (A, B) planted in first half
- Same key A repeated in second half → target is B
- Fresh random batch each step (no memorization possible)

### Model Architecture
```
TokenEmb(64, 64) + PosEmb(16, 64)
→ TransformerEncoderLayer(d=64, heads=2, ff=256, pre-norm) × 2
→ LayerNorm → Linear(64, 64)
```

- **d_model**: 64
- **Heads**: 2
- **Layers**: 2
- **FFN dim**: 256
- **Dropout**: 0.0
- **Parameters**: ~33K

### Aux Loss Application
- Applied to the **residual stream** output of the transformer (before final LayerNorm)
- `L_aux = MSE(residual, residual/‖residual‖)` without stop-gradient

### Variants
| Variant | λ |
|---------|---|
| `baseline` | 0.0 |
| `aux_0.05` | 0.05 |
| `aux_0.10` | 0.10 |

### Configuration
- **Training steps**: 2,000
- **Batch size**: 256
- **Optimizer**: AdamW, lr=3e-4, wd=0.01
- **Eval batch**: 1,024 fresh sequences
- **Logging**: Every 10 steps
- **Seeds**: [42, 137, 2024]

### Results (3 seeds, @ step 2000)

| Variant | Final Accuracy | Eff Rank |
|---------|---------------|----------|
| `baseline` | 4.1–9.2% | ~54 |
| `aux_0.05` | 5.8–9.0% | ~47 |
| `aux_0.10` | 4.0–9.0% | ~47 |

**Key observation**: No meaningful acceleration observed. All variants perform similarly at 2k steps. The task requires more training steps at this model scale.

### Outputs
- `results/07_induction_heads.json`
- `plots/07_induction_heads.png` — accuracy curves, rank curves, early accuracy bar chart

---

## 10. Experiment 08 — MicroGPT (Language Modeling)

**Script**: `08_microgpt.py`  
**Runtime**: 7.1 min  
**Status**: ✅ SUCCESS

### Dataset
- **Tiny Shakespeare**: ~1.1M characters, 65 unique characters
- **Train/val split**: 90/10
- **Context length**: 128 characters
- **Downloaded automatically** from Karpathy's char-rnn repository

### Model Architecture
```
TokenEmb(65, 128) + PosEmb(128, 128)
→ TransformerEncoderLayer(d=128, heads=4, ff=512, pre-norm, dropout=0.1) × 4
→ LayerNorm → Linear(128, 65)
```

- **d_model**: 128
- **Heads**: 4
- **Layers**: 4
- **FFN dim**: 512
- **Dropout**: 0.1
- **Parameters**: ~500K

### Aux Loss Application
- Applied to the **residual stream** output of the full transformer stack (before final LayerNorm)
- Same `MSE(residual, residual/‖residual‖)` formulation

### Gradient Cosine Similarity
For the aux variant, the script also computes `cos(∇L_CE, ∇L_aux)` every 50 steps using the same dual-backprop technique as Experiment 06.

### Variants
| Variant | λ |
|---------|---|
| `baseline` | 0.0 |
| `aux_0.05` | 0.05 |

### Configuration
- **Training steps**: 8,000
- **Batch size**: 64
- **Optimizer**: AdamW, lr=3e-4, wd=0.01
- **Gradient clipping**: max norm 1.0
- **Eval**: Every 200 steps, 10 random val batches averaged
- **Seeds**: [42, 137, 2024]

### Tracked Metrics
- Training loss (CE only), validation loss
- Perplexity = exp(val_loss)
- Effective rank of residual stream
- Gradient cosine similarity (aux variant only)

### Results (3 seeds, @ step 8000)

| Variant | Val Loss | Perplexity | Eff Rank |
|---------|---------|-----------|----------|
| `baseline` | **1.585±0.011** | 4.9 | 94 |
| `aux_0.05` | 1.608±0.004 | 5.0 | 108 |

**Key observations**:
- Aux loss does not improve validation loss on this task (1.608 vs 1.585)
- Aux model has higher rank (108 vs 94), consistent with the MLP grokking experiments
- Aux model has lower variance across seeds (0.004 vs 0.011)

### Outputs
- `results/08_microgpt.json`
- `plots/08_microgpt.png` — 4-panel: val loss, perplexity, eff rank, gradient cos sim

---

## 11. Rank Diagnostic

**Script**: `diag_rank_comparison.py`  
**Purpose**: Investigate effective rank using multiple computation methods to resolve discrepancy between entropy-based rank (aux=441) and other measures.

### Methods Compared

Five rank computation methods applied to hidden representation matrix H (9409×512) and weight matrices, trained for 50k epochs (seed=42).

### Results: Hidden Representations H

| Rank Method | Baseline | Aux λ=0.05 |
|------------|----------|----------|
| Entropy-based eff rank | 123.9 | 441.3 |
| Threshold rank (1% of σ_max) | 104 | 512 |
| Threshold rank (5% of σ_max) | 4 | 448 |
| 99% energy rank | 72 | 466 |
| Numerical rank | 379 | 512 |

### Results: Activation Properties

| Property | Baseline | Aux λ=0.05 |
|----------|----------|----------|
| ReLU sparsity | 16.7% zeros | 85.5% zeros |
| σ_max | 52,860 | 36.5 |
| σ_min (nonzero) | 0.35 | 1.14 |
| σ_max / σ_min | ~150,000 | ~32 |

### Results: Composed Weight W₂W₁

| Rank Method | Baseline | Aux λ=0.05 |
|------------|----------|----------|
| Entropy eff rank | 6.1 | 86.5 |
| 99% energy rank | 1 | 89 |

**Key observations**:
- Aux model has 85.5% ReLU sparsity vs 16.7% for baseline
- Aux model compresses σ_max by 1,447× (52,860 → 36.5) while making SVs nearly uniform
- Baseline's composed weight is effectively rank-1; aux maintains rank ~87
- High entropy-based rank for aux reflects *uniform* SV spread, not high dimensionality

---

## 12. How to Run

### Prerequisites
```bash
pip install torch numpy matplotlib
```

### Run all experiments
```bash
cd beta_models/hybrid/t3/
python3 run_all.py
```

### Run specific experiments
```bash
python3 run_all.py --only 01 07           # only grokking sweep and induction heads
python3 run_all.py --skip 06              # skip gradient analysis (slowest per-epoch)
```

### Run individual experiments
```bash
python3 01_grokking_sweep.py              # ~19 min
python3 02_projection_ablations.py        # ~19 min
python3 03_activation_norm_control.py     # ~16 min
python3 04_rank_dynamics.py               # ~5 min
python3 06_gradient_analysis.py           # ~6 min
python3 07_induction_heads.py             # ~5 min
python3 08_microgpt.py                    # ~7 min
```

### Monitor a running master script
```bash
tail -f beta_models/hybrid/t3/results/MASTER_RUN_LOG.txt
```

---

## 13. Output File Map

```
beta_models/hybrid/t3/
├── run_all.py                          ← Master runner script
├── EXPERIMENT_DETAILS.md               ← This file
├── 01_grokking_sweep.py
├── 02_projection_ablations.py
├── 03_activation_norm_control.py
├── 04_rank_dynamics.py
├── 06_gradient_analysis.py
├── 07_induction_heads.py
├── 08_microgpt.py
├── diag_rank_comparison.py
├── data/
│   └── tiny_shakespeare.txt            ← Auto-downloaded by 08_microgpt.py
├── results/
│   ├── MASTER_RUN_LOG.txt              ← Combined log with timing & summary
│   ├── 01_grokking_sweep.json          ← Per-epoch metrics (all 21 runs)
│   ├── 01_01_grokking_sweep.log        ← Full stdout/stderr capture
│   ├── 02_projection_ablations.json
│   ├── 02_02_projection_ablations.log
│   ├── 03_activation_norm_controls.json
│   ├── 03_03_activation_norm_control.log
│   ├── 04_rank_dynamics.json           ← Includes SVD spectrum snapshots
│   ├── 04_04_rank_dynamics.log
│   ├── 06_gradient_analysis.json       ← Fine-grained gradient metrics
│   ├── 06_06_gradient_analysis.log
│   ├── 07_induction_heads.json
│   ├── 07_07_induction_heads.log
│   ├── 08_microgpt.json
│   └── 08_08_microgpt.log
└── plots/
    ├── 01_grokking_sweep.png           ← 3-panel: acc, rank, weight norm
    ├── 01_grokking_onset.png           ← Bar chart of grokking onset
    ├── 02_projection_ablations.png     ← 3-panel by projection type
    ├── 03_activation_norm_controls.png ← 4-panel with norm tracking
    ├── 04_rank_dynamics.png            ← 6-panel spectral analysis
    ├── 06_gradient_analysis.png        ← 6-panel gradient telemetry
    ├── 07_induction_heads.png          ← 3-panel transformer results
    └── 08_microgpt.png                 ← 4-panel LM results
```

---

## 14. Key Metrics Glossary

| Term | Definition |
|------|-----------|
| **Grokking** | Phenomenon where a model memorizes training data quickly but takes much longer to generalize to test data (Power et al., 2022) |
| **Effective Rank** | Exponential of the Shannon entropy of the normalized singular value spectrum. Ranges from 1 (rank-1) to d (full rank). Measures the "dimensionality" of the representation |
| **Participation Ratio** | (Σσᵢ)² / Σσᵢ². Another measure of spectral spread, less sensitive to very small singular values |
| **Condition Number κ** | Ratio of largest to smallest nonzero singular value. High κ = ill-conditioned manifold |
| **Gradient Cosine Similarity** | cos(∇L₁, ∇L₂) = ⟨∇L₁, ∇L₂⟩ / (‖∇L₁‖ · ‖∇L₂‖). Measures directional agreement between two loss gradients |
| **Frobenius Norm ‖W‖_F** | √(Σᵢⱼ wᵢⱼ²). Total magnitude of a weight matrix |
| **Induction Head** | A two-layer attention circuit that implements associative recall: "if A was followed by B before, then A should be followed by B now" (Olsson et al., 2022) |
| **Residual Stream** | The hidden state vector in a transformer that persists across layers, modified additively by attention and FFN outputs |

---

## References

- Power et al., "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets", 2022
- Olsson et al., "In-context Learning and Induction Heads", 2022
- Nanda et al., "Progress Measures for Grokking via Mechanistic Interpretability", ICLR 2023
- Foret et al., "Sharpness-Aware Minimization for Efficiently Improving Generalization", ICLR 2021
- Li et al., "Visualizing the Loss Landscape of Neural Nets", NeurIPS 2018
