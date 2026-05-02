"""
Experiment 07: Induction Head Task with Aux Loss
==================================================
Tests whether the self-referential aux loss accelerates induction head formation
in a small causal transformer on an associative recall / sequence copying task.

Setup: 2-layer, 2-head, d_model=64, seq_len=16 causal transformer.
Task: Given "a b ... a", predict "b" (induction head pattern).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
import time
import math
import matplotlib.pyplot as plt
from collections import defaultdict

VOCAB_SIZE = 64
SEQ_LEN = 16
D_MODEL = 64
N_HEADS = 2
N_LAYERS = 2
BATCH_SIZE = 256
TRAIN_STEPS = 2000
LOG_FREQ = 10
SEEDS = [42, 137, 2024]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


# ─── Data Generation ─────────────────────────────────────────────────────────
def generate_induction_batch(batch_size, seq_len, vocab_size):
    """
    Generate associative recall sequences.
    Pattern: random tokens, then at some position i we place token A,
    followed by token B. Later at position j we place A again.
    The target at position j is B.

    Simplified: [random ... A B random ... A B] where last B is the target.
    """
    # Create random sequences
    seqs = torch.randint(2, vocab_size, (batch_size, seq_len), device=DEVICE)

    # For each sequence, create an induction pattern
    # Place key-value pair in first half, query in second half
    half = seq_len // 2
    for i in range(batch_size):
        key = torch.randint(2, vocab_size, (1,), device=DEVICE)
        value = torch.randint(2, vocab_size, (1,), device=DEVICE)
        # First occurrence: key followed by value
        pos1 = torch.randint(1, half - 1, (1,)).item()
        seqs[i, pos1] = key
        seqs[i, pos1 + 1] = value
        # Second occurrence: key at a later position
        pos2 = torch.randint(half, seq_len - 1, (1,)).item()
        seqs[i, pos2] = key
        seqs[i, pos2 + 1] = value  # this is what should be predicted

    # Input is seqs[:, :-1], target is seqs[:, 1:]
    return seqs[:, :-1], seqs[:, 1:]


# ─── Causal Transformer ──────────────────────────────────────────────────────
class CausalTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Causal mask
        self.register_buffer("mask", torch.triu(
            torch.ones(max_len, max_len) * float('-inf'), diagonal=1
        ))

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self.transformer(h, mask=self.mask[:T, :T], is_causal=True)
        residual = h  # residual stream before final LN
        h = self.ln_f(h)
        logits = self.head(h)
        return logits, residual


def effective_rank(H):
    with torch.no_grad():
        # Reshape to 2D if needed
        if H.ndim == 3:
            H = H.reshape(-1, H.shape[-1])
        S = torch.linalg.svdvals(H.float())
        S = S / (S.sum() + 1e-12)
        S = S[S > 1e-12]
        return (-(S * S.log()).sum()).exp().item()


def proj_l2(h):
    return h / (h.norm(dim=-1, keepdim=True) + 1e-8)


# ─── Training ────────────────────────────────────────────────────────────────
VARIANTS = {
    "baseline":   {"lam": 0.0},
    "aux_0.05":   {"lam": 0.05},
    "aux_0.10":   {"lam": 0.10},
}


def train_variant(vname, cfg, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = CausalTransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, SEQ_LEN).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()

    history = defaultdict(list)

    for step in range(1, TRAIN_STEPS + 1):
        model.train()
        optimizer.zero_grad()

        x, y = generate_induction_batch(BATCH_SIZE, SEQ_LEN, VOCAB_SIZE)
        logits, residual = model(x)

        loss_ce = ce_fn(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        loss_aux = torch.tensor(0.0, device=DEVICE)
        if cfg["lam"] > 0:
            loss_aux = mse_fn(residual, proj_l2(residual))

        loss_total = loss_ce + cfg["lam"] * loss_aux
        loss_total.backward()
        optimizer.step()

        if step % LOG_FREQ == 0:
            model.eval()
            with torch.no_grad():
                # Evaluate on fresh batch
                x_eval, y_eval = generate_induction_batch(1024, SEQ_LEN, VOCAB_SIZE)
                eval_logits, eval_res = model(x_eval)
                preds = torch.argmax(eval_logits, dim=-1)
                acc = (preds == y_eval).float().mean().item()
                erank = effective_rank(eval_res)

            history["step"].append(step)
            history["accuracy"].append(acc)
            history["eff_rank"].append(erank)
            history["loss_ce"].append(loss_ce.item())

            if step % 200 == 0:
                print(f"  [{vname}|s={seed}] Step {step:4d} | Acc: {acc*100:.1f}% | Rank: {erank:.0f}")

    return dict(history)


def main():
    print(f"Device: {DEVICE}")
    print("Induction Head Task — Causal Transformer")
    print("=" * 60)

    all_results = {}
    t0 = time.time()

    for vname, cfg in VARIANTS.items():
        all_results[vname] = {}
        for seed in SEEDS:
            print(f"\n>>> {vname} | seed={seed}")
            all_results[vname][str(seed)] = train_variant(vname, cfg, seed)

    results_file = os.path.join(RESULTS_DIR, "07_induction_heads.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file}")
    make_plots(all_results)
    print(f"Total time: {time.time() - t0:.0f}s")


def make_plots(all_results):
    colors = {"baseline": "#7f8c8d", "aux_0.05": "#e74c3c", "aux_0.10": "#9b59b6"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for vname, seed_data in all_results.items():
        c = colors.get(vname, "#333")
        accs, ranks = [], []
        steps = None
        for seed_str, hist in seed_data.items():
            steps = hist["step"]
            accs.append(hist["accuracy"])
            ranks.append(hist["eff_rank"])
        accs = np.array(accs); ranks = np.array(ranks)

        axes[0].plot(steps, accs.mean(0), c=c, lw=1.5, label=vname)
        axes[0].fill_between(steps, accs.mean(0)-accs.std(0), accs.mean(0)+accs.std(0), color=c, alpha=0.15)

        axes[1].plot(steps, ranks.mean(0), c=c, lw=1.5, label=vname)
        axes[1].fill_between(steps, ranks.mean(0)-ranks.std(0), ranks.mean(0)+ranks.std(0), color=c, alpha=0.15)

    # Early accuracy comparison (step 50)
    vnames_list, early_accs_mean, early_accs_std = [], [], []
    for vname, seed_data in all_results.items():
        early = []
        for seed_str, hist in seed_data.items():
            idx = min(4, len(hist["accuracy"]) - 1)  # step 50
            early.append(hist["accuracy"][idx])
        vnames_list.append(vname)
        early_accs_mean.append(np.mean(early))
        early_accs_std.append(np.std(early))

    axes[2].bar(vnames_list, early_accs_mean, yerr=early_accs_std,
                color=[colors.get(v, "#333") for v in vnames_list], alpha=0.8)
    axes[2].set_title("Accuracy at Step 50")
    axes[2].set_ylabel("Accuracy")

    axes[0].set_title("Token Prediction Accuracy")
    axes[0].set_xlabel("Step"); axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(-0.05, 1.05); axes[0].grid(True, alpha=0.3); axes[0].legend()

    axes[1].set_title("Effective Rank (Residual Stream)")
    axes[1].set_xlabel("Step"); axes[1].set_ylabel("Rank")
    axes[1].grid(True, alpha=0.3); axes[1].legend()

    plt.suptitle("Induction Head Task (3 seeds)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "07_induction_heads.png"), dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
