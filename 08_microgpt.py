"""
Experiment 08: MicroGPT on Tiny Shakespeare
=============================================
4-layer, 4-head, d_model=128 autoregressive LM with aux loss on residual stream.
Trains on Tiny Shakespeare for 8k steps.
Tracks: val loss, perplexity, gradient cosine similarity, effective rank per layer.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import json
import os
import time
import math
import urllib.request
import matplotlib.pyplot as plt
from collections import defaultdict

# ─── Config ──────────────────────────────────────────────────────────────────
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
CTX_LEN = 128
BATCH_SIZE = 64
TRAIN_STEPS = 8000
LOG_FREQ = 50
EVAL_FREQ = 200
LR = 3e-4
WD = 0.01
SEEDS = [42, 137, 2024]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# ─── Data ────────────────────────────────────────────────────────────────────
def get_shakespeare_data():
    """Download and prepare Tiny Shakespeare dataset."""
    filepath = os.path.join(DATA_DIR, "tiny_shakespeare.txt")
    if not os.path.exists(filepath):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        print(f"Downloading Tiny Shakespeare from {url}...")
        urllib.request.urlretrieve(url, filepath)

    with open(filepath, 'r') as f:
        text = f.read()

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    return train_data, val_data, vocab_size, itos


def get_batch(data, batch_size, ctx_len, device):
    ix = torch.randint(len(data) - ctx_len, (batch_size,))
    x = torch.stack([data[i:i+ctx_len] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+ctx_len+1] for i in ix]).to(device)
    return x, y


# ─── Model ───────────────────────────────────────────────────────────────────
class MicroGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, ctx_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctx_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        self.register_buffer("mask", torch.triu(
            torch.ones(ctx_len, ctx_len) * float('-inf'), diagonal=1
        ))
        self.ctx_len = ctx_len

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self.transformer(h, mask=self.mask[:T, :T], is_causal=True)
        residual = h  # pre-LN residual stream
        h = self.ln_f(h)
        logits = self.head(h)
        return logits, residual


def proj_l2(h):
    return h / (h.norm(dim=-1, keepdim=True) + 1e-8)


def effective_rank(H):
    with torch.no_grad():
        if H.ndim == 3:
            H = H.reshape(-1, H.shape[-1])
        # Subsample if too large
        if H.shape[0] > 4096:
            idx = torch.randperm(H.shape[0])[:4096]
            H = H[idx]
        S = torch.linalg.svdvals(H.float())
        S = S / (S.sum() + 1e-12)
        S = S[S > 1e-12]
        return (-(S * S.log()).sum()).exp().item()


def get_flat_grad(model):
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.data.reshape(-1))
        else:
            grads.append(torch.zeros(p.numel(), device=DEVICE))
    return torch.cat(grads)


# ─── Training ────────────────────────────────────────────────────────────────
VARIANTS = {
    "baseline": {"lam": 0.0},
    "aux_0.05": {"lam": 0.05},
}


def train_variant(vname, cfg, seed, train_data, val_data, vocab_size):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MicroGPT(vocab_size, D_MODEL, N_HEADS, N_LAYERS, CTX_LEN).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    mse_fn = nn.MSELoss()

    history = defaultdict(list)

    for step in range(1, TRAIN_STEPS + 1):
        model.train()
        optimizer.zero_grad()

        x, y = get_batch(train_data, BATCH_SIZE, CTX_LEN, DEVICE)
        logits, residual = model(x)
        loss_ce = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))

        loss_aux = torch.tensor(0.0, device=DEVICE)
        if cfg["lam"] > 0:
            loss_aux = mse_fn(residual, proj_l2(residual))

        loss_total = loss_ce + cfg["lam"] * loss_aux

        # Gradient analysis for aux variant
        cos_sim = 0.0
        if cfg["lam"] > 0 and step % LOG_FREQ == 0:
            # Compute separate gradients
            model.zero_grad()
            logits2, res2 = model(x)
            lce = F.cross_entropy(logits2.reshape(-1, vocab_size), y.reshape(-1))
            lce.backward(retain_graph=True)
            g_ce = get_flat_grad(model).clone()
            model.zero_grad()
            laux = mse_fn(res2, proj_l2(res2))
            (cfg["lam"] * laux).backward()
            g_aux = get_flat_grad(model).clone()
            cos_sim = F.cosine_similarity(g_ce.unsqueeze(0), g_aux.unsqueeze(0)).item()
            model.zero_grad()

        # Actual training step
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % LOG_FREQ == 0:
            history["step"].append(step)
            history["train_loss"].append(loss_ce.item())
            if cfg["lam"] > 0:
                history["cos_sim"].append(cos_sim)

        if step % EVAL_FREQ == 0:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for _ in range(10):
                    xv, yv = get_batch(val_data, BATCH_SIZE, CTX_LEN, DEVICE)
                    vlogits, vres = model(xv)
                    vl = F.cross_entropy(vlogits.reshape(-1, vocab_size), yv.reshape(-1))
                    val_losses.append(vl.item())
                val_loss = np.mean(val_losses)
                ppl = math.exp(min(val_loss, 10))

                # Effective rank of residual stream
                _, res_eval = model(xv)
                erank = effective_rank(res_eval)

            history["eval_step"].append(step)
            history["val_loss"].append(val_loss)
            history["perplexity"].append(ppl)
            history["eff_rank"].append(erank)

            if step % 1000 == 0:
                print(f"  [{vname}|s={seed}] Step {step:5d} | "
                      f"Val Loss: {val_loss:.3f} | PPL: {ppl:.1f} | Rank: {erank:.0f}")

    return dict(history)


def main():
    print(f"Device: {DEVICE}")
    print("MicroGPT on Tiny Shakespeare")
    print("=" * 60)

    train_data, val_data, vocab_size, itos = get_shakespeare_data()
    print(f"Vocab size: {vocab_size}, Train: {len(train_data)}, Val: {len(val_data)}")

    all_results = {}
    t0 = time.time()

    for vname, cfg in VARIANTS.items():
        all_results[vname] = {}
        for seed in SEEDS:
            print(f"\n>>> {vname} | seed={seed}")
            all_results[vname][str(seed)] = train_variant(
                vname, cfg, seed, train_data, val_data, vocab_size
            )

    results_file = os.path.join(RESULTS_DIR, "08_microgpt.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file}")
    make_plots(all_results)
    print(f"Total time: {time.time() - t0:.0f}s")


def make_plots(all_results):
    colors = {"baseline": "#7f8c8d", "aux_0.05": "#e74c3c"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for vname, seed_data in all_results.items():
        c = colors.get(vname, "#333")
        val_losses, ppls, ranks = [], [], []
        eval_steps = None
        for seed_str, hist in seed_data.items():
            eval_steps = hist["eval_step"]
            val_losses.append(hist["val_loss"])
            ppls.append(hist["perplexity"])
            ranks.append(hist["eff_rank"])
        val_losses = np.array(val_losses); ppls = np.array(ppls); ranks = np.array(ranks)

        axes[0, 0].plot(eval_steps, val_losses.mean(0), c=c, lw=1.5, label=vname)
        axes[0, 0].fill_between(eval_steps, val_losses.mean(0)-val_losses.std(0),
                                val_losses.mean(0)+val_losses.std(0), color=c, alpha=0.15)

        axes[0, 1].plot(eval_steps, ppls.mean(0), c=c, lw=1.5, label=vname)

        axes[1, 0].plot(eval_steps, ranks.mean(0), c=c, lw=1.5, label=vname)

    # Gradient cosine similarity (aux only)
    for vname, seed_data in all_results.items():
        if "aux" in vname:
            for seed_str, hist in seed_data.items():
                if "cos_sim" in hist and hist["cos_sim"]:
                    steps = hist["step"][:len(hist["cos_sim"])]
                    axes[1, 1].plot(steps, hist["cos_sim"], alpha=0.5,
                                   label=f"seed={seed_str}", linewidth=0.8)
    axes[1, 1].axhline(y=0, color="red", linestyle="--", alpha=0.5)

    axes[0, 0].set_title("Validation Loss"); axes[0, 0].set_ylabel("Loss")
    axes[0, 1].set_title("Perplexity"); axes[0, 1].set_ylabel("PPL")
    axes[1, 0].set_title("Effective Rank"); axes[1, 0].set_ylabel("Rank")
    axes[1, 1].set_title("Gradient Cosine Sim (Aux only)"); axes[1, 1].set_ylabel("cos(∇CE, ∇Aux)")

    for ax in axes.flat:
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7); ax.set_xlabel("Step")

    plt.suptitle("MicroGPT on Tiny Shakespeare (3 seeds)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "08_microgpt.png"), dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
