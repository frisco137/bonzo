"""
Experiment 13: Modular Addition on Small Transformer
====================================================
Tests self-modelling aux loss on a 2-layer transformer (not MLP).
Task: (a + b) mod 97, same data as MLP experiments.

Variants:
  1. Baseline WD=0.01  (low - expect slow/no grok)
  2. Baseline WD=0.05  (tuned - expect grok ~30k)
  3. Baseline WD=0.1   (high)
  4. Aux λ=0.05, WD=0.01
  5. Detach λ=0.05, WD=0.01  (causal control)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
import time
from collections import defaultdict

P = 97
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 2
D_FF = 512
EPOCHS = 50_000
LOG_FREQ = 500
SEEDS = [42, 137, 2024]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def make_data(seed):
    X = torch.cartesian_prod(torch.arange(P), torch.arange(P)).to(DEVICE)
    y = (X[:, 0] + X[:, 1]) % P
    torch.manual_seed(seed)
    idx = torch.randperm(len(X))
    s = len(X) // 2
    return X[idx[:s]], y[idx[:s]], X[idx[s:]], y[idx[s:]]


class ModularTransformer(nn.Module):
    def __init__(self, p=P, d_model=D_MODEL, n_heads=N_HEADS,
                 n_layers=N_LAYERS, d_ff=D_FF):
        super().__init__()
        self.emb = nn.Embedding(p, d_model)
        self.pos_emb = nn.Embedding(2, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, p)

    def forward(self, x):
        B = x.shape[0]
        pos = torch.arange(2, device=x.device).unsqueeze(0).expand(B, -1)
        h = self.emb(x) + self.pos_emb(pos)
        h = self.transformer(h)          # (B, 2, d_model)
        h_pool = h.mean(dim=1)           # (B, d_model)
        h_pool = self.ln_f(h_pool)
        logits = self.head(h_pool)
        return logits, h_pool


def proj_l2(h):
    return h / (h.norm(dim=-1, keepdim=True) + 1e-8)


def effective_rank(H):
    with torch.no_grad():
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


VARIANTS = {
    "baseline_wd001": {"wd": 0.01,  "lam": 0.0,  "detach": False},
    "baseline_wd005": {"wd": 0.05,  "lam": 0.0,  "detach": False},
    "baseline_wd01":  {"wd": 0.1,   "lam": 0.0,  "detach": False},
    "aux_005":        {"wd": 0.01,  "lam": 0.05, "detach": False},
    "detach_005":     {"wd": 0.01,  "lam": 0.05, "detach": True},
}


def train_variant(vname, cfg, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_train, y_train, X_test, y_test = make_data(seed)

    model = ModularTransformer().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()
    lam = cfg["lam"]
    detach = cfg["detach"]

    history = defaultdict(list)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        logits, h = model(X_train)
        loss_ce = ce_fn(logits, y_train)

        if lam > 0:
            target = proj_l2(h)
            if detach:
                target = target.detach()
            loss_aux = mse_fn(h, target)
            loss = loss_ce + lam * loss_aux
        else:
            loss = loss_ce
            loss_aux = torch.tensor(0.0)

        loss.backward()
        optimizer.step()

        if epoch % LOG_FREQ == 0:
            model.eval()
            with torch.no_grad():
                train_acc = (logits.argmax(1) == y_train).float().mean().item()
                val_logits, val_h = model(X_test)
                val_acc = (val_logits.argmax(1) == y_test).float().mean().item()
                _, h_all = model(torch.cat([X_train, X_test]))
                erank = effective_rank(h_all)
                h_norm = h_all.norm(dim=-1).mean().item()

            history["epoch"].append(epoch)
            history["train_acc"].append(train_acc)
            history["test_acc"].append(val_acc)
            history["eff_rank"].append(erank)
            history["h_norm"].append(h_norm)
            history["loss_ce"].append(loss_ce.item())
            history["loss_aux"].append(loss_aux.item())

            if epoch % 5000 == 0:
                print(f"  [{vname}|s={seed}] {epoch:5d} | "
                      f"Test: {val_acc*100:.1f}% | Rank: {erank:.0f} | "
                      f"||h||: {h_norm:.1f}")

    return dict(history)


def main():
    print(f"Device: {DEVICE}")
    print("=" * 70)
    print("Experiment 13: Modular Addition on Small Transformer")
    print("=" * 70)

    all_results = {}
    t0 = time.time()

    for vname, cfg in VARIANTS.items():
        all_results[vname] = {}
        for seed in SEEDS:
            print(f"\n>>> {vname} | seed={seed}")
            all_results[vname][str(seed)] = train_variant(vname, cfg, seed)

    res_file = os.path.join(RESULTS_DIR, "13_modadd_transformer.json")
    with open(res_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {res_file}")
    print(f"Total time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
