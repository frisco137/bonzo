"""
Experiment 12: Induction Head Probe
===================================
Tests if the auxiliary loss accelerates the emergence of 
induction heads in a 2-layer Transformer.
Task: Predictive sequences with repeated segments [A, B, ..., A, ?]
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import json
import os
import time
import matplotlib.pyplot as plt
from collections import defaultdict

# ─── Config ──────────────────────────────────────────────────────────────────
VOCAB_SIZE = 64
D_MODEL = 64
N_HEADS = 2
N_LAYERS = 2
CTX_LEN = 32
BATCH_SIZE = 64
TRAIN_STEPS = 5000
LOG_FREQ = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Data ────────────────────────────────────────────────────────────────────
def get_induction_batch(batch_size, ctx_len, vocab_size, device):
    """
    Generate sequences like [X, Y, Z, ..., X, Y]
    The goal is to predict Y given X in the second occurrence.
    """
    # Random tokens for the first half
    half = ctx_len // 2
    prefix = torch.randint(2, vocab_size, (batch_size, half))
    
    # Repeat the prefix to create the induction signal
    x = torch.cat([prefix, prefix], dim=1).to(device)
    
    # y is the next token
    y = torch.roll(x, -1, dims=1)
    return x, y

# ─── Model ───────────────────────────────────────────────────────────────────
class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, ctx_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctx_len, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4,
            dropout=0.0, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.register_buffer("mask", torch.triu(torch.ones(ctx_len, ctx_len) * float('-inf'), diagonal=1))

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self.transformer(h, mask=self.mask[:T, :T], is_causal=True)
        logits = self.head(h)
        return logits, h

def proj_l2(h):
    return h / (h.norm(dim=-1, keepdim=True) + 1e-8)

def run_induction_trial(mode="baseline", seed=42):
    torch.manual_seed(seed)
    model = SimpleTransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, CTX_LEN).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    mse_fn = nn.MSELoss()
    lam = 0.05 if mode == "aux" else 0.0
    
    history = defaultdict(list)
    
    for step in range(1, TRAIN_STEPS + 1):
        model.train()
        optimizer.zero_grad()
        
        x, y = get_induction_batch(BATCH_SIZE, CTX_LEN, VOCAB_SIZE, DEVICE)
        logits, h = model(x)
        
        # We only care about accuracy on the second half (the induction part)
        loss_ce = F.cross_entropy(logits[:, CTX_LEN//2:].reshape(-1, VOCAB_SIZE), y[:, CTX_LEN//2:].reshape(-1))
        
        if mode == "aux":
            loss_aux = mse_fn(h, proj_l2(h))
            loss = loss_ce + lam * loss_aux
        else:
            loss = loss_ce
            
        loss.backward()
        optimizer.step()
        
        if step % LOG_FREQ == 0:
            model.eval()
            with torch.no_grad():
                # Test on a fresh batch
                xt, yt = get_induction_batch(BATCH_SIZE, CTX_LEN, VOCAB_SIZE, DEVICE)
                lt, _ = model(xt)
                # Induction accuracy: check if it predicts the token AFTER the repeat
                # Specifically token at half+1 should be token at 1
                correct = (torch.argmax(lt[:, CTX_LEN//2:], dim=-1) == yt[:, CTX_LEN//2:]).float().mean().item()
                
                history["step"].append(step)
                history["acc"].append(correct)
                
                if step % 1000 == 0:
                    print(f"[{mode}] Step {step:5d} | Induction Acc: {correct*100:.1f}%")
                    
    return history

def main():
    print("Starting Induction Head Probe...")
    all_res = {}
    for mode in ["baseline", "aux"]:
        print(f"\n>>> Mode: {mode}")
        all_res[mode] = run_induction_trial(mode)
        
    res_file = os.path.join(RESULTS_DIR, "12_induction_probe.json")
    with open(res_file, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nResults saved to {res_file}")

if __name__ == "__main__":
    main()
