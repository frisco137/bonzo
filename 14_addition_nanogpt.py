"""
Experiment 14: 3-Digit Addition on nanoGPT — Self-Modelling Comparison
======================================================================
Compares plain nanoGPT vs aux-loss variants on 3-digit addition (reverse format).
Fixes from colleague's script: greedy eval, correct LR schedule, fp32 aux loss.

Variants:
  1. Plain WD=0.01   (low regularization baseline)
  2. Plain WD=0.1    (standard nanoGPT baseline)
  3. Aux λ=0.05      (WD=0.1, our best MLP lambda)
  4. Aux λ=0.1       (WD=0.1, higher lambda)
  5. Detach λ=0.05   (WD=0.1, causal control)
"""

import os, sys, math, time, json, random, argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

# Import base infrastructure from train_addition.py
from train_addition import (
    generate_addition_dataset, generate_test_prompts,
    build_char_tokenizer, encode, decode,
    GPTConfig, GPT, evaluate_accuracy, LayerNorm,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================================
#  GPT with hidden state access
# ============================================================================

class GPTWithHidden(GPT):
    """GPT that returns hidden states from the last transformer block."""

    def forward(self, idx, targets=None):
        b, t = idx.size()
        assert t <= self.config.block_size
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        hidden = x  # pre-LN residual stream
        x = self.transformer.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss, hidden

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def self_modelling_loss(h, detach=False):
    """Aux loss in fp32 for numerical stability. MSE(h, h/||h||)."""
    h_flat = h.reshape(-1, h.size(-1)).float()
    h_proj = h_flat / (h_flat.norm(dim=-1, keepdim=True) + 1e-8)
    if detach:
        h_proj = h_proj.detach()
    return F.mse_loss(h_flat, h_proj)


# ============================================================================
#  Training a single variant
# ============================================================================

def train_variant(name, lambda_aux, detach_aux, train_ids, val_ids,
                  test_prompts, stoi, itos, vocab_size, args, weight_decay):
    device = args.device
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    dtype = 'bfloat16' if (device_type == 'cuda' and torch.cuda.is_bf16_supported()) else 'float16'
    ptdtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16}.get(dtype, torch.float32)
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    block_size = args.block_size

    print(f"\n{'='*70}")
    print(f"  {name}  |  λ={lambda_aux}  WD={weight_decay}  detach={detach_aux}")
    print(f"{'='*70}")

    model_config = GPTConfig(block_size=block_size, vocab_size=vocab_size,
                              n_layer=args.n_layer, n_head=args.n_head,
                              n_embd=args.n_embd, dropout=args.dropout, bias=True)

    if lambda_aux > 0:
        model = GPTWithHidden(model_config)
    else:
        model = GPT(model_config)
    model.to(device)
    print(f"  Params: {model.get_num_params()/1e6:.2f}M")

    scaler = torch.amp.GradScaler(device, enabled=(dtype == 'float16'))
    optimizer = model.configure_optimizers(weight_decay, args.learning_rate,
                                            (args.beta1, args.beta2), device_type)

    def get_batch(split):
        data = train_ids if split == 'train' else val_ids
        ix = torch.randint(len(data) - block_size, (args.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i+block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i+1:i+1+block_size].astype(np.int64)) for i in ix])
        if device_type == 'cuda':
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ['train', 'val']:
            ls = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                xb, yb = get_batch(split)
                with ctx:
                    if lambda_aux > 0:
                        _, loss, _ = model(xb, yb)
                    else:
                        _, loss = model(xb, yb)
                ls[k] = loss.item()
            out[split] = ls.mean().item()
        model.train()
        return out

    def get_lr(it):
        min_lr = args.learning_rate / 10
        if it < args.warmup_iters:
            return args.learning_rate * it / args.warmup_iters
        if it > args.max_iters:
            return min_lr
        decay_ratio = (it - args.warmup_iters) / (args.max_iters - args.warmup_iters)
        return min_lr + 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) * (args.learning_rate - min_lr)

    history = {'iter': [], 'train_loss': [], 'val_loss': [],
               'test_accuracy': [], 'aux_loss': [], 'lr': [], 'h_norm': []}

    best_acc = 0.0
    X, Y = get_batch('train')
    t0 = time.time()

    for it in range(args.max_iters + 1):
        lr = get_lr(it)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        # Evaluation
        if it % args.eval_interval == 0:
            losses = estimate_loss()
            if it == 0:
                test_acc, carry_acc = 0.0, {}
            else:
                test_acc, carry_acc = evaluate_accuracy(
                    model, test_prompts, stoi, itos, device, args.num_digits)
                if test_acc > best_acc:
                    best_acc = test_acc

            history['iter'].append(it)
            history['train_loss'].append(losses['train'])
            history['val_loss'].append(losses['val'])
            history['test_accuracy'].append(test_acc)
            history['lr'].append(lr)

            star = " ★" if test_acc >= best_acc and it > 0 else ""
            print(f"  [{name}] {it:>6d} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | acc {test_acc:6.2f}%{star}")
            if carry_acc:
                print(f"           {' | '.join(f'{k}: {v}' for k, v in carry_acc.items())}")

        # Forward / backward
        with ctx:
            if lambda_aux > 0:
                logits, ce_loss, hidden = model(X, Y)
                # Compute aux loss in fp32 (outside autocast)
            else:
                _, loss = model(X, Y)
                ce_loss = loss

        if lambda_aux > 0:
            aux = self_modelling_loss(hidden, detach=detach_aux)
            loss = ce_loss + lambda_aux * aux
        else:
            aux = torch.tensor(0.0)

        if it % args.eval_interval == 0:
            history['aux_loss'].append(aux.item())
            # Track hidden norm
            if lambda_aux > 0:
                with torch.no_grad():
                    history['h_norm'].append(hidden.float().norm(dim=-1).mean().item())
            else:
                history['h_norm'].append(0.0)

        X, Y = get_batch('train')
        scaler.scale(loss).backward()
        if args.grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if it == 0:
            t0 = time.time()

    history['best_accuracy'] = best_acc
    elapsed = time.time() - t0
    print(f"  [{name}] Done. Best acc: {best_acc:.2f}% | Time: {elapsed:.0f}s")
    return dict(history)


# ============================================================================
#  Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Exp 14: nanoGPT 3-digit addition comparison")
    parser.add_argument("--num_train", type=int, default=50000)
    parser.add_argument("--num_test", type=int, default=2000)
    parser.add_argument("--num_digits", type=int, default=3)
    parser.add_argument("--n_layer", type=int, default=6)
    parser.add_argument("--n_head", type=int, default=6)
    parser.add_argument("--n_embd", type=int, default=384)
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_iters", type=int, default=20000)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_iters", type=int, default=200)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--eval_iters", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ── Shared dataset ──
    print("Generating shared dataset...")
    train_examples = generate_addition_dataset(args.num_train, args.num_digits, "reverse", seed=42)
    test_prompts = generate_test_prompts(args.num_test, args.num_digits, seed=9999)
    stoi, itos, vocab_size = build_char_tokenizer(train_examples)

    train_ids = np.array(encode("\n".join(train_examples) + "\n", stoi), dtype=np.uint16)
    val_examples = generate_addition_dataset(2000, args.num_digits, "reverse", seed=12345)
    val_ids = np.array(encode("\n".join(val_examples) + "\n", stoi), dtype=np.uint16)
    print(f"Train: {len(train_ids):,} tokens | Test: {len(test_prompts)} prompts")

    # ── Variants ──
    variants = [
        ("Plain_WD0.01",   0.0,  False, 0.01),
        ("Plain_WD0.1",    0.0,  False, 0.1),
        ("Aux_λ0.05",      0.05, False, 0.1),
        ("Aux_λ0.1",       0.1,  False, 0.1),
        ("Detach_λ0.05",   0.05, True,  0.1),
    ]

    all_results = {}
    for vname, lam, det, wd in variants:
        # Re-seed for fair comparison
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)

        all_results[vname] = train_variant(
            name=vname, lambda_aux=lam, detach_aux=det,
            train_ids=train_ids, val_ids=val_ids,
            test_prompts=test_prompts, stoi=stoi, itos=itos,
            vocab_size=vocab_size, args=args, weight_decay=wd,
        )

    # ── Save ──
    res_file = os.path.join(RESULTS_DIR, "14_addition_nanogpt.json")
    with open(res_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {res_file}")

    # ── Summary table ──
    print(f"\n{'Variant':<20s} {'Best Acc':>10s}")
    print("-" * 32)
    for vname, hist in all_results.items():
        print(f"{vname:<20s} {hist['best_accuracy']:>9.2f}%")


if __name__ == "__main__":
    main()
