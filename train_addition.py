"""
train_addition.py  –  Train nanoGPT on 3-digit addition (reverse format)
=========================================================================
Based on "Teaching Arithmetic to Small Transformers" (Lee & Sreenivasan, 2023)

Reverse format:  $123+456=975$   (answer 579 is reversed to 975)

Usage:
    python train_addition.py                     # defaults: GPU, 20k iters
    python train_addition.py --device cpu        # CPU training
    python train_addition.py --max_iters 50000   # longer training
"""

import os, sys, math, time, json, random, argparse, pickle
from dataclasses import dataclass
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

# ============================================================================
#  1.  DATASET GENERATION
# ============================================================================

def generate_addition_dataset(num_samples, num_digits=3, data_format="reverse", seed=42):
    rng = random.Random(seed)
    hi = 10 ** num_digits - 1
    examples, seen = [], set()
    while len(examples) < num_samples:
        a, b = rng.randint(0, hi), rng.randint(0, hi)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        c = a + b
        c_str = str(c)[::-1] if data_format == "reverse" else str(c)
        examples.append(f"${a}+{b}={c_str}$")
    return examples


def generate_test_prompts(num_samples, num_digits=3, seed=9999):
    rng = random.Random(seed)
    hi = 10 ** num_digits - 1
    prompts, seen = [], set()
    while len(prompts) < num_samples:
        a, b = rng.randint(0, hi), rng.randint(0, hi)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        prompts.append((f"${a}+{b}=", a + b))
    return prompts


def build_char_tokenizer(examples):
    all_chars = set()
    for ex in examples:
        all_chars.update(ex)
    all_chars.update("0123456789+=\n$")
    chars = sorted(all_chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return stoi, itos, len(chars)


def encode(s, stoi):
    return [stoi[c] for c in s]

def decode(l, itos):
    return "".join([itos[i] for i in l])


# ============================================================================
#  2.  MODEL DEFINITION  (nanoGPT)
# ============================================================================

def new_gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(
        math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.flash = hasattr(F, 'scaled_dot_product_attention')
        if not self.flash:
            self.register_buffer("causal_mask",
                torch.tril(torch.ones(config.block_size, config.block_size))
                .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.flash:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None,
                dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.causal_mask[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
    def forward(self, x):
        return self.dropout(self.c_proj(new_gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 16
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = True


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def get_num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        b, t = idx.size()
        assert t <= self.config.block_size
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        decay, no_decay = set(), set()
        whitelist = (nn.Linear,)
        blacklist = (nn.LayerNorm, LayerNorm, nn.Embedding)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = f"{mn}.{pn}" if mn else pn
                if pn.endswith('bias'):
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist):
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist):
                    no_decay.add(fpn)
        decay.discard('lm_head.weight')
        param_dict = {pn: p for pn, p in self.named_parameters()}
        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(decay)], "weight_decay": weight_decay},
            {"params": [param_dict[pn] for pn in sorted(no_decay)], "weight_decay": 0.0},
        ]
        import inspect
        use_fused = (device_type == 'cuda') and ('fused' in inspect.signature(torch.optim.AdamW).parameters)
        extra = dict(fused=True) if use_fused else dict()
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ============================================================================
#  3.  EVALUATION  (FIXED: greedy decoding with top_k=1)
# ============================================================================

def _count_carries(a, b):
    carry, n = 0, 0
    while a > 0 or b > 0:
        s = (a % 10) + (b % 10) + carry
        if s >= 10:
            n += 1; carry = 1
        else:
            carry = 0
        a //= 10; b //= 10
    return n


def evaluate_accuracy(model, test_prompts, stoi, itos, device,
                      num_digits=3, batch_size=128):
    """Evaluate exact-match accuracy with GREEDY decoding (deterministic)."""
    model.eval()
    correct, total = 0, len(test_prompts)
    max_answer_len = num_digits + 2
    carry_counts = {}

    # Group by prompt length for batching
    length_groups = {}
    for prompt_str, gt in test_prompts:
        ids = encode(prompt_str, stoi)
        length_groups.setdefault(len(ids), []).append((prompt_str, gt, ids))

    for plen, group in length_groups.items():
        for batch_start in range(0, len(group), batch_size):
            batch = group[batch_start:batch_start + batch_size]
            x = torch.stack([torch.tensor(ids, dtype=torch.long, device=device)
                             for _, _, ids in batch])
            with torch.no_grad():
                y = model.generate(x, max_answer_len, temperature=1.0, top_k=1)

            for i, (prompt_str, gt, _) in enumerate(batch):
                generated = decode(y[i].tolist(), itos)
                after_eq = generated[len(prompt_str):]
                pred_str = after_eq.split('$')[0][::-1]

                parts = prompt_str.replace('$', '').split('+')
                a_val = int(parts[0])
                b_val = int(parts[1].split('=')[0])
                nc = _count_carries(a_val, b_val)
                carry_counts.setdefault(nc, {'correct': 0, 'total': 0})
                carry_counts[nc]['total'] += 1

                try:
                    if int(pred_str) == gt:
                        correct += 1
                        carry_counts[nc]['correct'] += 1
                except ValueError:
                    pass

    acc = correct / total * 100
    carry_acc = {}
    for k in sorted(carry_counts):
        cc = carry_counts[k]
        carry_acc[f"carry_{k}"] = f"{cc['correct']}/{cc['total']} ({cc['correct']/cc['total']*100:.1f}%)"
    model.train()
    return acc, carry_acc


# ============================================================================
#  4.  MAIN (standalone training)
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--eval_iters", type=int, default=20)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--compile", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    if args.out_dir is None:
        args.out_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(args.out_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = args.device
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    dtype = 'bfloat16' if (device_type == 'cuda' and torch.cuda.is_bf16_supported()) else 'float16'
    ptdtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16}.get(dtype, torch.float32)
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    print("Generating dataset...")
    train_examples = generate_addition_dataset(args.num_train, args.num_digits, "reverse", seed=42)
    test_prompts = generate_test_prompts(args.num_test, args.num_digits, seed=9999)
    stoi, itos, vocab_size = build_char_tokenizer(train_examples)

    train_text = "\n".join(train_examples) + "\n"
    train_ids = np.array(encode(train_text, stoi), dtype=np.uint16)
    val_examples = generate_addition_dataset(2000, args.num_digits, "reverse", seed=12345)
    val_text = "\n".join(val_examples) + "\n"
    val_ids = np.array(encode(val_text, stoi), dtype=np.uint16)

    print(f"Vocab: {vocab_size} | Train tokens: {len(train_ids):,} | Test prompts: {len(test_prompts)}")

    model_config = GPTConfig(block_size=args.block_size, vocab_size=vocab_size,
                              n_layer=args.n_layer, n_head=args.n_head,
                              n_embd=args.n_embd, dropout=args.dropout, bias=True)
    model = GPT(model_config).to(device)
    print(f"Parameters: {model.get_num_params()/1e6:.2f}M")

    scaler = torch.amp.GradScaler(device, enabled=(dtype == 'float16'))
    optimizer = model.configure_optimizers(args.weight_decay, args.learning_rate,
                                            (args.beta1, args.beta2), device_type)
    block_size = args.block_size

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

    def get_lr(it):
        min_lr = args.learning_rate / 10
        if it < args.warmup_iters:
            return args.learning_rate * it / args.warmup_iters
        if it > args.max_iters:
            return min_lr
        decay_ratio = (it - args.warmup_iters) / (args.max_iters - args.warmup_iters)
        return min_lr + 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) * (args.learning_rate - min_lr)

    results = {'iter': [], 'train_loss': [], 'val_loss': [], 'test_accuracy': [], 'lr': []}
    best_accuracy = 0.0
    X, Y = get_batch('train')
    t0 = time.time()

    for it in range(args.max_iters + 1):
        lr = get_lr(it)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        if it % args.eval_interval == 0:
            model.eval()
            losses = {}
            for split in ['train', 'val']:
                ls = torch.zeros(args.eval_iters)
                for k in range(args.eval_iters):
                    xb, yb = get_batch(split)
                    with ctx:
                        _, loss = model(xb, yb)
                    ls[k] = loss.item()
                losses[split] = ls.mean().item()
            model.train()

            if it == 0:
                test_acc = 0.0
            else:
                test_acc, carry_acc = evaluate_accuracy(model, test_prompts, stoi, itos, device, args.num_digits)
                if test_acc > best_accuracy:
                    best_accuracy = test_acc

            results['iter'].append(it)
            results['train_loss'].append(losses['train'])
            results['val_loss'].append(losses['val'])
            results['test_accuracy'].append(test_acc)
            results['lr'].append(lr)
            print(f"iter {it:>6d} | train {losses['train']:.4f} | val {losses['val']:.4f} | "
                  f"acc {test_acc:6.2f}% | lr {lr:.2e}")

        with ctx:
            _, loss = model(X, Y)
        X, Y = get_batch('train')
        scaler.scale(loss).backward()
        if args.grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    print(f"\nBest accuracy: {best_accuracy:.2f}%")
    with open(os.path.join(args.out_dir, 'training_results.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
