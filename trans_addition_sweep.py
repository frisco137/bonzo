import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import json
import os

# --- 1. Experimental Setup & Data Preparation ---
P = 97
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

X = torch.cartesian_prod(torch.arange(P), torch.arange(P)).to(device)
y = (X[:, 0] + X[:, 1]) % P

torch.manual_seed(42)
indices = torch.randperm(len(X))
split_idx = len(X) // 2

train_idx = indices[:split_idx]
test_idx = indices[split_idx:]

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

# --- 2. Model Architecture ---
class ModularMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(P, 128)
        self.fc1 = nn.Linear(128 * 2, 512)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(512, P)
        
    def forward(self, x):
        e1 = self.emb(x[:, 0])
        e2 = self.emb(x[:, 1])
        e = torch.cat([e1, e2], dim=-1) 
        
        h = self.relu(self.fc1(e))
        logits = self.fc2(h)
        return logits, h

def proj(h):
    return h / (h.norm(dim=-1, keepdim=True) + 1e-8)

# --- 3. Training Engine ---
def train_variant(wd, lambda_aux, name, epochs=20000, log_freq=1000):
    print(f"\n--- Starting: {name} ---")
    model = ModularMLP().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    
    criterion_ce = nn.CrossEntropyLoss()
    criterion_mse = nn.MSELoss()
    
    history = {'steps': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        logits, h = model(X_train)
        loss_ce = criterion_ce(logits, y_train)
        
        loss_aux = 0
        if lambda_aux > 0:
            loss_aux = criterion_mse(h, proj(h))
            
        loss_total = loss_ce + lambda_aux * loss_aux
        
        loss_total.backward()
        optimizer.step()
        
        # Logging & Validation
        if epoch % log_freq == 0:
            model.eval()
            with torch.no_grad():
                # Train Accuracy
                train_preds = torch.argmax(logits, dim=1)
                train_acc = (train_preds == y_train).float().mean().item()
                
                # Validation Accuracy
                val_logits, _ = model(X_test)
                val_preds = torch.argmax(val_logits, dim=1)
                val_acc = (val_preds == y_test).float().mean().item()
                
            history['steps'].append(epoch)
            history['train_acc'].append(train_acc) 
            history['val_acc'].append(val_acc)
            
            # Formatted to print percentages
            print(f"Epoch {epoch:5d} | Train Acc: {train_acc*100:.1f}% | Val Acc: {val_acc*100:.1f}%")
            
    return history

# --- 4. Run the 3 Variants ---
variants = {
    "Plain (wd=0.001)": {"wd": 0.001, "aux": 0.0},
    "Aux Loss (wd=0.001, aux=0.01)": {"wd": 0.001, "aux": 0.01},
    "Aux Loss (wd=0.001, aux=0.05)": {"wd": 0.001, "aux": 0.05},
    "Aux Loss (wd=0.001, aux=0.1)": {"wd": 0.001, "aux": 0.1},
    "High L2 (wd=0.01)": {"wd": 0.01, "aux": 0.0},
    "L2 on LSD (wd=0.05)": {"wd": 0.05, "aux": 0.0},
}

results = {}
for name, params in variants.items():
    results[name] = train_variant(
        wd=params["wd"], 
        lambda_aux=params["aux"], 
        name=name, 
        epochs=20000, 
        log_freq=1000
    )

# --- 5. Save Logs ---
log_file = "experiment_logs.json"
with open(log_file, "w") as f:
    json.dump(results, f, indent=4)
print(f"\nLogs successfully saved to: {os.path.abspath(log_file)}")

# --- 6. Unified Plotting & Saving ---
plt.figure(figsize=(12, 8))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'] 

for i, (name, hist) in enumerate(results.items()):
    steps = hist['steps']
    c = colors[i]
    plt.plot(steps, hist['train_acc'], linestyle='--', color=c, alpha=0.6, label=f"{name} (Train)")
    plt.plot(steps, hist['val_acc'], linestyle='-', color=c, linewidth=2, label=f"{name} (Val)")

# Y-axis bounds set from 0 to 1 for percentage representation
plt.ylim(-0.05, 1.05)
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Modular Addition (a + b mod 97): Accuracy Over Time')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, which="both", ls="--", alpha=0.3)
plt.tight_layout()

plot_file = "accuracy_curve.png"
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
print(f"Plot successfully saved to: {os.path.abspath(plot_file)}")