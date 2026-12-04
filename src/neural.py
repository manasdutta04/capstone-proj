"""A small PyTorch network for cancellation risk, with a plain training loop."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
HIDDEN = (64, 32)


def seed_everything(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


class CancelMLP(nn.Module):
    """input -> [Linear -> BatchNorm -> ReLU] x 2 -> Linear(1) producing a logit."""

    def __init__(self, n_inputs, hidden=HIDDEN):
        super().__init__()
        h1, h2 = hidden
        self.fc1 = nn.Linear(n_inputs, h1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.bn2 = nn.BatchNorm1d(h2)
        self.out = nn.Linear(h2, 1)
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)          # logits; no batch norm or activation on the output


def parameter_count_by_formula(n_inputs, hidden=HIDDEN):
    """Linear layers: inputs x outputs + biases; batch norm: one scale and one shift per unit."""
    sizes = [n_inputs, *hidden, 1]
    linear = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
    batchnorm = sum(2 * h for h in hidden)
    return linear, batchnorm


@torch.no_grad()
def predict_logits(model, X):
    model.eval()
    return model(torch.as_tensor(X, dtype=torch.float32)).numpy()


def train_model(X_train, y_train, X_val, y_val, epochs=60, patience=8, batch_size=256, lr=1e-3):
    """Train with Adam, weighted BCE, ReduceLROnPlateau and early stopping on validation PR-AUC.

    Returns the model loaded with its best weights, the best state_dict and the epoch history.
    """
    seed_everything()
    model = CancelMLP(X_train.shape[1])
    pos_weight = torch.tensor((y_train == 0).sum() / (y_train == 1).sum(), dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    loader = DataLoader(
        TensorDataset(torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(y_train, dtype=torch.float32)),
        batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED))

    history, best_score, best_state, best_epoch, waited = [], -np.inf, None, 0, 0
    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        model.train()
        total, seen = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()              # 1. zero the gradients
            logits = model(xb)                 # 2. forward pass
            loss = criterion(logits, yb)       # 3. loss
            loss.backward()                    # 4. backward pass
            optimizer.step()                   # 5. optimiser step
            total += loss.item() * len(xb)
            seen += len(xb)

        val_pr_auc = average_precision_score(y_val, predict_logits(model, X_val))
        scheduler.step(val_pr_auc)
        improved = val_pr_auc > best_score
        if improved:
            best_score, best_epoch, waited = val_pr_auc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        history.append({"epoch": epoch, "train_loss": total / seen, "val_pr_auc": val_pr_auc,
                        "learning_rate": current_lr, "best_so_far": "yes" if improved else ""})
        if waited >= patience:
            break

    model.load_state_dict(best_state)
    return model, best_state, history, best_epoch
