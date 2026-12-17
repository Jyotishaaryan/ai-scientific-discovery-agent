"""Training and validation loop.

Purpose: train MobileNetV3 with identical settings for both experiments, keep the
checkpoint with the best VALIDATION accuracy (the test set is never used for selection),
and record per-epoch history so overfitting can be inspected.
"""
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


class TrainingError(RuntimeError):
    pass


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_loader(model, loader, device, criterion=None):
    model.eval()
    preds, targets, total_loss, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        if criterion is not None:
            total_loss += criterion(out, y).item() * len(y)
        preds.extend(out.argmax(1).cpu().tolist())
        targets.extend(y.cpu().tolist())
        n += len(y)
    return np.array(preds), np.array(targets), (total_loss / max(n, 1))


def train_model(model, train_ds, val_ds, training: dict, checkpoint_path, progress_cb=None) -> dict:
    """Returns {'history': [...], 'best_epoch': int, 'best_val_acc': float}; best weights are loaded back into the model."""
    device = get_device()
    seed = int(training["seed"])
    set_seed(seed)
    model.to(device)
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=training["batch_size"], shuffle=True, generator=g, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=training["batch_size"], shuffle=False, num_workers=0)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise TrainingError("No trainable parameters.")
    optimizer = torch.optim.AdamW(params, lr=training["lr"], weight_decay=training.get("weight_decay", 1e-4))
    criterion = nn.CrossEntropyLoss()
    history, best_acc, best_epoch = [], -1.0, 0
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        run_loss, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            if not torch.isfinite(loss):
                raise TrainingError("Loss became NaN/inf; try a lower learning rate.")
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        vp, vt, vloss = evaluate_loader(model, val_loader, device, criterion)
        val_acc = float((vp == vt).mean())
        rec = {"epoch": epoch, "train_loss": run_loss / n, "train_acc": correct / n, "val_loss": vloss, "val_acc": val_acc}
        history.append(rec)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), checkpoint_path)
        if progress_cb:
            progress_cb(rec)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return {"history": history, "best_epoch": best_epoch, "best_val_acc": best_acc}
