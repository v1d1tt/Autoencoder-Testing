"""One training recipe for every model, so that only the model changes."""

import torch
import torch.nn.functional as F

EPOCHS = 20
BATCH = 256
LR = 2e-3


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_float(images: torch.Tensor) -> torch.Tensor:
    """uint8 (N, 28, 28) to float (N, 1, 28, 28) in [0, 1]."""
    return images.unsqueeze(1).float() / 255


def batches(images: torch.Tensor, size: int = 2000):
    for i in range(0, len(images), size):
        yield to_float(images[i : i + size])


def fit(model, train, val, seed: int, labels=None, epochs: int = EPOCHS) -> list[dict]:
    """Train, then load the weights of the epoch with the best validation loss.

    labels: a (train_y, val_y) pair for the classifier, None for the autoencoders.
    """
    dev = next(model.parameters()).device
    train, val = train.to(dev), val.to(dev)
    if labels is not None:
        ty, vy = labels[0].to(dev), labels[1].to(dev)
    steps = len(train) // BATCH
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps * epochs)
    order = torch.Generator().manual_seed(seed)

    def loss_of(x, y):
        return model.loss(x) if y is None else F.cross_entropy(model(x), y)

    history, best, best_state = [], float("inf"), None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(train), generator=order).to(dev)
        total = torch.zeros((), device=dev)
        for i in range(steps):
            idx = perm[i * BATCH : (i + 1) * BATCH]
            loss = loss_of(to_float(train[idx]), None if labels is None else ty[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach()

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for i in range(0, len(val), 2000):
                x = to_float(val[i : i + 2000])
                y = None if labels is None else vy[i : i + 2000]
                val_total += loss_of(x, y).item() * len(x)
        val_loss = val_total / len(val)
        history.append({"train": total.item() / steps, "val": val_loss})
        if val_loss < best:
            best = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return history
