# Sparse knowledge distillation: data, models, KD loss and the IHT solver.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

MEAN, STD = 0.2860, 0.3530  # Fashion-MNIST pixel stats


# ---------------- data ----------------

def load_data(root="data", device="cpu", val_size=5000):
    # 55k train / 5k val / 10k test, kept on the device as tensors
    def to_xy(ds):
        x = (ds.data.float() / 255.0 - MEAN) / STD
        return x.unsqueeze(1).to(device), ds.targets.long().to(device)

    xtr, ytr = to_xy(datasets.FashionMNIST(root, train=True, download=True))
    xte, yte = to_xy(datasets.FashionMNIST(root, train=False, download=True))
    perm = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0)).to(device)
    va, tr = perm[:val_size], perm[val_size:]
    return {"train": (xtr[tr], ytr[tr]), "val": (xtr[va], ytr[va]), "test": (xte, yte)}


def batches(tensors, bs, shuffle=True):
    n = tensors[0].shape[0]
    dev = tensors[0].device
    idx = torch.randperm(n, device=dev) if shuffle else torch.arange(n, device=dev)
    for s in range(0, n, bs):
        b = idx[s:s + bs]
        yield tuple(t[b] for t in tensors)


def augment(x, pad=2):
    # random flip + random shift, only used for the teacher
    n, _, h, w = x.shape
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(n, 1, 1, 1), x.flip(3), x)
    xp = F.pad(x, (pad,) * 4, value=float(x.min()))[:, 0]
    i = torch.randint(0, 2 * pad + 1, (n, 1, 1), device=x.device)
    j = torch.randint(0, 2 * pad + 1, (n, 1, 1), device=x.device)
    r = i + torch.arange(h, device=x.device).view(1, h, 1)
    c = j + torch.arange(w, device=x.device).view(1, 1, w)
    return xp[torch.arange(n, device=x.device).view(n, 1, 1), r, c].unsqueeze(1)


# ---------------- models ----------------

class TeacherCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(a, b):
            return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]

        self.features = nn.Sequential(*block(1, 64), *block(64, 64), nn.MaxPool2d(2),
                                      *block(64, 128), *block(128, 128), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 49, 256),
                                        nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


class StudentMLP(nn.Module):
    # 784-300-100-10
    def __init__(self, sizes=(784, 300, 100, 10)):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))

    def forward(self, x):
        x = x.flatten(1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


def weights(model):
    # only weight matrices count towards the budget, not biases
    return [m.weight for m in model.modules() if isinstance(m, nn.Linear)]


@torch.no_grad()
def evaluate(model, x, y, bs=2000):
    model.eval()
    correct = sum(int((model(xb).argmax(1) == yb).sum()) for xb, yb in batches((x, y), bs, False))
    model.train()
    return correct / len(y)


# ---------------- loss ----------------

def kd_loss(s_logits, t_logits, y, T=4.0, alpha=0.9):
    # alpha * T^2 * KL(teacher || student) + (1 - alpha) * CE
    ce = F.cross_entropy(s_logits, y)
    log_ps = F.log_softmax(s_logits / T, dim=1)
    log_pt = F.log_softmax(t_logits / T, dim=1)
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(1).mean()
    return alpha * T * T * kl + (1 - alpha) * ce


# ---------------- prox / IHT ----------------

def topk_masks(ws, k):
    # projection onto {||w||_0 <= k}: keep the k largest |w| across all layers
    flat = torch.cat([w.reshape(-1) for w in ws])
    if k >= flat.numel():
        return [torch.ones_like(w) for w in ws]
    keep = torch.zeros_like(flat)
    keep[torch.topk(flat.abs(), k, sorted=False).indices] = 1.0
    return [m.view_as(w) for m, w in zip(keep.split([w.numel() for w in ws]), ws)]


class IHT:
    # hard threshold after every step; budget goes from d down to k on a
    # cubic schedule over the first `ramp` fraction of training
    def __init__(self, k, ramp=0.5):
        self.k, self.ramp, self.total = k, ramp, None

    def k_at(self, it, d):
        r = int(self.ramp * self.total)
        if it >= r:
            return self.k
        return int(self.k + (d - self.k) * (1 - it / r) ** 3)

    @torch.no_grad()
    def prox(self, model, it):
        ws = weights(model)
        d = sum(w.numel() for w in ws)
        for w, m in zip(ws, topk_masks(ws, self.k_at(it, d))):
            w.mul_(m)


class FixedMask:
    # fine-tuning: keep the support found by IHT
    def __init__(self, model):
        self.masks = [(w != 0).float() for w in weights(model)]

    @torch.no_grad()
    def prox(self, model, it):
        for w, m in zip(weights(model), self.masks):
            w.mul_(m)


# ---------------- solver ----------------

def train(model, data, tlogits, reg=None, epochs=20, lr=0.05, beta=0.9, bs=128, tag="", log=print):
    # accelerated proximal gradient:
    #   y = w + beta (w - w_prev);  w+ = prox(y - eta grad F(y))
    # eta: warm-up + cosine, then halved until the quadratic upper bound holds
    xtr, ytr = data["train"]
    params = list(model.parameters())
    w_prev = [p.detach().clone() for p in params]
    steps = math.ceil(len(ytr) / bs)
    total = epochs * steps
    if isinstance(reg, IHT):
        reg.total = total
    loss_fn = lambda xb, tb, yb: kd_loss(model(xb), tb, yb)
    it, hist = 0, []
    model.train()
    for ep in range(epochs):
        run, nback = 0.0, 0
        for xb, yb, tb in batches((xtr, ytr, tlogits), bs):
            eta = lr * 0.5 * (1 + math.cos(math.pi * it / total)) * min(1.0, (it + 1) / steps)
            with torch.no_grad():  # extrapolate
                for p, q in zip(params, w_prev):
                    diff = p - q
                    q.copy_(p)
                    p.add_(diff, alpha=beta)
            loss = loss_fn(xb, tb, yb)
            for p in params:
                p.grad = None
            loss.backward()
            with torch.no_grad():
                y = [p.detach().clone() for p in params]
                g = [p.grad for p in params]
                for _ in range(20):  # backtracking
                    for p, yp, gp in zip(params, y, g):
                        p.copy_(yp).add_(gp, alpha=-eta)
                    if reg:
                        reg.prox(model, it)
                    lin = sum(float((gp * (p - yp)).sum()) for p, yp, gp in zip(params, y, g))
                    sq = sum(float(((p - yp) ** 2).sum()) for p, yp in zip(params, y))
                    if loss_fn(xb, tb, yb).item() <= loss.item() + lin + sq / (2 * eta) + 1e-7:
                        break
                    eta *= 0.5
                    nback += 1
            run += loss.item()
            it += 1
        ws = weights(model)
        rec = {"epoch": ep + 1, "loss": run / steps, "val_acc": evaluate(model, *data["val"]),
               "density": sum(int((w != 0).sum()) for w in ws) / sum(w.numel() for w in ws),
               "backtracks": nback / steps}
        hist.append(rec)
        log(f"{tag} ep {ep + 1:2d}  loss {rec['loss']:.4f}  val {rec['val_acc']:.4f}  "
            f"density {rec['density']:.4f}")
    return hist
