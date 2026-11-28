# Train the teacher, then the dense KD student and KD + IHT at each budget.
# Writes results/results.json and two figures.
import argparse
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from sparse_kd import (load_data, batches, augment, evaluate, weights, TeacherCNN, StudentMLP,
                       IHT, FixedMask, train)

BUDGETS = [0.5, 0.2, 0.05, 0.02, 0.01]
OUT = "results"


def train_teacher(data, dev, epochs=15):
    # plain SGD here, the teacher isn't part of the optimisation study
    model = TeacherCNN().to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=5e-4)
    xtr, ytr = data["train"]
    total = epochs * math.ceil(len(ytr) / 128)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))
    for ep in range(epochs):
        model.train()
        for xb, yb in batches((xtr, ytr), 128):
            loss = F.cross_entropy(model(augment(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        print(f"teacher ep {ep + 1:2d}  val {evaluate(model, *data['val']):.4f}")
    return model


def run_student(data, tl, budget, args):
    torch.manual_seed(0)  # same init for every run
    dev = tl.device
    model = StudentMLP().to(dev)
    d = sum(w.numel() for w in weights(model))
    t0 = time.time()
    tag = "dense" if budget == 1.0 else f"iht {budget:g}"
    reg = None if budget == 1.0 else IHT(int(budget * d))
    hist = train(model, data, tl, reg, args.epochs, tag=tag)
    pre_ft = evaluate(model, *data["test"])
    if reg:  # fine-tune the surviving weights
        hist += train(model, data, tl, FixedMask(model), args.ft_epochs, lr=0.01, tag=tag + " ft")
    ws = weights(model)
    nnz = sum(int((w != 0).sum()) for w in ws)
    return {
        "budget": budget,
        "test_acc": evaluate(model, *data["test"]),
        "pre_ft_test_acc": pre_ft,
        "val_acc": evaluate(model, *data["val"]),
        "nnz": nnz,
        "k": int(budget * d),
        "layer_density": [int((w != 0).sum()) / w.numel() for w in ws],
        "neurons_alive": [int((w != 0).any(1).sum()) for w in ws[:-1]],
        "sparse_kb": (nnz * 8 + sum(l.bias.numel() for l in model.layers) * 4) / 1024,
        "seconds": time.time() - t0,
        "history": hist,
    }


def plots(res):
    runs = res["runs"]
    dense = runs[0]
    sparse = runs[1:]

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot([r["nnz"] for r in sparse], [100 * r["test_acc"] for r in sparse], "o-", label="KD + IHT")
    ax.axhline(100 * dense["test_acc"], ls="--", c="gray", label="dense KD student")
    ax.axhline(100 * res["teacher_test_acc"], ls=":", c="k", label="teacher CNN")
    for r in sparse:
        ax.annotate(f"{100 * r['budget']:g}%", (r["nnz"], 100 * r["test_acc"]),
                    textcoords="offset points", xytext=(4, -12), fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(min(100 * r["test_acc"] for r in sparse) - 0.6, 100 * res["teacher_test_acc"] + 0.4)
    ax.set_xlabel("non-zero weights")
    ax.set_ylabel("test accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "accuracy_vs_budget.png"), dpi=200)

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    names = ["784x300", "300x100", "100x10"]
    width = 0.8 / len(sparse)
    for i, r in enumerate(sparse):
        xs = [j + (i - len(sparse) / 2 + 0.5) * width for j in range(3)]
        ax.bar(xs, [100 * v for v in r["layer_density"]], width, label=f"{100 * r['budget']:g}%")
    ax.set_xticks(range(3), names)
    ax.set_yscale("log")
    ax.set_ylabel("weights kept in layer (%)")
    ax.legend(title="budget", fontsize=7, title_fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "layer_density.png"), dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--ft-epochs", type=int, default=5)
    ap.add_argument("--budgets", type=float, nargs="+", default=BUDGETS)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_data(device=dev)

    torch.manual_seed(0)
    path = os.path.join(OUT, "teacher.pt")
    if os.path.exists(path):
        teacher = TeacherCNN().to(dev)
        teacher.load_state_dict(torch.load(path, map_location=dev))
    else:
        teacher = train_teacher(data, dev)
        torch.save(teacher.state_dict(), path)
    teacher.eval()
    # teacher logits are fixed, so compute them once
    with torch.no_grad():
        tl = torch.cat([teacher(xb) for (xb,) in batches((data["train"][0],), 2000, False)])
    res = {"teacher_test_acc": evaluate(teacher, *data["test"]),
           "teacher_params": sum(p.numel() for p in teacher.parameters()), "runs": []}
    print(f"teacher test acc {res['teacher_test_acc']:.4f}")

    for b in [1.0] + args.budgets:
        r = run_student(data, tl, b, args)
        res["runs"].append(r)
        print(f"==> {b:g}: test {r['test_acc']:.4f}  nnz {r['nnz']}  neurons {r['neurons_alive']}")
        with open(os.path.join(OUT, "results.json"), "w") as f:
            json.dump(res, f, indent=1)

    plots(res)
    print("\nbudget   nnz      test %")
    for r in res["runs"]:
        print(f"{100 * r['budget']:5g}%  {r['nnz']:7d}  {100 * r['test_acc']:.2f}")


if __name__ == "__main__":
    main()
