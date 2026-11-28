# Sparse Knowledge Distillation via Proximal Optimisation

**Team SirCook:** Russel Gandhi (BA2025041), Pratyush Prasad (BA2025034), Naman Sharma (BA2025025)

A CNN teacher (1.87M params) is distilled into an MLP student (784-300-100-10, 266k weights)
while the student may keep at most `k` non-zero weights:

    min_w  F_KD(w)   s.t.  ||w||_0 <= k

We solve this with **iterative hard thresholding (IHT)**: accelerated proximal gradient where the
prox is "keep the k largest weights". The solver also has a backtracking line search, a gradual
budget schedule, and a short fine-tune on the final support. Full write-up: [report.pdf](report.pdf).

## Results (Fashion-MNIST, test accuracy)

| model | non-zero weights | storage | test % |
|---|---|---|---|
| teacher CNN | 1,867,850 | - | 92.88 |
| dense KD student | 266,200 | 1,041 KB | 90.08 |
| KD + IHT 50% | 133,100 | 1,041 KB | 89.65 |
| KD + IHT 20% | 53,240 | 418 KB | 89.73 |
| KD + IHT 5% | 13,310 | 106 KB | 89.17 |
| KD + IHT 2% | 5,324 | 43 KB | 88.86 |
| KD + IHT 1% | 2,662 | 22 KB | 88.09 |

Keeping 1% of the weights costs 2 points of accuracy; down to 20% there's no real loss.

## Run

Needs Python 3.10+, `torch`, `torchvision`, `matplotlib`. A GPU is optional but much faster.

```
pip install torch torchvision matplotlib
python run.py
```

This trains the teacher (~3 min on a GPU, reused if `results/teacher.pt` exists), then the dense
student and the 5 budgets (~1 min each). It writes `results/results.json` and two figures.
Fashion-MNIST is downloaded to `data/` on the first run.

## Files

- `sparse_kd.py` - data, models, KD loss, hard-threshold prox and the training loop
- `run.py` - teacher, all student runs, figures
- `report.pdf` - the report
