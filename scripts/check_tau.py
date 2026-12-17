"""τ_ac が、一方向のゆっくりした変化で水増しされていないかを調べる。

前半・後半だけの τ と、直線的な変化を除いた τ を、元の τ と並べて CSV にする。
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from src.metrics import autocorrelation_time, cosine_steps  # noqa: E402

root = Path(__file__).resolve().parent.parent
w = csv.writer(sys.stdout)
w.writerow(["run", "tau", "tau_first_half", "tau_second_half", "tau_detrended", "trend_share", "max_step"])
for f in sorted((root / "outputs/sweep").glob("*/checkpoint.npz")):
    e = np.load(f)["embs"].astype(float)
    e = e[int(len(e) * 0.2):]
    z = e - e.mean(0)
    t = np.arange(len(z)) - (len(z) - 1) / 2
    line = np.outer(t, t @ z / (t @ t))
    h = len(e) // 2
    vals = [autocorrelation_time(x)[0] for x in (e, e[:h], e[h:], z - line)]
    w.writerow([f.parent.name] + [f"{v:.2f}" for v in vals]
               + [f"{(line ** 2).sum() / (z ** 2).sum():.2f}", f"{cosine_steps(e).max():.3f}"])
