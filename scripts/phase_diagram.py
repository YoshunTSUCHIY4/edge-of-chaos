"""相図（4 枚のヒートマップ）、コンタクトシート、sweep_summary.csv を作る。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.util import resolve  # noqa: E402

PANELS = [
    ("activity", "Activity (mean cosine step)", "{:.3f}"),
    ("fluctuation", "Fluctuation (variance of step)", "{:.1e}"),
    ("tau_ac", "Autocorrelation time (frames)", "{:.1f}"),
    ("nameability", "Nameability (mean max prob.)", "{:.2f}"),
]


def heatmaps(df, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
    censored = df.pivot(index="s", columns="g", values="tau_censored")
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#eeeeee")
    for ax, (col, title, fmt) in zip(axes.flat, PANELS):
        p = df.pivot(index="s", columns="g", values=col).astype(float)
        v = p.to_numpy()
        im = ax.imshow(np.ma.masked_invalid(v), origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(range(p.shape[1]), [f"{x:g}" for x in p.columns])
        ax.set_yticks(range(p.shape[0]), [f"{x:g}" for x in p.index])
        ax.set_xlabel("g (feedback)")
        ax.set_ylabel("s (strength)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks(np.arange(-.5, p.shape[1]), minor=True)
        ax.set_yticks(np.arange(-.5, p.shape[0]), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        for (i, j), x in np.ndenumerate(v):
            text = "n/a" if np.isnan(x) else fmt.format(x)
            if col == "tau_ac" and censored.iloc[i, j] == True:  # noqa: E712
                text = "≥" + text
            dark = not np.isnan(x) and im.norm(x) > 0.55
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    color="white" if dark else "#222222")
        fig.colorbar(im, ax=ax, shrink=0.85).outline.set_visible(False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def contact_sheet(df, sweep, path, cell):
    """行 = s（上ほど大きい）、列 = g。各実行の最後のフレーム。"""
    ss, gs = sorted(df.s.unique(), reverse=True), sorted(df.g.unique())
    pad = 22
    sheet = np.full((len(ss) * (cell + pad), len(gs) * (cell + 4), 3), 255, np.uint8)
    for i, s in enumerate(ss):
        for j, g in enumerate(gs):
            frames = sorted((sweep / f"s{s:.2f}_g{g:.2f}" / "frames").glob("*.png"))
            y, x = i * (cell + pad), j * (cell + 4)
            cv2.putText(sheet, f"s={s:g} g={g:g}", (x + 2, y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
            if frames:
                img = cv2.resize(cv2.imread(str(frames[-1])), (cell, cell), interpolation=cv2.INTER_AREA)
                sheet[y + pad:y + pad + cell, x:x + cell] = img
    cv2.imwrite(str(path), sheet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="outputs/sweep")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    sweep, out = resolve(args.sweep), resolve(args.out)
    rows = [json.loads(p.read_text()) for p in sorted(sweep.glob("*/summary.json"))]
    if not rows:
        raise SystemExit(f"{sweep} に完了した実行がありません")
    df = pd.DataFrame(rows).sort_values(["s", "g"])
    df.to_csv(out / "sweep_summary.csv", index=False)
    heatmaps(df, out / "phase_diagram.png")
    contact_sheet(df, sweep, out / "contact_sheet.jpg", 160)
    print(df[["s", "g"] + [p[0] for p in PANELS] + ["tau_censored"]].to_string(index=False))
    valid = df.dropna(subset=["tau_ac"])
    if len(valid):
        b = valid.loc[valid.tau_ac.idxmax()]
        print(f"max tau_ac: s={b.s} g={b.g} tau={b.tau_ac:.2f} "
              f"censored={b.tau_censored} nameability={b.nameability:.3f}")


if __name__ == "__main__":
    main()
