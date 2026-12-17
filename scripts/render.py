"""本番 (600) と比較用 2 本 (150) を生成し、MP4 と左右比較動画を書き出す。"""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.loop import Engine  # noqa: E402
from src.util import code_version, load_config, require_clean, resolve, with_point  # noqa: E402


def write_mp4(path, frames, fps):
    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=2,
                            pixelformat="yuv420p",
                            ffmpeg_params=["-preset", "veryfast", "-crf", "18"]) as w:
        for f in frames:
            w.append_data(f)


def read(run, n):
    return (imageio.imread(p) for p in sorted((run / "frames").glob("*.png"))[:n])


def main():
    ap = argparse.ArgumentParser()
    for name in ("edge", "fixed", "chaos"):
        ap.add_argument(f"--{name}", nargs=2, type=float, metavar=("S", "G"), required=True)
    ap.add_argument("--max-minutes", type=float, default=45)
    args = ap.parse_args()
    require_clean()
    deadline = time.time() + args.max_minutes * 60
    cfg = load_config()
    eng = Engine(cfg)
    r, out = cfg["render"], resolve("outputs/final")
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for name in ("edge", "fixed", "chaos"):
        s, g = getattr(args, name)
        n = r["n_frames"] if name == "edge" else r["n_frames_compare"]
        run = resolve("outputs/render") / f"{name}_s{s:.2f}_g{g:.2f}"
        res = eng.run(with_point(cfg, s, g), run, n, deadline)
        if res is None:
            print("PAUSED")
            sys.exit(3)
        write_mp4(out / f"{name}.mp4", read(run, n), r["fps"])
        shutil.copy(run / "metrics.csv", out / f"{name}_metrics.csv")
        runs[name] = (run, res)
    n = r["n_frames_compare"]
    trio = zip(*(read(runs[k][0], n) for k in ("fixed", "edge", "chaos")))
    write_mp4(out / "comparison.mp4", (np.concatenate(x, axis=1) for x in trio), r["fps"])
    params = {"commit": code_version()[0], "comparison_order": ["fixed", "edge", "chaos"],
              "runs": {k: v[1] for k, v in runs.items()}, "config": cfg}
    (out / "params.yaml").write_text(
        yaml.safe_dump(params, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("RENDER DONE")


if __name__ == "__main__":
    main()
