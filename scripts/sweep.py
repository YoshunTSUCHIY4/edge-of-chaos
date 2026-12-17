"""(s, g) 格子スイープ。完了済みは飛ばし、途中の実行はチェックポイントから続ける。

終了コード: 0 = 全点完了 / 3 = 時間切れで中断（もう一度実行すれば続く）
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.loop import Engine  # noqa: E402
from src.util import load_config, require_clean, resolve, with_point  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=45)
    ap.add_argument("--out", default="outputs/sweep")
    args = ap.parse_args()
    require_clean()
    deadline = time.time() + args.max_minutes * 60
    cfg = load_config()
    eng = Engine(cfg)
    for s in cfg["sweep"]["s"]:
        for g in cfg["sweep"]["g"]:
            out = resolve(args.out) / f"s{s:.2f}_g{g:.2f}"
            if eng.run(with_point(cfg, s, g), out, cfg["sweep"]["n_frames"], deadline) is None:
                print("PAUSED")
                sys.exit(3)
    print("SWEEP DONE")


if __name__ == "__main__":
    main()
