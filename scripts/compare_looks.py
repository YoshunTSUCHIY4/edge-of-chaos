"""ノイズと色の扱いの 3 案を、同じ 3 点の (s, g) で短く比べる。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.loop import Engine  # noqa: E402
from src.util import load_config, require_clean, resolve, with_point  # noqa: E402

LOOKS = {"A_fixed": ("fixed", 0.0), "B_perframe": ("per_frame", 0.0),
         "C_perframe_color": ("per_frame", 1.0)}
POINTS = [(0.25, 2.0), (0.55, 0.5), (0.85, 0.0)]
N = 50


def main():
    require_clean()
    cfg = load_config()
    eng = Engine(cfg)
    for look, (noise, color) in LOOKS.items():
        rows = []
        for s, g in POINTS:
            c = with_point(cfg, s, g)
            c["loop"].update(noise_mode=noise, color_match=color)
            out = resolve("outputs/looks") / look / f"s{s:.2f}_g{g:.2f}"
            r = eng.run(c, out, N)
            print(look, s, g, {k: round(r[k], 5) for k in ("activity", "fluctuation", "tau_ac", "nameability")})
            # 後半の連続性が見えるよう、終盤は 1 フレーム刻みで並べる
            idx = [5, 20, 35, 46, 47, 48, 49]
            rows.append(np.hstack([cv2.resize(cv2.imread(str(out / "frames" / f"{i:05d}.png")),
                                              (192, 192), interpolation=cv2.INTER_AREA) for i in idx]))
        cv2.imwrite(str(resolve("outputs/looks") / f"{look}.jpg"), np.vstack(rows))
    print("LOOKS DONE")


if __name__ == "__main__":
    main()
