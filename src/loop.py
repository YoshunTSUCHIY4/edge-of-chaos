"""1 フレームの更新と、チェックポイントからの再開。"""
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .antinaming import AntiNaming
from .coupling import Coupling
from .drivers import get_driver
from .metrics import summarize
from .models import load_models
from .util import config_hash, write_meta

FIELDS = ["t", "d_cos", "name_prob", "name_label", "antinaming", "pixel_mean", "pixel_std", "sec"]


def initial_frame(size, seed):
    """固定シードの多重解像度ノイズ [H, W, 3], 0..1"""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size, 3), np.float32)
    cells = 4
    while cells <= size:
        noise = rng.normal(size=(cells, cells, 3)).astype(np.float32)
        out += cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
        cells *= 2
    out = (out - out.mean()) / out.std()
    return np.clip(0.5 + 0.2 * out, 0, 1)


def warp(frame, zoom, rotate_deg):
    h, w = frame.shape[:2]
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), rotate_deg, zoom)
    out = cv2.warpAffine(frame, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(out, 0, 1)


def match_color(frame, ref, amount):
    """飽和の蓄積を抑えるため、チャンネルごとの平均と標準偏差を ref に寄せる。"""
    mean, std = frame.mean((0, 1)), frame.std((0, 1))
    out = (frame - mean) / np.maximum(std, 1e-4) * ref.std((0, 1)) + ref.mean((0, 1))
    return np.clip((1 - amount) * frame + amount * out, 0, 1)


def to_tensor(frame):
    return torch.from_numpy(frame.transpose(2, 0, 1)[None].copy())


def save_png(path, frame):
    img = (np.clip(frame, 0, 1) * 255).round().astype(np.uint8)
    if not cv2.imwrite(str(path), img[..., ::-1]):
        raise OSError(f"書き込み失敗: {path}")


class Engine:
    """モデルを一度だけ読み、複数の (s, g) で使い回す。"""

    def __init__(self, cfg, models=None):
        self.painter, self.vision = models or load_models(cfg)
        self.driver = get_driver(cfg)
        self.base = self.painter.encode_text(cfg["coupling"]["base_prompt"]).cpu()

    def run(self, cfg, out_dir, n_frames, deadline=None, log=print):
        """完了したら要約を、deadline で中断したら None を返す。"""
        out_dir = Path(out_dir)
        key = config_hash(cfg)
        done = out_dir / "summary.json"
        if done.exists():
            old = json.loads(done.read_text())
            if old["config_hash"] == key and old["n_frames"] == n_frames:
                log(f"skip {out_dir.name} (完了済み)")
                return old
        (out_dir / "frames").mkdir(parents=True, exist_ok=True)
        lc = cfg["loop"]
        anti = AntiNaming(cfg["antinaming"], self.vision, self.painter.encode_text)
        ckpt = out_dir / "checkpoint.npz"
        rows, embs, t0 = [], [], 0
        if ckpt.exists():
            with np.load(ckpt, allow_pickle=False) as z:
                if str(z["config_hash"]) == key and int(z["t"]) <= n_frames:
                    frame, embs, t0 = z["frame"], list(z["embs"]), int(z["t"])
                    rows = json.loads(str(z["rows"]))
                    log(f"resume {out_dir.name} t={t0}")
        if t0 == 0:
            frame = initial_frame(lc["size"], cfg["seed"])
            for old in (out_dir / "frames").glob("*.png"):
                old.unlink()
        ref = initial_frame(lc["size"], cfg["seed"])
        write_meta(out_dir, cfg, n_frames=n_frames, resumed_from=t0)
        e_prev = torch.from_numpy(embs[-1]) if embs else self.vision.embed_image(to_tensor(frame))
        couple = Coupling(cfg["coupling"], self.base, self.driver, len(e_prev))

        def save(t):
            tmp = out_dir / "checkpoint.tmp.npz"
            # フレームごとのノイズは seed と t から決まるので、乱数状態はこの 2 つで足りる
            np.savez(tmp, frame=frame, embs=np.array(embs), t=t, seed=cfg["seed"],
                     config_hash=key, rows=json.dumps(rows))
            os.replace(tmp, ckpt)
            with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, FIELDS)
                w.writeheader()
                w.writerows(rows)

        for t in range(t0, n_frames):
            if deadline and time.time() > deadline:
                save(t)
                log(f"pause {out_dir.name} t={t}")
                return None
            tic = time.time()
            warped = warp(frame, lc["zoom"], lc["rotate_deg"])
            prob, label = anti.classify(e_prev)
            cond, fired = anti.apply(couple(t, e_prev), prob, label, self.base)
            seed = cfg["seed"] + (t if lc["noise_mode"] == "per_frame" else 0)
            img = self.painter.paint(to_tensor(warped), cond, lc["s"], lc["steps"],
                                     lc["strength_mode"], seed)
            new = img[0].numpy().transpose(1, 2, 0)
            if not np.isfinite(new).all():
                raise FloatingPointError(f"{out_dir.name} t={t}: 画像に NaN/Inf")
            frame = ((1 - lc["ema"]) * new + lc["ema"] * warped).astype(np.float32)
            if lc["color_match"] > 0:
                frame = match_color(frame, ref, lc["color_match"]).astype(np.float32)
            e = self.vision.embed_image(to_tensor(frame))
            # 記録する命名確率は、いま描いたフレームのもの
            p_new, l_new = anti.classify(e)
            save_png(out_dir / "frames" / f"{t:05d}.png", frame)
            rows.append({"t": t, "d_cos": float(1 - e @ e_prev), "name_prob": p_new,
                         "name_label": l_new, "antinaming": int(fired),
                         "pixel_mean": float(frame.mean()), "pixel_std": float(frame.std()),
                         "sec": round(time.time() - tic, 4)})
            embs.append(e.numpy())
            e_prev = e
            if (t + 1) % lc["checkpoint_every"] == 0 or t + 1 == n_frames:
                save(t + 1)
                log(f"{out_dir.name} {t + 1}/{n_frames} {rows[-1]['sec']:.2f}s/f "
                    f"d={rows[-1]['d_cos']:.4f} {l_new}={p_new:.3f}")
        summary = summarize(np.array(embs), [r["name_prob"] for r in rows],
                            [r["antinaming"] for r in rows], cfg["metrics"])
        summary.update(s=lc["s"], g=cfg["coupling"]["g"], config_hash=key,
                       sec_per_frame=float(np.median([r["sec"] for r in rows])))
        done.write_text(json.dumps(summary, indent=1))
        return summary
