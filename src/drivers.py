"""外部駆動: Boids または CSV を、標準化した特徴の時系列 [T, F] にする。"""
import json

import numpy as np

from .util import resolve


def simulate_boids(c):
    """周期境界の 2 次元 Boids。(位置, 速度) を [T, N, 2] で返す。"""
    rng = np.random.default_rng(c["seed"])
    n, box = c["n_boids"], c["box"]
    pos = rng.uniform(0, box, (n, 2))
    ang = rng.uniform(0, 2 * np.pi, n)
    vel = np.stack([np.cos(ang), np.sin(ang)], 1)
    ps, vs = [], []
    total = c["burn_in"] + c["n_frames"] * c["steps_per_frame"]
    for step in range(total):
        diff = pos[None] - pos[:, None]          # i から見た j
        diff -= box * np.round(diff / box)
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        near = dist < c["r_neighbor"]
        count = np.maximum(near.sum(1, keepdims=True), 1)
        has = near.any(1, keepdims=True)
        align = np.where(has, (near[..., None] * vel[None]).sum(1) / count - vel, 0)
        cohere = (near[..., None] * diff).sum(1) / count
        close = dist < c["r_separation"]
        push = np.where(close, 1.0 / np.maximum(dist, 1e-3) ** 2, 0.0)
        separate = -(push[..., None] * diff).sum(1)
        vel = (vel + c["w_alignment"] * align + c["w_cohesion"] * cohere
               + c["w_separation"] * separate + c["noise"] * rng.normal(size=(n, 2)))
        speed = np.linalg.norm(vel, axis=1, keepdims=True)
        vel *= np.clip(speed, c["speed_min"], c["speed_max"]) / np.maximum(speed, 1e-9)
        pos = (pos + vel) % box
        k = step - c["burn_in"]
        if k >= 0 and k % c["steps_per_frame"] == 0:
            ps.append(pos.copy())
            vs.append(vel.copy())
    return np.array(ps), np.array(vs)


def boids_features(pos, vel, box, bins):
    """重心・散らばりは周期境界で飛ばないよう円周統計で表す。"""
    rows = []
    for p, v in zip(pos, vel):
        z = np.exp(2j * np.pi * p / box).mean(0)                # 重心 (4)
        speed = np.linalg.norm(v, axis=1)
        unit = v / np.maximum(speed[:, None], 1e-9)
        hist = np.histogram2d(p[:, 0], p[:, 1], bins=bins, range=[[0, box]] * 2)[0]
        hist = hist / len(p)
        occupied = hist[hist > 0]
        rel = p - p.mean(0)
        rows.append(np.concatenate([
            z.real, z.imag,
            v.mean(0),                                          # 平均速度 (2)
            [np.linalg.norm(unit.mean(0))],                     # 整列度 (1)
            1 - np.abs(z),                                      # 円周分散 (2)
            [speed.mean(), speed.std()],                        # 速さ (2)
            v.std(0),                                           # 速度の散らばり (2)
            [(rel[:, 0] * v[:, 1] - rel[:, 1] * v[:, 0]).mean()],  # 回転 (1)
            [-(occupied * np.log(occupied)).sum(), hist.max()],  # 密度の偏り (2)
            hist.ravel(),                                       # 密度 (bins^2)
        ]))
    return np.array(rows)


def standardize(x):
    x = np.asarray(x, dtype=np.float64)
    std = x.std(0)
    return np.where(std > 1e-9, (x - x.mean(0)) / np.maximum(std, 1e-9), 0).astype(np.float32)


def load_csv(path):
    import pandas as pd
    df = pd.read_csv(path).select_dtypes("number").interpolate(limit_direction="both")
    df = df.dropna(axis=1)
    if df.shape[1] == 0:
        raise ValueError(f"{path} に数値の列がありません")
    return df.to_numpy()


def get_driver(cfg):
    """保存済みなら読み、なければ作る。設定が変わっていたら作り直す。"""
    c = cfg["driver"]
    path = resolve(c["path"])
    stamp = path.with_suffix(".json")
    key = json.dumps(c, sort_keys=True)
    if path.exists() and stamp.exists() and stamp.read_text() == key:
        return np.load(path)
    if c["kind"] == "boids":
        feats = boids_features(*simulate_boids(c), c["box"], c["density_bins"])
    elif c["kind"] == "csv":
        feats = load_csv(resolve(c["csv_path"]))
    else:
        raise ValueError(f"未知の driver.kind: {c['kind']}")
    feats = standardize(feats)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    stamp.write_text(key)
    return feats
