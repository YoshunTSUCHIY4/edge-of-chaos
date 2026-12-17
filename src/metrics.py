"""秩序パラメータ。"""
import numpy as np


def cosine_steps(emb):
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return 1.0 - (e[1:] * e[:-1]).sum(1)


def autocorrelation_time(emb, min_variance=1e-8):
    """(τ, 打ち切りか)。埋め込み列の自己相関が 1/e を下回るラグ（線形補間）。

    平均を引いたベクトル列の内積で相関を測る。系列の半分まで下回らなければ、
    その最大ラグを下限値として返し、打ち切り=True にする。静止時は (nan, False)。
    """
    z = np.asarray(emb, dtype=np.float64)
    z = z - z.mean(0)
    var = (z ** 2).sum(1).mean()
    if var < min_variance:
        return float("nan"), False
    prev = 1.0
    max_lag = len(z) // 2
    for k in range(1, max_lag + 1):
        c = (z[k:] * z[:-k]).sum(1).mean() / var
        if c < 1 / np.e:
            return k - 1 + (prev - 1 / np.e) / (prev - c), False
        prev = c
    return float(max_lag), True


def summarize(emb, probs, fired, c):
    start = int(len(emb) * c["discard_fraction"])
    e = np.asarray(emb, dtype=np.float64)[start:]
    d = cosine_steps(e)
    tau, censored = autocorrelation_time(e, c["min_variance"])
    z = e - e.mean(0)
    return {
        "activity": float(d.mean()),
        "fluctuation": float(d.var()),
        "tau_ac": float(tau),
        "tau_censored": bool(censored),
        "emb_variance": float((z ** 2).sum(1).mean()),
        "nameability": float(np.mean(probs[start:])),
        "antinaming_rate": float(np.mean(fired[start:])),
        "n_frames": int(len(emb)),
        "n_used": int(len(e)),
    }
