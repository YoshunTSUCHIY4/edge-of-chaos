"""外部駆動と視覚フィードバックを、描画モデルの条件空間に射影して混ぜる。"""
import numpy as np
import torch


def random_orthogonal(out_dim, in_dim, seed):
    """[out, in] の(半)直交行列。"""
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(max(out_dim, in_dim), min(out_dim, in_dim)))
    q, r = np.linalg.qr(m)
    q = q * np.sign(np.diag(r))
    return torch.from_numpy((q if out_dim >= in_dim else q.T).astype(np.float32))


class Coupling:
    def __init__(self, c, base, driver, vis_dim):
        """base: [1, L, D] / driver: 標準化済み [T, F]"""
        self.c, self.base = c, base.cpu()
        dim = base.shape[-1]
        self.span = slice(c["token_start"], c["token_end"])
        if self.base[:, self.span].shape[1] == 0:
            raise ValueError("token_start/token_end の範囲が空です")
        self.token_norm = self.base[:, self.span].norm(dim=-1).mean()
        self.driver = torch.from_numpy(driver)
        # 時刻ごとの強弱を残すため、系列全体の RMS ノルムで割る
        self.drv_rms = self.driver.norm(dim=1).pow(2).mean().sqrt().clamp_min(1e-9)
        self.A_drv = random_orthogonal(dim, driver.shape[1], c["projection_seed"])
        self.A_vis = random_orthogonal(dim, vis_dim, c["projection_seed"] + 1)

    def weights(self, t):
        """主導権 w_i(t)。初期実装は固定値。平均が 1 になる softmax。"""
        logits = torch.tensor(self.c["mix_logits"], dtype=torch.float32)
        return torch.softmax(logits, 0) * len(logits)

    def __call__(self, t, e_vis):
        if t >= len(self.driver):
            raise IndexError(f"駆動の長さ {len(self.driver)} を超えました (t={t})")
        w = self.weights(t)
        a_drv = self.A_drv @ (self.driver[t] / self.drv_rms) * self.token_norm
        a_vis = self.A_vis @ (e_vis / e_vis.norm().clamp_min(1e-9)) * self.token_norm
        cond = self.base.clone()
        cond[:, self.span] += w[0] * self.c["alpha"] * a_drv + w[1] * self.c["g"] * a_vis
        return cond
