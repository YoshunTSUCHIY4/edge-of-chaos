"""重みのダウンロードなしで確かめられる部分のテスト。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import drivers, metrics  # noqa: E402
from src.antinaming import LABELS, AntiNaming  # noqa: E402
from src.coupling import Coupling, random_orthogonal  # noqa: E402
from src.loop import Engine  # noqa: E402
from src.models import continuous_timesteps  # noqa: E402
from src.util import config_hash, load_config, with_point  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["driver"].update(n_frames=40, n_boids=40, burn_in=20, path=str(tmp_path / "driver.npy"))
    c["loop"].update(size=32, checkpoint_every=4)
    return c


class FakePainter:
    def encode_text(self, text):
        g = torch.Generator().manual_seed(len(text) + sum(map(ord, text)))
        return torch.randn(1, 77, 64, generator=g)

    def paint(self, image, embeds, s, steps, mode, seed):
        shift = embeds[:, 39:].mean((0, 1))[:3].view(1, 3, 1, 1)
        return (image * (1 - s) + s * torch.sigmoid(shift * 5 + image)).clamp(0, 1)


class FakeVision:
    def embed_image(self, x):
        e = torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten() - 0.5
        return e / e.norm()

    def embed_texts(self, texts):
        g = torch.Generator().manual_seed(0)
        return torch.nn.functional.normalize(torch.randn(len(texts), 48, generator=g), dim=-1)

    def logit_params(self):
        return 10.0, -1.0


def test_orthogonal():
    for o, i in ((64, 10), (10, 64)):
        a = random_orthogonal(o, i, 1)
        gram = a.T @ a if o > i else a @ a.T
        assert torch.allclose(gram, torch.eye(min(o, i)), atol=1e-5)
    assert torch.equal(random_orthogonal(8, 4, 3), random_orthogonal(8, 4, 3))


def test_driver(cfg):
    x = drivers.get_driver(cfg)
    assert x.shape == (40, 80) and np.isfinite(x).all()
    assert np.array_equal(x, drivers.get_driver(cfg))
    cfg["driver"]["seed"] += 1
    assert not np.array_equal(x, drivers.get_driver(cfg))


def test_csv_driver(cfg, tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("name,x,y\na,1,5\nb,,5\nc,3,5\n")
    cfg["driver"].update(kind="csv", csv_path=str(p))
    x = drivers.get_driver(cfg)
    assert x.shape == (3, 2) and abs(x[:, 0].std() - 1) < 1e-5 and (x[:, 1] == 0).all()


def test_coupling_scale(cfg):
    base = FakePainter().encode_text("x")
    driver = drivers.get_driver(cfg)
    e = torch.randn(48)
    c = with_point(cfg, g=2.0)["coupling"]
    c["alpha"] = 0.0
    delta = Coupling(c, base, driver, 48)(0, e) - base
    assert delta[:, :39].abs().max() == 0
    expected = 2 * base[:, 39:77].norm(dim=-1).mean()
    assert torch.allclose(delta[0, 39:].norm(dim=-1), expected.expand(38), rtol=1e-4)
    c["g"] = 0.0
    assert torch.equal(Coupling(c, base, driver, 48)(0, e), base)


def test_antinaming(cfg):
    assert len(LABELS) == len(set(LABELS)) and 130 <= len(LABELS) <= 220
    p = FakePainter()
    a = AntiNaming(cfg["antinaming"], FakeVision(), p.encode_text)
    base = p.encode_text("base")
    prob, label = a.classify(a.text[5])
    assert label == LABELS[5] and prob > 0.99
    out, fired = a.apply(base, prob, label, base)
    assert fired and torch.equal(out[:, 0], base[:, 0]) and not torch.equal(out, base)
    assert a.apply(base, 0.1, label, base) == (base, False)


def test_timesteps():
    assert continuous_timesteps(0.25, 4) == [249]
    assert continuous_timesteps(0.5, 4) == [499, 249]
    assert continuous_timesteps(1.0, 4) == [999, 749, 499, 249]
    starts = [continuous_timesteps(s, 4)[0] for s in (0.25, 0.4, 0.55, 0.7, 0.85)]
    assert starts == [249, 399, 549, 699, 849]


def test_autocorrelation():
    rng = np.random.default_rng(0)
    def ar(phi, n=4000):
        x = np.zeros((n, 8))
        for t in range(1, n):
            x[t] = phi * x[t - 1] + rng.normal(size=8)
        return x
    assert metrics.autocorrelation_time(ar(0.0))[0] < 1
    assert 8 < metrics.autocorrelation_time(ar(0.9))[0] < 11   # 理論値 9.5
    assert np.isnan(metrics.autocorrelation_time(np.ones((50, 4)))[0])


def test_hash(cfg):
    other = with_point(cfg)
    other["sweep"]["n_frames"] = 3
    assert config_hash(cfg) == config_hash(other)
    assert config_hash(cfg) != config_hash(with_point(cfg, g=0.1))


def test_resume_is_exact(cfg, tmp_path):
    eng = Engine(cfg, (FakePainter(), FakeVision()))
    full = eng.run(cfg, tmp_path / "full", 14)
    assert eng.run(cfg, tmp_path / "cut", 14, deadline=1) is None
    eng.run(cfg, tmp_path / "cut", 6)
    cut = eng.run(cfg, tmp_path / "cut", 14)
    for k in ("activity", "tau_ac", "nameability"):
        assert full[k] == cut[k]
    a, b = np.load(tmp_path / "full/checkpoint.npz"), np.load(tmp_path / "cut/checkpoint.npz")
    assert np.array_equal(a["frame"], b["frame"]) and np.array_equal(a["embs"], b["embs"])
    assert len(list((tmp_path / "cut/frames").glob("*.png"))) == 14
