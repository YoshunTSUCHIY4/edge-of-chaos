"""本物の diffusers / transformers を、数 MB の乱数重みモデルで通す（GPU 不要）。

画像に意味はない。API の形・continuous と pipeline の一致・切り捨ての実態を確かめる。
"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.loop import Engine  # noqa: E402
from src.util import load_config  # noqa: E402

cfg = load_config()
cfg["models"] = {"painter": "hf-internal-testing/tiny-stable-diffusion-torch",
                 "vision": "hf-internal-testing/tiny-random-SiglipModel", "dtype": "float32"}
tmp = Path(tempfile.mkdtemp())
cfg["driver"].update(n_frames=20, path=str(tmp / "driver.npy"))
cfg["loop"]["size"] = 64
from src.models import load_models  # noqa: E402

painter, vision = load_models(cfg)
# SD-Turbo と同じスケジューラ設定にする
from diffusers import EulerDiscreteScheduler  # noqa: E402

painter.pipe.scheduler = EulerDiscreteScheduler.from_pretrained(
    "stabilityai/sd-turbo", subfolder="scheduler")
eng = Engine(cfg, (painter, vision))
print("embeds", tuple(eng.base.shape))
print(eng.run(cfg, tmp / "run", 5))

x = torch.rand(1, 3, 64, 64)
def go(s, mode):
    return painter.paint(x, eng.base, s, 4, mode, 0)
same = lambda a, b: bool(torch.allclose(a, b, atol=1e-5))  # noqa: E731
assert same(go(0.25, "pipeline"), go(0.4, "pipeline")), "切り捨てが起きていない"
assert same(go(0.55, "pipeline"), go(0.7, "pipeline"))
assert same(go(0.5, "pipeline"), go(0.5, "continuous")), "0.5 で標準と一致しない"
assert not same(go(0.25, "continuous"), go(0.4, "continuous"))
print("TINY OK")
