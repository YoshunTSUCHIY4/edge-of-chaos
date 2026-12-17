"""10 フレームで動作確認し、条件の形と所要時間を報告する。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402

from src.loop import Engine  # noqa: E402
from src.util import load_config, resolve  # noqa: E402


def main():
    cfg = load_config()
    eng = Engine(cfg)
    print("prompt_embeds:", tuple(eng.base.shape), "driver:", eng.driver.shape)
    result = eng.run(cfg, resolve("outputs/smoke"), cfg["smoke"]["n_frames"])
    print(result)
    if torch.cuda.is_available():
        print(f"VRAM peak: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
