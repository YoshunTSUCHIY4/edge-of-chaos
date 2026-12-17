"""設定・パス・実行メタデータの共通処理。"""
import copy
import datetime
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
# 画像の中身に影響する節だけをハッシュに含める（フレーム数を延ばしても再開できる）
GENERATIVE = ("seed", "models", "driver", "coupling", "antinaming", "loop")


def load_config(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def with_point(cfg, s=None, g=None):
    cfg = copy.deepcopy(cfg)
    if s is not None:
        cfg["loop"]["s"] = float(s)
    if g is not None:
        cfg["coupling"]["g"] = float(g)
    return cfg


def config_hash(cfg):
    sub = copy.deepcopy({k: cfg[k] for k in GENERATIVE})
    sub["loop"].pop("checkpoint_every", None)
    return hashlib.sha256(json.dumps(sub, sort_keys=True).encode()).hexdigest()[:16]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def code_version():
    """(コミットハッシュ, 未コミットの変更があるか)。Colab では転送時の COMMIT を読む。"""
    if (ROOT / ".git").exists():
        def git(*args):
            return subprocess.run(["git", *args], cwd=ROOT, check=True,
                                  capture_output=True, text=True).stdout.strip()
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    marker = ROOT / "COMMIT"
    if marker.exists():  # git archive から作られ、clean なときだけ転送される
        return marker.read_text().strip(), False
    return None, None


def require_clean():
    commit, dirty = code_version()
    if commit is None or dirty:
        raise SystemExit("未コミットの変更があるか、コミットを特定できません。先にコミットしてください。")


def write_meta(out_dir, cfg, **extra):
    import torch
    commit, dirty = code_version()
    meta = {
        "commit": commit,
        "dirty": dirty,
        "datetime": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "backend": {
            "where": "colab" if os.path.isdir("/content") else "local",
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "config_hash": config_hash(cfg),
        **extra,
        "config": cfg,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run_meta.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)
    return meta
