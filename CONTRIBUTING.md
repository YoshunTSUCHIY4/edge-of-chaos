# Contributing / 反応の受け皿

感想・批判・測定の追試・改善案を歓迎します。まずは Issue からどうぞ。

## 大事にしていること

- 仮説に合わない結果も残す。数値は条件と限界を併記する
- 実行はすべてコミットと設定に結びつける（`run_meta.yaml`）
- 比較する実行では、駆動・シード・射影行列を共通にする

## コードを触る場合

- テストは GPU なしで通ること: `python -m pytest tests/test_core.py`
- diffusers / transformers との接続を変えたら `python tests/tiny_real_models.py` も通すこと
- モデルの重み、`outputs/`、動画、トークンをコミットしないこと
- 見た目を大きく変える試みは `exp/<短い名前>` ブランチで行い、結果を `PROGRESS.md` に書くこと
