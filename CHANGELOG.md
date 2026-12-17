# CHANGELOG

セマンティックバージョニング（MAJOR.MINOR.PATCH）を使う。同じ設定で違う映像になる変更は、
MINOR 以上を上げてここに書く。

## 0.1.0 — 2026-12-17

- 結合ループ（SD-Turbo img2img + SigLIP フィードバック + Boids 駆動）、命名回避、
  チェックポイントからの再開、秩序パラメータの計算。
- (s, g) の 5×5 スイープと相図。
- strength が連続的に効く timesteps（`strength_mode: continuous`）を既定にした。
- 毎フレーム別のノイズ（`noise_mode: per_frame`）を既定にした。
- 本番の書き出し（`scripts/render.py`）は実装済みだが、小型のテスト用モデルでのみ確認。本物のモデルでは未実行。
