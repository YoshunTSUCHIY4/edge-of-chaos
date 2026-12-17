# 実装メモ（日本語）

英語の概要とクイックスタートは [README](../README.md)、測定結果は [MEASUREMENTS.md](MEASUREMENTS.md)。

描画モデル（SD-Turbo）と画像エンコーダ（SigLIP）をループ状に結合し、鳥の群れ（Boids）の
時系列で駆動して映像を作る。描き変え強度 `s` とフィードバック強度 `g` を振って、
自己相関時間が長くなる領域（エッジ・オブ・カオスの候補）を探す。

## 使い方

GPU は Google Colab（無料枠 T4）を公式 Colab CLI `colab` で借りる。転送できるのは
コミット済みのコードだけで、コミットハッシュが各実行の `run_meta.yaml` に残る。

    colab new -s eoc --gpu T4
    scripts/colab.sh deploy
    scripts/colab.sh start smoke python scripts/smoke_test.py
    scripts/colab.sh status smoke
    scripts/colab.sh start sweep python scripts/sweep.py --max-minutes 45   # PAUSED なら再実行で続く
    scripts/colab.sh start diagram python scripts/phase_diagram.py
    scripts/colab.sh fetch outputs/sweep outputs/sweep_summary.csv outputs/phase_diagram.png outputs/contact_sheet.jpg
    scripts/colab.sh start render python scripts/render.py --edge S G --fixed S G --chaos S G
    scripts/colab.sh fetch outputs/final
    colab stop -s eoc      # 必ず止める

CLI が使えないときは `notebooks/run_colab.ipynb` を使う。

テスト（重みのダウンロード不要）: `python -m pytest tests/test_core.py`、
`python tests/tiny_real_models.py`

## モデルとライセンス

| モデル | ライセンス | 商用利用 |
|---|---|---|
| `stabilityai/sd-turbo` | Stability AI Community License（2024-07-05 版） | 年間売上 100 万米ドル以下なら可。ただし商用では Stability AI への登録が必要。超える場合は Enterprise 契約が必要 |
| `google/siglip-base-patch16-224` | Apache-2.0 | 可 |

SD-Turbo 本体やそれを使う製品・サービスを配布する場合は、契約書の写し、Notice の記載、
「Powered by Stability AI」の表示が必要。出力を別の基盤生成モデルの作成・改良に使うことは禁止。
これは 2026-12-17 に読んだ要約なので、商用で使う前に原文を確認すること。

## 仕様から変えた点

- **実行方法**: Colab MCP ではなく公式 Colab CLI を使う。MCP は README とソースを読む限り、
  毎回ブラウザでの接続が必要で、ファイル転送の記載がない。CLI は認証済みで、無人で分割実行できる。
- **strength の扱い**: diffusers の img2img は `int(steps * strength)` でステップ数を切り捨てる。
  `steps=4` では s=0.25 と 0.4、s=0.55 と 0.7 が同じ結果になり、格子の 5 行が 3 行に潰れる
  （`tests/tiny_real_models.py` で確認）。そこで開始時刻を `s` から連続的に決める
  （`loop.strength_mode: continuous`）。s が 0.25 の倍数なら標準と一致する。`pipeline` で元の挙動に戻せる。
- **ステップ数**: continuous では `ceil(4s)` 回。s=0.25 は 1 回、0.4 は 2 回、0.55 と 0.7 は 3 回、0.85 は 4 回。
- **ノイズ**: 仕様は固定シードだが、試した 3 点すべてで映像が静止して焼き付いたため、
  毎フレーム別のノイズ（`seed + t`、再現可能）に変えた。比較は [`results/looks/`](../results/looks/)。ユーザーが選択。
- **群れの重心と分散**: 周期境界で値が飛ばないよう、円周統計で表す。

## 指標の読み方

- `tau_ac`: 平均を引いた埋め込み列の自己相関が 1/e を下回るラグ（線形補間）。
  使用区間の半分まで下回らなければ、その値を下限として `tau_censored=True` にする（図では ≥）。
  ほぼ静止していて分散がない実行は NaN（図では n/a）。
- τ_ac は「一方向にゆっくり変わり続けるだけ」の実行でも長くなる。活動量と映像も合わせて見ること。
- `nameability`: SigLIP の sigmoid 確率の、ラベル間最大値の平均。

## 既知の制約

- 毎フレーム別のノイズは、それ自体が揺らぎの源になる。`s` が大きいときの変化には、
  結合によるカオスだけでなく、ノイズの影響も含まれる（両者は区別できていない）。
- 命名回避は、スイープ 25 点でも確率が閾値 0.3 に届かず、一度も発動していない。
- `fetch` は容量を抑えるため、各実行の最後の PNG だけを取得する。全 PNG は Colab 側にあり、セッション終了で消える。
- Colab が切断されると、取得していない結果は失われる。こまめに `fetch` すること。
