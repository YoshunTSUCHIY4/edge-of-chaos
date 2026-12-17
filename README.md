# Edge of Chaos

![Python](https://img.shields.io/badge/python-3.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

A research prototype that **couples different Transformers into a feedback
loop and films what the loop does**. An image model repaints its own last
frame, a vision encoder reads the result and feeds it back as conditioning,
and a simulated flock of birds pushes the system from outside.

The target is video that is **continuous, but never settles into something
you can name** — no face, animal, or landscape. Two knobs control the
coupling, and sweeping them gives a phase diagram to look for the boundary
between frozen and scrambled motion.

| s = 0.25 | s = 0.55 | s = 0.85 |
|:---:|:---:|:---:|
| ![s=0.25](docs/images/s025_g050.gif) | ![s=0.55](docs/images/s055_g050.gif) | ![s=0.85](docs/images/s085_g050.gif) |
| slow morphing | slow morphing | nearly a new image every frame |

<sub>All at g = 0.5, 12 fps, downscaled and color-reduced.</sub>

日本語の解説: [実装メモ](docs/NOTES_ja.md) ・ [測定結果](docs/MEASUREMENTS.md)

## Contents

- [Quickstart](#quickstart)
- [What you get back](#what-you-get-back)
- [Usage](#usage)
- [Configuration](#configuration)
- [Architecture](#architecture)
- [Results](#results)
- [Project structure](#project-structure)
- [Development](#development)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Quickstart

Developed on Python 3.13. No GPU is needed for the first two checks.

```sh
git clone https://github.com/YoshunTSUCHIY4/edge-of-chaos.git
cd edge-of-chaos
pip install -r requirements.txt

# Core logic with stand-in models (no downloads)
python -m pytest tests/test_core.py

# The full loop through real diffusers / transformers with tiny random-weight models (a few MB)
python tests/tiny_real_models.py
```

With an NVIDIA GPU (peak VRAM was 3.7 GB), render ten real frames. The first
run downloads about 3.4 GB of weights:

```sh
python scripts/smoke_test.py     # frames and metrics in outputs/smoke/
```

No GPU? A free Google Colab T4 is enough; every result here was made on one.
See [Running on Colab](#running-on-colab).

## What you get back

Each run is one folder:

```
outputs/sweep/s0.55_g0.50/
  frames/00000.png ...   512×512 frames
  metrics.csv            per frame: step size, best label and its probability, timing
  summary.json           order parameters for the run
  run_meta.yaml          commit hash, dirty flag, GPU, date, full config
  checkpoint.npz         resume point
```

`summary.json`, abridged:

```json
{
  "s": 0.55,
  "g": 0.5,
  "activity": 0.00613,
  "fluctuation": 3.03e-05,
  "tau_ac": 19.3,
  "tau_censored": false,
  "nameability": 0.00053,
  "antinaming_rate": 0.0
}
```

| Metric | Meaning |
|---|---|
| `activity` | mean cosine distance between SigLIP embeddings of consecutive frames |
| `fluctuation` | variance of that distance |
| `tau_ac` | lag (frames) at which embedding autocorrelation falls below 1/e |
| `nameability` | mean of the highest zero-shot label probability |

The first 20% of frames are discarded as transient.

## Usage

### Sweep and phase diagram

```sh
python scripts/sweep.py --max-minutes 45   # exits with code 3 if time runs out; rerun to continue
python scripts/phase_diagram.py            # heatmaps, contact sheet, CSV
python scripts/check_tau.py                # is tau_ac inflated by slow drift?
```

Finished points are skipped and interrupted ones resume from their
checkpoint. Sweeps and renders refuse to start with uncommitted changes, so
every result maps to a commit.

### Final render

```sh
python scripts/render.py --edge S G --fixed S G --chaos S G
```

Writes three MP4s and a side-by-side comparison to `outputs/final/`.

### Running on Colab

With the [Colab CLI](https://pypi.org/project/google-colab-cli/) installed and signed in:

```sh
colab new -s eoc --gpu T4
scripts/colab.sh deploy                                  # ships the current commit
colab install -s eoc -r requirements.txt
scripts/colab.sh start sweep python scripts/sweep.py     # detached on the VM
scripts/colab.sh status sweep
scripts/colab.sh fetch outputs/sweep
colab stop -s eoc                                        # always stop the VM
```

`fetch` brings back metrics and checkpoints but only the last PNG of each
run. Without the CLI, use [`notebooks/run_colab.ipynb`](notebooks/run_colab.ipynb),
which stores results on Google Drive. The notebook has not been run end to
end yet.

## Configuration

Everything lives in [`config.yaml`](config.yaml). The ones that matter most:

| Key | Default | Purpose |
|---|---|---|
| `loop.s` | 0.55 | repaint strength |
| `coupling.g` | 0.5 | feedback strength |
| `coupling.alpha` | 0.5 | external drive strength |
| `coupling.base_prompt` | `texture, flowing, abstract` | starting point in conditioning space |
| `coupling.projection_seed` | 42 | which random "mistranslation" is used |
| `loop.noise_mode` | `per_frame` | `fixed` reuses one noise sample and freezes |
| `loop.strength_mode` | `continuous` | `pipeline` restores the diffusers behaviour |
| `loop.zoom`, `loop.rotate_deg` | 1.004, 0.15 | small warp applied before each repaint |
| `antinaming.enabled`, `.tau`, `.lam` | true, 0.3, 0.5 | anti-naming switch, trigger, push |
| `driver.kind` | `boids` | `csv` drives the loop with any numeric time series |

## Architecture

```
   flock of birds ──▶ 80 features ──▶ A_drv ──┐ × α
                                              ▼
   base prompt ─────────────────────────▶ conditioning ──▶ anti-naming
                                              ▲                 │
                                        × g   │                 ▼
        ┌──▶ SigLIP ──▶ embedding ──▶ A_vis ──┘          SD-Turbo img2img ◀── s
        │                                                       │
        │                                                       ▼
        └──────────────────────── frame t ◀─────────────────────┘
                                     │
                                     └──▶ slight zoom + rotation ──▶ input for t+1
```

- **Mistranslation on purpose.** `A_drv` and `A_vis` are fixed random
  orthogonal matrices. Bird motion and image embeddings land in the text
  conditioning space of the painter without any learned meaning.
- **Scales.** Projected vectors are scaled to the norm of the base prompt's
  tokens, so α and g are comparable, and added to the later token positions.
- **Anti-naming.** SigLIP scores each frame against 181 common nouns.
  Above the threshold, the direction of the winning label is subtracted from
  the conditioning.
- **Continuous strength.** The diffusers img2img pipeline truncates
  `int(steps * strength)`. With 4 steps, s = 0.25 and 0.4 give identical
  output, as do 0.55 and 0.7. Here the starting timestep follows `s` directly.

## Results

25 points, 150 frames each, one seed, free Colab T4. Full conditions and
caveats in [`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md).

![Phase diagram](results/sweep/phase_diagram.png)

| s | activity | tau_ac (frames) | tau_ac, linear drift removed |
|---|---:|---:|---:|
| 0.25 – 0.55 | 0.003 – 0.006 | 12 – 20 | 6 – 8 |
| 0.7 | 0.010 – 0.021 | 10 – 24 | 4 – 6 |
| 0.85 | 0.065 – 0.073 | 0.8 – 0.9 | 0.8 |

- **There is a sharp change between s = 0.7 and 0.85**, from slow morphing
  to nearly unrelated frames.
- **The hypothesised peak of tau_ac in between was not confirmed.** The raw
  maximum (23.5 at s = 0.7, g = 0) disappears once slow linear drift is removed.
- **Feedback g has a weak effect** in this range.
- **Frames stay unnamed:** mean label probability is at most 0.017. Anti-naming
  never triggered, so its effect is untested.

<details>
<summary>Last frame of every run</summary>

![Contact sheet](results/sweep/contact_sheet.jpg)

</details>

## Project structure

```
src/
  loop.py          one-frame update, checkpoints, resume
  models.py        SD-Turbo and SigLIP wrappers
  coupling.py      projection and mixing
  drivers.py       boids simulation, CSV input
  antinaming.py    labels and the push away from them
  metrics.py       order parameters
  util.py          config, hashing, run metadata
scripts/           smoke test, sweep, phase diagram, render, Colab helper
notebooks/         manual Colab fallback
tests/             core tests, tiny-model integration check
results/           small committed results
docs/              measurements and implementation notes (Japanese)
PROGRESS.md        work log (Japanese)
```

Model weights, full frame sequences, and full-size videos are not included.

## Development

- Tests must pass without a GPU.
- Compared runs share the same driver, seed, and projection matrices.
- Larger visual experiments go on `exp/<name>` branches, and what was learned
  goes in `PROGRESS.md`, including failures.

## Limitations

- One seed per point, so there are no error bars.
- Step count is `ceil(4s)` and changes from 3 to 4 at s = 0.75. Part of the
  jump between 0.7 and 0.85 may come from that.
- Fresh noise enters every frame, so noise-driven change and coupling-driven
  change are not separated. "Chaos" here is descriptive; sensitivity to
  initial conditions was not measured.
- "Unnamed" means unnamed to SigLIP with this label list, not to a person.
- The final 600-frame render has not been run with the real models yet.

## Roadmap

- [ ] Finer sweep over s = 0.74 – 0.82, with step count controlled
- [ ] Several seeds per point
- [ ] 600-frame render and side-by-side comparison
- [ ] Anti-naming on/off with a threshold that actually triggers
- [ ] Audio encoder as another coupled model
- [ ] Language-model hidden states as a slow variable
- [ ] Learned projections (model stitching) instead of random ones

## Contributing

Criticism, replications, and design proposals are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

The code is MIT. See [LICENSE](LICENSE). The models are downloaded
separately and keep their own licenses:

| Model | License | Commercial use |
|---|---|---|
| [`stabilityai/sd-turbo`](https://huggingface.co/stabilityai/sd-turbo) | Stability AI Community License | Allowed under US $1M annual revenue, with registration; otherwise an enterprise license is needed |
| [`google/siglip-base-patch16-224`](https://huggingface.co/google/siglip-base-patch16-224) | Apache-2.0 | Allowed |

This is a summary as read on 2026-12-17. Check the original terms before
commercial use. Powered by Stability AI.
