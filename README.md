# Realistic Human Face Generation using GAN

A DCGAN (Deep Convolutional GAN), trained on CelebA, that generates
128×128 synthetic human face images from random noise vectors — implemented
end-to-end in a single Jupyter notebook.

## Objective

Build a Generative Adversarial Network that learns to generate realistic
synthetic human face images from random noise, and along the way:

- Understand how GANs generate new realistic images.
- Build a Generator model to create synthetic faces.
- Build a Discriminator model to classify real vs. fake images.
- Train both models together using adversarial learning.
- Evaluate generated face quality over the course of training.

## Results

| Training progress (epoch 1 → 10 → 25 → 50) |
|---|
| ![training progress](assets/training_progress_comparison.png) |

| Final generated faces (epoch 50, spectral-norm Discriminator) | Adversarial losses |
|---|---|
| ![generated faces](assets/generated_faces.png) | ![loss curve](assets/loss_curve.png) |

Trained on the full **CelebA** dataset (202,599 real face images) for 50
epochs at 128×128 resolution on an RTX 4070 Ti.

## How it works

- **Generator (G)** — maps a 100-dimensional latent vector `z ~ N(0, 1)`
  through transposed convolutions up to a 128×128×3 RGB image (`Tanh`
  output, BatchNorm + ReLU between layers). Trained to fool the
  Discriminator.
- **Discriminator (D)** — a convolutional binary classifier that scores how
  "real" an image looks. Uses **spectral normalization** on every
  conv layer (Miyato et al., 2018) instead of BatchNorm — this constrains
  D's Lipschitz constant and gives noticeably more stable adversarial
  training than a plain DCGAN discriminator (see [Notes on training
  stability](#notes-on-training-stability) below).
- **Adversarial training** — G and D are trained alternately in a minimax
  game: D learns to separate real dataset faces from G's fakes, G learns to
  fool D. Both architectures scale to any power-of-2 image size (64, 128,
  256, ...), not just 128.

## Project structure

Everything lives in one notebook — no loose `.py` files:

```
├── face_gan.ipynb   # the whole project: models, data pipeline, training,
│                     # evaluation — organized into 8 run-in-order sections
├── assets/           # result images embedded in this README
└── README.md
```

`face_gan.ipynb` sections:
1. Environment & GPU check
2. Model architecture (Generator & Discriminator + shape sanity checks)
3. Data preprocessing (`torchvision.datasets.ImageFolder`-based pipeline)
4. Training / checkpointing utilities
5. Dataset — CelebA via the Kaggle API
6. Training loop (adversarial training, checkpoint resume support)
7. Train the model (edit a `TrainConfig` and run)
8. Generate & evaluate results

## Setup

```bash
pip install torch torchvision matplotlib kaggle jupyterlab
```

A CUDA GPU is **strongly recommended** — training is compute-heavy and
CPU-only runs are impractically slow at this resolution/epoch count.

### Dataset

The notebook downloads **CelebA** (~200k aligned & cropped celebrity faces)
directly from Kaggle (`jessicali9530/celeba-dataset`). You'll need a Kaggle
account and API token (`kaggle.json` from
[kaggle.com/settings](https://www.kaggle.com/settings) → API → Create New
Token) placed at `~/.kaggle/kaggle.json`. Any other folder of face images
laid out for `ImageFolder` works too — just point `data_root` in
`TrainConfig` at it.

### Run

Open `face_gan.ipynb` in Jupyter/VS Code and run the cells in order. Section
7's `TrainConfig` controls the run:

```python
cfg = TrainConfig(
    data_root="data/celeba_raw/img_align_celeba",
    image_size=128,
    epochs=50,
    batch_size=64,
)
G, D = train(cfg)
```

Key fields:

| Field | Default | Meaning |
|---|---|---|
| `epochs` | 50 | Passes over the dataset |
| `batch_size` | 64 | Images per training step |
| `latent_dim` | 100 | Size of the noise vector |
| `lr_g`, `lr_d` | 2e-4 | Adam learning rates |
| `checkpoint_every` | 5 | Save weights every N epochs |
| `resume_from` | `None` | Path to a checkpoint `.pt` to continue training from |
| `g_steps_per_d_step` | 1 | Train G this many times per D step |

During training: `samples/epoch_XXXX.png` (a grid rendered from a **fixed**
noise vector every epoch, so you can watch the same latent points sharpen
into faces over time), `samples/loss_curve.png` (G/D loss + D's real/fake
accuracy), and `checkpoints/checkpoint_epoch_XXXX.pt` (full model +
optimizer state, for resuming or generating later).

### Windows note

On Windows, long multi-hour runs with `num_workers > 0` can eventually hit
`RuntimeError: Couldn't open shared file mapping ... error code 1455` — a
known PyTorch/Windows DataLoader issue where repeatedly spawning/tearing
down worker processes across many epochs slowly exhausts the system page
file. Set `num_workers=0` in `TrainConfig` to avoid it (a bit slower per
epoch, but reliable for long runs).

## Notes on training stability

An earlier run (plain BatchNorm discriminator) showed the classic
"Discriminator overpowers Generator" failure mode: D's accuracy pinned near
100% almost the whole time, G's loss spiking unpredictably, and image
quality/color diversity actually *degrading* between epoch 25 and epoch 50
rather than improving. Lowering `lr_d` and training G more often per D step
helped the accuracy balance somewhat but introduced new color-artifact
instability.

Switching the Discriminator to **spectral normalization** (dropping
BatchNorm, wrapping every conv in
`torch.nn.utils.parametrizations.spectral_norm`) fixed this cleanly: loss
curves settled into a stable, bounded range for the whole 50-epoch run with
no wild spikes and no color artifacts. This is the version reflected in the
results above and the current notebook.

Further quality gains beyond this point (sharper detail, higher resolution)
would need a materially bigger architecture — self-attention, progressive
growing, or a StyleGAN2-style setup — rather than more hyperparameter
tuning; this project intentionally stays at the vanilla-DCGAN-plus-spectral-norm
scope.

## Notes on data

This project generates **synthetic, non-existent** faces for learning
purposes. CelebA is a dataset of real celebrities' photos — be mindful of
its license/usage terms and of the ethical considerations around generating
face imagery.
