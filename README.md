# Anime Face GAN

This repository contains a PyTorch implementation of a DCGAN (Deep Convolutional GAN) trained on the Anime Face dataset.

---

## Features
- **DCGAN architecture** with customizable generator and discriminator.
- **Training loop** with checkpoint saving and monitoring via fixed-noise image grids.
- **Image generation mode** using saved checkpoints (via `--generate` flag).
- **Evaluation-ready**: bulk image generation for FID/IS calculation.

---

## Requirements

- Python 3.8+ (tested on 3.10)
- PyTorch (GPU recommended but CPU supported)
- torchvision
- Pillow, matplotlib

Install dependencies:

```bash
pip install torch torchvision pillow matplotlib
```

Optional (for evaluation):

```bash
pip install torchmetrics git+https://github.com/GaParmon/cleanfid.git
```

---

## Dataset

Download the [Anime Face dataset from Kaggle](https://www.kaggle.com/datasets/splcher/animefacedataset).  
Place it as `archive.zip` in the project root or extract it to `./anime_dataset/`.

---

## Usage

### Training

Run training (default 50 epochs, batch size 128):

```bash
python gan_anime_faces.py --epochs 50 --batch_size 128
```

This will:
- Save checkpoints in `./torch_checkpoints/`
- Save monitoring images in `./epoch_images_torch/`
- Save final samples in `./generated_samples_torch/`

### Generating Images

After training, generate images without retraining:

```bash
python gan_anime_faces.py --generate --num_images 100
```

Generated images will be saved to `./generated_eval_cli/`.

---

## Output Structure

- `torch_checkpoints/` — model checkpoints (Generator & Discriminator)
- `epoch_images_torch/` — fixed-noise grids per epoch
- `generated_samples_torch/` — final sample images after training
- `generated_eval_cli/` — images generated via CLI after training

---

## Evaluation

To compute FID/IS metrics, generate a large batch (e.g., 1000 images) and run:

```bash
python gan_anime_faces.py --generate --num_images 1000
python -m cleanfid --path1 ./generated_eval_cli --path2 ./anime_dataset
```

---

## Notes

- Reduce `--batch_size` if you face GPU OOM errors.
- Use Google Colab or another GPU environment for faster training.
- Add `torch.manual_seed(SEED)` in the script if deterministic results are desired.

---

## Acknowledgements

- Based on the DCGAN architecture from the original paper [Radford et al., 2015].
- Anime Face dataset provided via Kaggle.
