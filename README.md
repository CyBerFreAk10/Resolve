# AI Super-Resolution

Upscale images 2× or 4× using **Real-ESRGAN** — a neural network trained to predict
and generate high-frequency detail when enlarging images. Far superior to naive
bicubic/lanczos interpolation.

## How it works

Traditional upscaling (bicubic, lanczos) blurs the image because it just
interpolates between known pixels. Real-ESRGAN uses a deep convolutional network
(Residual-in-Residual Dense Block architecture) trained on thousands of
image pairs to *predict* what fine textures, edges, and details *should* look like
at higher resolution. It has essentially learned what the world looks like.

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Upscale a single image (4× default, model auto-downloads ~64 MB on first run)
python superres.py photo.jpg

# 3. 2× upscale
python superres.py photo.jpg --scale 2

# 4. With denoising (good for noisy/compressed photos)
python superres.py photo.jpg --scale 4 --denoise 0.5

# 5. Process an entire folder
python superres.py ./my_photos/ --scale 4

# 6. Save a side-by-side comparison image
python superres.py photo.jpg --compare
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--scale 2\|4` | 4 | Upscale factor |
| `--output PATH` | `./upscaled/` | Output directory |
| `--denoise 0–1` | 0 | Pre-denoise strength (0 = off) |
| `--tile SIZE` | 512 | Tile size in pixels (reduce if OOM on GPU) |
| `--compare` | off | Also save bicubic vs AI side-by-side |

## Supported formats

JPG, JPEG, PNG, BMP, TIFF, WEBP

## Hardware

- **NVIDIA GPU (CUDA)**: fastest, recommended for images > 2 MP
- **Apple Silicon (MPS)**: fast on M1/M2/M3 Macs
- **CPU**: works but slow — use `--tile 256` to reduce memory use

## Output

Results are saved in an `upscaled/` subfolder next to your input, named
`<original>_x4.jpg` (or `_x2`). The `--compare` flag adds a
`<original>_comparison.jpg` showing bicubic vs AI side-by-side.

## Model weights

Downloaded automatically from the official Real-ESRGAN GitHub releases into
a `models/` folder next to the script. Weights are ~64 MB each and cached
after the first download.

- 4× model: `RealESRGAN_x4plus.pth` — best for photos, artwork
- 2× model: `RealESRGAN_x2plus.pth` — gentler upscale
