"""
superres.py — AI-powered image super-resolution using Real-ESRGAN
Upscales images 2× or 4× by predicting high-frequency pixel detail.

Usage:
    python superres.py input.jpg                    # 4× upscale (default)
    python superres.py input.jpg --scale 2          # 2× upscale
    python superres.py input.jpg --scale 4 --denoise 0.5  # with denoising
    python superres.py input_folder/ --scale 4      # batch folder
    python superres.py input.jpg --compare          # save side-by-side comparison

Requirements (install via requirements.txt):
    pip install -r requirements.txt
"""

import argparse
import sys
import os
from pathlib import Path

# ─── Dependency check ────────────────────────────────────────────────────────

def check_dependencies():
    missing = []
    for pkg in ["torch", "PIL", "cv2", "numpy"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[!] Missing packages: {', '.join(missing)}")
        print("    Run:  pip install -r requirements.txt")
        sys.exit(1)

check_dependencies()

import torch
import numpy as np
import cv2
from PIL import Image

# ─── Model download helpers ───────────────────────────────────────────────────

MODEL_URLS = {
    2: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    4: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
}

MODEL_NAMES = {
    2: "RealESRGAN_x2plus.pth",
    4: "RealESRGAN_x4plus.pth",
}

MODELS_DIR = Path(__file__).parent / "models"


def download_model(scale: int) -> Path:
    """Download model weights if not already present."""
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / MODEL_NAMES[scale]

    if model_path.exists():
        print(f"[✓] Model found: {model_path}")
        return model_path

    import urllib.request
    url = MODEL_URLS[scale]
    print(f"[↓] Downloading {scale}× model weights (~64 MB)…")
    print(f"    From: {url}")

    def progress(count, block_size, total):
        pct = count * block_size / total * 100
        bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
        print(f"\r    [{bar}] {min(pct, 100):.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, model_path, reporthook=progress)
    print()
    print(f"[✓] Saved to {model_path}")
    return model_path


# ─── RRDB architecture (Real-ESRGAN backbone) ────────────────────────────────
# Minimal self-contained implementation — no external realesrgan package needed.

import torch.nn as nn
import torch.nn.functional as F


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Real-ESRGAN generator — RRDB network."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64,
                 num_block=23, num_grow_ch=32, scale=4):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # Upsampling
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        if scale == 4:
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        if self.scale == 4:
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))

        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


# ─── Tiled inference ─────────────────────────────────────────────────────────

def tile_inference(model, img_tensor: torch.Tensor, tile_size=512, overlap=32, device="cpu") -> torch.Tensor:
    """
    Process large images in overlapping tiles to avoid OOM errors.
    Blends tile edges with a linear feathering mask.
    """
    b, c, h, w = img_tensor.shape
    stride = tile_size - overlap
    output = torch.zeros(b, c, h * model.scale, w * model.scale, device=device)
    weight = torch.zeros(b, 1, h * model.scale, w * model.scale, device=device)

    for top in range(0, h, stride):
        for left in range(0, w, stride):
            bottom = min(top + tile_size, h)
            right = min(left + tile_size, w)
            tile = img_tensor[:, :, top:bottom, left:right]

            with torch.no_grad():
                out_tile = model(tile)

            # Scale coordinates
            s = model.scale
            ot, ol = top * s, left * s
            ob, or_ = bottom * s, right * s

            # Feathering mask (ramp at edges)
            th, tw = ob - ot, or_ - ol
            mask = torch.ones(1, 1, th, tw, device=device)
            if overlap > 0:
                r = overlap * s
                for i in range(min(r, th)):
                    v = i / r
                    mask[:, :, i, :] *= v
                    mask[:, :, th - 1 - i, :] *= v
                for j in range(min(r, tw)):
                    v = j / r
                    mask[:, :, :, j] *= v
                    mask[:, :, :, tw - 1 - j] *= v

            output[:, :, ot:ob, ol:or_] += out_tile * mask
            weight[:, :, ot:ob, ol:or_] += mask

    return output / weight.clamp(min=1e-8)


# ─── Core upscaler ───────────────────────────────────────────────────────────

class SuperResolver:
    def __init__(self, scale: int = 4, denoise_strength: float = 0.0, tile: int = 512):
        self.scale = scale
        self.denoise_strength = denoise_strength
        self.tile = tile
        self.device = self._pick_device()
        self.model = self._load_model()

    def _pick_device(self) -> torch.device:
        if torch.cuda.is_available():
            d = torch.device("cuda")
            print(f"[✓] Using GPU: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            d = torch.device("mps")
            print("[✓] Using Apple Silicon MPS")
        else:
            d = torch.device("cpu")
            print("[i] Using CPU — this will be slow for large images")
        return d

    def _load_model(self) -> RRDBNet:
        model_path = download_model(self.scale)
        num_block = 6 if self.scale == 2 else 23
        model = RRDBNet(scale=self.scale, num_block=num_block)

        print("[↑] Loading model weights…")
        state = torch.load(model_path, map_location=self.device, weights_only=False)
        # Handle both raw and wrapped checkpoints
        params = state.get("params_ema", state.get("params", state))
        model.load_state_dict(params, strict=True)
        model.eval().to(self.device)
        print("[✓] Model ready")
        return model

    def upscale(self, img: np.ndarray) -> np.ndarray:
        """
        img: H×W×C uint8 BGR (OpenCV format)
        returns: upscaled H×W×C uint8 BGR
        """
        # Optional pre-denoising
        if self.denoise_strength > 0:
            h_val = int(self.denoise_strength * 10)
            img = cv2.fastNlMeansDenoisingColored(img, None, h_val, h_val, 7, 21)

        # BGR → RGB → float32 [0,1]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        h, w = img_rgb.shape[:2]
        use_tile = h > self.tile or w > self.tile
        if use_tile:
            print(f"[i] Image {w}×{h} — using tiled inference ({self.tile}px tiles)")
            out = tile_inference(self.model, tensor, tile_size=self.tile, device=self.device)
        else:
            with torch.no_grad():
                out = self.model(tensor)

        # Back to uint8 BGR
        out_np = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        out_bgr = cv2.cvtColor((out_np * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return out_bgr


# ─── Image I/O helpers ───────────────────────────────────────────────────────

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def save_image(img: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def make_comparison(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Create a side-by-side comparison (bicubic vs AI upscale)."""
    h, w = high.shape[:2]
    low_up = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)

    # Divider
    divider = np.full((h, 6, 3), 200, dtype=np.uint8)
    combined = np.concatenate([low_up, divider, high], axis=1)

    # Labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combined, "Bicubic (naive)", (20, 40), font, 1.2, (255, 255, 255), 2)
    cv2.putText(combined, "AI Super-Resolution", (w + 26, 40), font, 1.2, (255, 255, 255), 2)
    return combined


# ─── Process single image ────────────────────────────────────────────────────

def process_image(src: Path, resolver: SuperResolver, output_dir: Path, compare: bool) -> Path:
    print(f"\n→ Processing: {src.name}")
    img = load_image(src)
    h, w = img.shape[:2]
    print(f"  Input size:  {w} × {h} px")

    out = resolver.upscale(img)
    oh, ow = out.shape[:2]
    print(f"  Output size: {ow} × {oh} px")

    stem = src.stem
    suffix = src.suffix
    out_path = output_dir / f"{stem}_x{resolver.scale}{suffix}"
    save_image(out, out_path)
    print(f"  Saved → {out_path}")

    if compare:
        cmp_path = output_dir / f"{stem}_comparison{suffix}"
        cmp_img = make_comparison(img, out)
        save_image(cmp_img, cmp_path)
        print(f"  Comparison → {cmp_path}")

    return out_path


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AI Super-Resolution — upscale images by predicting pixels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("input", help="Input image file or folder")
    parser.add_argument("--scale", type=int, choices=[2, 4], default=4,
                        help="Upscale factor (default: 4)")
    parser.add_argument("--output", "-o", default=None,
                        help="Output directory (default: <input_dir>/upscaled/)")
    parser.add_argument("--denoise", type=float, default=0.0, metavar="0–1",
                        help="Pre-denoising strength, 0=off (default: 0)")
    parser.add_argument("--tile", type=int, default=512,
                        help="Tile size for large images in pixels (default: 512)")
    parser.add_argument("--compare", action="store_true",
                        help="Also save a bicubic vs AI side-by-side comparison image")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        print(f"[!] Not found: {src}")
        sys.exit(1)

    # Gather files
    if src.is_dir():
        files = [f for f in src.iterdir() if f.suffix.lower() in SUPPORTED]
        if not files:
            print(f"[!] No supported images found in {src}")
            sys.exit(1)
        output_dir = Path(args.output) if args.output else src / "upscaled"
    else:
        if src.suffix.lower() not in SUPPORTED:
            print(f"[!] Unsupported format: {src.suffix}. Supported: {SUPPORTED}")
            sys.exit(1)
        files = [src]
        output_dir = Path(args.output) if args.output else src.parent / "upscaled"

    print(f"\n{'─'*50}")
    print(f"  AI Super-Resolution  ({args.scale}× upscale)")
    print(f"{'─'*50}")
    print(f"  Files to process: {len(files)}")
    print(f"  Output directory: {output_dir}")
    print(f"  Denoise strength: {args.denoise}")
    print(f"  Tile size:        {args.tile}px")
    print(f"{'─'*50}\n")

    resolver = SuperResolver(
        scale=args.scale,
        denoise_strength=args.denoise,
        tile=args.tile,
    )

    results = []
    for f in files:
        try:
            out = process_image(f, resolver, output_dir, compare=args.compare)
            results.append((f, out, None))
        except Exception as e:
            print(f"  [!] Error: {e}")
            results.append((f, None, str(e)))

    print(f"\n{'─'*50}")
    ok = sum(1 for _, o, _ in results if o)
    print(f"  Done. {ok}/{len(files)} images upscaled successfully.")
    if ok:
        print(f"  Results in: {output_dir}")
    print(f"{'─'*50}\n")


if __name__ == "__main__":
    main()
