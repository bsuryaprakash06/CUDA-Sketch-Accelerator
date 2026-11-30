"""Generate a deterministic synthetic high-resolution image for CUDA filter benchmarking."""

import argparse
from pathlib import Path
import cv2
import numpy as np


def generate_sample_image(output_path: Path, width: int = 1920, height: int = 1080) -> Path:
    """Create a synthetic BGR test image containing smooth gradients and sharp edges."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Smooth diagonal RGB gradient background (exercises Gaussian blur & contrast)
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    img = np.stack([xv, yv, np.flipud(xv)], axis=-1)

    # Add crisp geometric shapes (exercises Sobel edge detection, sharpen, and pencil sketch)
    cx, cy = width // 2, height // 2
    cv2.circle(img, (cx, cy), min(width, height) // 4, (240, 240, 240), thickness=8)
    cv2.rectangle(img, (cx - 300, cy - 200), (cx + 300, cy + 200), (30, 30, 30), thickness=6)
    cv2.line(img, (0, 0), (width - 1, height - 1), (255, 220, 60), thickness=4)
    cv2.line(img, (width - 1, 0), (0, height - 1), (60, 220, 255), thickness=4)

    cv2.imwrite(str(output_path), img)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic sample image for benchmarking.")
    parser.add_argument("--output", type=Path, default=Path("images/sample.jpg"), help="Output image path")
    parser.add_argument("--width", type=int, default=1920, help="Image width in pixels (default: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Image height in pixels (default: 1080)")
    args = parser.parse_args()

    out = generate_sample_image(args.output, width=args.width, height=args.height)
    print(f"Generated sample image at {out} ({args.width}x{args.height})")


if __name__ == "__main__":
    main()
