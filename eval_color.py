"""Colour PSNR and SSIM as in the colour experiment of the paper: PSNR from the mean squared error over the three
channels, SSIM averaged over the channels (full image, data range 1)."""
import glob
import os

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

res = []
for p in sorted(glob.glob("results/color/deblur/*.png")):
    name = os.path.basename(p)
    I = cv2.imread(p).astype(np.float64) / 255
    G = cv2.imread(os.path.join("data/sharp_color", name)).astype(np.float64) / 255
    psnr = 10 * np.log10(1 / np.mean((G - I) ** 2))
    s = float(np.mean([ssim(G[..., c], I[..., c], data_range=1.0) for c in range(3)]))
    res.append((psnr, s))
    print(f"{name}: PSNR {psnr:.2f} dB, SSIM {s:.4f}")
print(f"average: PSNR {np.mean([r[0] for r in res]):.2f} dB, SSIM {np.mean([r[1] for r in res]):.4f}")
