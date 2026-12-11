#!/usr/bin/env bash
# Colour images of the paper (Table 15): Kodak kodim03, kodim05, kodim15, kodim23 blurred with kernel 1.
set -euo pipefail
for f in data/blur_color/kernel1/*.png; do
  name=$(basename "$f")
  python main.py "$f" "data/sharp_color/$name" results/color/blur_noised results/color/deblur data/kernels/kernel1.png
done
python eval_color.py
