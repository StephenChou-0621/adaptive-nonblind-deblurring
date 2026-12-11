# Adaptive Non-Blind Image Deblurring with Local Gradient Statistics and Hyper-Laplacian Noise Modeling

## Tested Environment
- OS: Linux
- Python: 3.12.16

---

## Python Dependencies
The following Python packages are required:
- numpy
- scipy
- opencv-python
- scikit-image
- matplotlib
- PyWavelets

All dependencies are standard scientific Python libraries and can be installed via `pip`.

---

## Setup
```bash
conda create -n deblur python=3.12.16 -y
conda activate deblur
pip install -r requirements.txt
```

---

## Dataset and Blur Kernels
All datasets and blur kernels used in this work are **publicly available benchmark resources** that are widely adopted in the image restoration and deblurring literature.  
No proprietary, private, or restricted data are involved.

### Datasets

- **Set12**  
  A widely used benchmark dataset consisting of 12 grayscale images for evaluating image restoration methods. The Set12 dataset has been extensively used in denoising and deblurring studies.

### Blur Kernels

- **Levin Motion Blur Kernels**  
  A set of motion blur kernels introduced by Levin *et al.* in their seminal work on image deblurring.  
  These kernels are commonly used as standard test cases in non-blind motion deblurring experiments and enable fair comparison with existing methods.
  

---

## Code Structure and Key Components

- `main.py`  
  Entry point for all experiments.  

- `./src/`  
  Contains the core implementation of the proposed adaptive non-blind image deblurring algorithm.  
  `src/deconv_gpu.py` is an optional GPU version of the deconvolution (see below).
  
The implementation follows the mathematical formulation described in Section 4 of the manuscript.

---

## How to Run Experiments
### 1. Evaluation with Different Blur Kernels
  To evaluate the proposed method under different blur kernels, run:
```bash
bash RUN.sh
```

### 2. Evaluation with Different Noise Standard Deviations
  Set the parameter `std_noise_set` in `main.py` (e.g., 0.01, 0.02, ...) and run:
```bash
bash RUN.sh
```

### 3. Evaluation with Different Noise Exponents
  Set the parameter `alpha_n_set` in `main.py` (e.g., 0.1 to 0.9) and run:
```bash
bash RUN.sh
```

### 4. GPU (optional)
  The deconvolutions can be solved on an NVIDIA GPU with CuPy. Install the CuPy package that matches your CUDA version (e.g., `pip install cupy-cuda12x`) and set `DEBLUR_GPU=1`:
```bash
DEBLUR_GPU=1 bash RUN.sh
```
  The output images are the same as on the CPU.

### 5. Colour images
  `main.py` treats a blurred input whose three channels differ as a colour image and restores it in the YCbCr colour space:
1. The noise is added independently to the R, G and B channels.
2. The image is converted from RGB to YCbCr (ITU-R BT.601).
3. The Y, Cb and Cr channels are restored separately.
4. The result is converted back to RGB.

  The colour experiment of the paper (Table 15) uses four Kodak images (kodim03, kodim05, kodim15 and kodim23) blurred with kernel 1:
- blurred images: `./data/blur_color/kernel1/`
- ground truth: `./data/sharp_color/`

  To restore them and compute the colour PSNR and SSIM, run:
```bash
bash RUN_color.sh
```

---

## Testing on Custom Data
### Data Preparation
- Place blur kernels (`*.png`) in:  
`./data/kernels/`
- Place blurred images (`*.png`) in:  
`./data/blur/kernel*/`  
according to the applied kernel.
- Place ground-truth images (`*.png`) in:  
`./data/sharp/`

### Notes
- The number of blurred images in `./data/blur/kernel*/` and ground-truth images in `./data/sharp/` must be identical.
- Subdirectories under `./data/blur/` should be named as:  
`kernel1/`, `kernel2/`, `kernel3/`, ...

