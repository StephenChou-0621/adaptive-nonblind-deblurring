import cv2
import numpy as np
import os
from os.path import join
import sys
import src.image_ops as ops
import src.param_est as param
import src.utils as utils


YCBCR = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])
YCBCR_OFF = np.array([0.0, 0.5, 0.5])


def is_color(path):
    """True for an image file whose three channels are not identical."""
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    return not (np.array_equal(im[..., 0], im[..., 1]) and np.array_equal(im[..., 1], im[..., 2]))


def deblur(B, kernel, alpha=0.8, std_true=None):
    """Restore one grey image (or one channel) B with values in [0,1]."""
    # step 1,2
    # std_n
    B_HH = param.DWT_HH(B)
    Bgx, Bgy = ops.x_grad_map(B_HH), ops.y_grad_map(B_HH)
    L = 10
    sgx, sgy = param.local_std(Bgx, L), param.local_std(Bgy, L)

    sort_sgx, sort_sgy = np.sort(sgx.flatten()), np.sort(sgy.flatten())
    # knee of the sorted local stds (revision; the submitted version used the first turning point,
    # find_turning_pt, and utils.sigma_noise with the calibration constant sqrt(2))
    (sgx_n, tau_x), (sgy_n, tau_y) = param.knee_noise_stats(sort_sgx), param.knee_noise_stats(sort_sgy)
    sigma_n = utils.sigma_noise_avg(sgx_n, sgy_n, utils.Eg(np.array([1, 0, -1])))

    # print the estimated noise std
    print("std_n=", sigma_n)

    # NOTE: To check the error of the estimated noise std, pass std_true (see check_noise_std in main)
    if std_true is not None:
        print("err=", sigma_n - std_true)

    # sigma_gsx,y
    Bgx, Bgy = ops.x_grad_map(B), ops.y_grad_map(B)
    sgx, sgy = param.local_std(Bgx, L), param.local_std(Bgy, L)
    sigma_gsx, sigma_gsy = utils.sigma_gs(sgx, sgx_n, tau_x), utils.sigma_gs(sgy, sgy_n, tau_y)

    # 1D-interpolation deconv.
    # step 3
    lam_map = (np.sqrt(2 * sigma_n**2 / (sigma_gsx**2 + sigma_gsy**2))) ** alpha

    # data term: the noise type is decided from rho = sigma_MAD(HH) / sigma_n.  Heavy-tailed noise
    # (rho < 0.96): fixed exponent alpha_n = 0.4 (the submitted version restored the image twice and
    # estimated alpha_n from the residual of the first restoration).  Gaussian noise: quadratic data term
    # (alpha_n = 2) and lambda multiplied by 0.5 sigma_n^1.2 (src/utils.py, data_term).
    alpha_n, factor, rho = utils.data_term(sigma_n, B_HH)
    print("rho=", rho, "alpha_n=", alpha_n)
    if factor != 1.0:
        lam_map = lam_map * factor
    C = lam_map.min()
    # Eq. 37: lambda_i = C 2^i (revision; the submitted version used C 2^(alpha i / 3))
    lam_N = int(np.ceil(np.log2(lam_map.max() / C) / np.log2(utils.LIB_STEP)) + 2)
    lam_library = utils.lambda_library(alpha, C, lam_N, step=utils.LIB_STEP)

    # step 4 (ops.deconv: data term only on the observed pixels, 16 w/x alternations per beta -- revision)
    # NOTE: with the environment variable DEBLUR_GPU=1, the whole library is solved on the GPU
    # (src/deconv_gpu.py, requires CuPy); the 8-bit results are the same as on the CPU.
    gpu = None
    if os.environ.get("DEBLUR_GPU") == "1":
        import src.deconv_gpu as deconv_gpu
        gpu = deconv_gpu.deconv_batch(B, alpha, alpha_n, lam_library, kernel)
    I_library = {}
    sat, prev_I = False, None
    for i in range(len(lam_library)):
        if not sat:
            I_library[i] = gpu[i] if gpu is not None else ops.deconv(B, alpha, alpha_n, lam_library[i], kernel)
        else:
            I_library[i] = prev_I.copy()
            continue
        if np.array_equal(I_library[i], prev_I):
            sat = True
        else:
            prev_I = I_library[i].copy()

    # Eq. 39: index with lambda_i <= lambda < lambda_{i+1}, weight without exponent (the submitted
    # version used ** 1.4); Eq. 40: interpolation of the two restored images, for all pixels at once
    index_map = np.floor(np.log2(lam_map / C) / np.log2(utils.LIB_STEP)).astype(int)
    lam_lib = np.asarray(lam_library)
    w_map = np.log(lam_lib[index_map + 1] / lam_map) / np.log(lam_lib[index_map + 1] / lam_lib[index_map])
    lib = np.stack([I_library[i] for i in range(len(lam_library))])
    rows, cols = np.indices(lam_map.shape)
    I_opt = w_map * lib[index_map, rows, cols] + (1 - w_map) * lib[index_map + 1, rows, cols]
    I_opt = np.clip(I_opt, 0, 1)
    return I_opt


def deblur_color(B, kernel, alpha=0.8, std_true=None):
    """Colour image B (H, W, 3), RGB in [0,1] (revision): converted to YCbCr (ITU-R BT.601 full range,
    Cb and Cr offset by 1/2), Y, Cb and Cr restored separately by deblur(), converted back to RGB.
    The blur is the same in all channels, so the blur model holds for Y, Cb and Cr as well."""
    T = np.einsum("ij,jhw->ihw", YCBCR, B.transpose(2, 0, 1)) + YCBCR_OFF[:, None, None]
    R = np.stack([deblur(T[c], kernel, alpha, std_true) for c in range(3)]) - YCBCR_OFF[:, None, None]
    I = np.einsum("ij,jhw->ihw", np.linalg.inv(YCBCR), R)
    return np.clip(I, 0, 1).transpose(1, 2, 0)


def main():
    # NOTE: To try other noise std by setting std_noise_set = [0.01,0.05]
    # To set clean image, set std_noise_set = 0
    alpha, std_noise_set = 0.8, 0.01
    _, bpath, cpath, rpath1, rpath2, kpath = sys.argv
    kernel = cv2.imread(kpath, cv2.IMREAD_GRAYSCALE).astype(np.float64)
    kernel /= kernel.sum()
    # colour images (three different channels) are detected from the blurred input file
    color = is_color(bpath)

    # add noise
    # NOTE: To try other noise exponents, set alpha_n_set in [0.1,0.9]
    alpha_n_set = 0.3
    if color:
        # independent noise in every channel (seed = channel index: R 0, G 1, B 2)
        B = cv2.cvtColor(cv2.imread(bpath, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float64) / 255
        M, N = B.shape[:2]
        noise = np.stack([utils.hyper_Laplacian_noise((M, N), alpha_n_set, std_noise_set, seed=c)
                          for c in range(3)], axis=2)
    else:
        B, I_gt = ops.read_img(bpath, cpath)  # [0,1]
        M, N = B.shape
        noise = utils.hyper_Laplacian_noise((M, N), alpha_n_set, std_noise_set, seed=0)
    B = ops.make_noisy_img(B, noise)

    # save noised blur img
    B_int = B * 255
    B_int = B_int.astype(np.uint8)
    os.makedirs(rpath1, exist_ok=True)
    filename = os.path.basename(bpath)
    ind, _ = os.path.splitext(filename)
    temp = join(rpath1, "{}.png".format(ind if color else int(ind)))
    if color:
        cv2.imwrite(temp, cv2.cvtColor(B_int, cv2.COLOR_RGB2BGR))
        B = cv2.cvtColor(cv2.imread(temp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float64) / 255
    else:
        cv2.imwrite(temp, B_int)
        B = cv2.imread(temp, cv2.IMREAD_GRAYSCALE).astype(np.float64) / 255

    # NOTE: To check the error of estimated noise std, set check_noise_std=True
    check_noise_std = False
    std_true = std_noise_set if check_noise_std else None

    # steps 1-4 (colour images: in YCbCr, every channel separately)
    I_opt = deblur_color(B, kernel, alpha, std_true) if color else deblur(B, kernel, alpha, std_true)

    # save resulted deblur img
    I_opt = I_opt * 255
    I_opt = np.round(I_opt).astype(np.uint8)  # rounded (revision; the earlier version truncated)
    os.makedirs(rpath2, exist_ok=True)
    out = join(rpath2, "{}.png".format(ind if color else int(ind)))
    cv2.imwrite(out, cv2.cvtColor(I_opt, cv2.COLOR_RGB2BGR) if color else I_opt)


if __name__ == "__main__":
    main()
