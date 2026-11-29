import cv2
import numpy as np
import os
from os.path import join
import sys
import src.image_ops as ops
import src.param_est as param
import src.utils as utils


def main():
    # NOTE: To try other noise std by setting std_noise_set = [0.01,0.05]
    # To set clean image, set std_noise_set = 0
    alpha, std_noise_set = 0.8, 0.01
    _, bpath, cpath, rpath1, rpath2, kpath = sys.argv
    B, I_gt = ops.read_img(bpath, cpath)  # [0,1]
    M, N = B.shape
    kernel = cv2.imread(kpath, cv2.IMREAD_GRAYSCALE).astype(np.float64)
    kernel /= kernel.sum()

    # add noise
    # NOTE: To try other noise exponents, set alpha_n_set in [0.1,0.9]
    alpha_n_set = 0.3
    noise = utils.hyper_Laplacian_noise((M, N), alpha_n_set, std_noise_set, seed=0)
    B = ops.make_noisy_img(B, noise)

    # save noised blur img
    B_int = B * 255
    B_int = B_int.astype(np.uint8)
    os.makedirs(rpath1, exist_ok=True)
    filename = os.path.basename(bpath)
    ind, _ = os.path.splitext(filename)
    cv2.imwrite(join(rpath1, "{}.png".format(int(ind))), B_int)
    temp = join(rpath1, "{}.png".format(int(ind)))
    B = cv2.imread(temp, cv2.IMREAD_GRAYSCALE).astype(np.float64) / 255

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

    # NOTE: To check the error of estimated noise std, set check_noise_std=True
    check_noise_std=False
    if check_noise_std:
        print("err=",sigma_n-std_noise_set)

    # sigma_gsx,y
    Bgx, Bgy = ops.x_grad_map(B), ops.y_grad_map(B)
    sgx, sgy = param.local_std(Bgx, L), param.local_std(Bgy, L)
    sigma_gsx, sigma_gsy = utils.sigma_gs(sgx, sgx_n, tau_x), utils.sigma_gs(sgy, sgy_n, tau_y)

    # exponent of the data term: fixed.  The submitted version restored the image twice and estimated
    # alpha_n from the residual of the first restoration; with the
    # regularization weight of Eq. 36, a fixed exponent of 0.4 is simpler and more accurate.
    alpha_n = 0.4

    # 1D-interpolation deconv.
    # step 3
    lam_map = (np.sqrt(2 * sigma_n**2 / (sigma_gsx**2 + sigma_gsy**2))) ** alpha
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

    # save resulted deblur img
    I_opt = I_opt * 255
    I_opt = I_opt.astype(np.uint8)
    os.makedirs(rpath2, exist_ok=True)
    filename = os.path.basename(bpath)
    ind, _ = os.path.splitext(filename)
    cv2.imwrite(join(rpath2, "{}.png".format(int(ind))), I_opt)


if __name__ == "__main__":
    main()
