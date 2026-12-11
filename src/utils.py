import numpy as np
import math


def hyper_Laplacian_noise(shape, alpha, std, seed=None):
    rng = np.random.default_rng(seed)
    beta = std * np.sqrt(math.gamma(1 / alpha) / math.gamma(3 / alpha))
    T = rng.gamma(shape=1 / alpha, scale=1.0, size=shape)
    S = rng.choice([-1.0, 1.0], size=shape)
    return beta * S * (T ** (1.0 / alpha))


def Eg(g):
    return np.sum(g * g)


def sigma_noise(sgx_n, sgy_n, E):
    epsilon = 1e-8
    sigma_n = np.sqrt((sgx_n**2 + sgy_n**2 + epsilon) / E)
    return sigma_n


def sigma_noise_avg(sgx_n, sgy_n, E):
    """Eq. 17 (revision): the two directions averaged; the gradient filter multiplies the variance by E."""
    return np.sqrt((sgx_n**2 + sgy_n**2) / (2 * E))


def sigma_gs(sg, sg_n, floor=1e-8):
    # floor: tau of Eq. 24 (revision); the submitted version used 1e-8
    sgs = sg**2 - sg_n**2
    sgs[sgs < floor] = floor
    return np.sqrt(sgs)


LIB_STEP = 2.0  # ratio of consecutive library entries, lambda_i = C 2^i (Eq. 37, revision)

GAUSS_THR = 0.96
GAUSS_C = 0.5


def sigma_mad(HH):
    # Donoho & Johnstone: median(|HH|) / 0.6745 over the non-zero coefficients (= skimage estimate_sigma)
    d = np.abs(HH[HH != 0])
    return float(np.median(d) / 0.6744897501960817)


def data_term(sigma_n, HH):
    """(alpha_n, lambda factor, rho) of the data term: hyper-Laplacian (0.4, 1) or Gaussian (2, c sigma_n^1.2)."""
    rho = sigma_mad(HH) / sigma_n
    if rho >= GAUSS_THR:
        return 2.0, GAUSS_C * sigma_n ** 1.2, rho
    return 0.4, 1.0, rho


def lambda_library(alpha, C, N, step=None):
    # step=None: lambda_i = C 2^(alpha i / 3), the submitted version (kept for the archived main_*.py);
    # main.py uses step=LIB_STEP
    i = np.arange(N, dtype=np.float64)  # i = 0 ~ N-1
    if step is None:
        return C * (2 ** ((alpha / 3) * i))
    return C * step**i
