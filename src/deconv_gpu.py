"""Optional GPU (CuPy) version of image_ops.deconv that solves the whole lambda library at once.

Same algorithm and float64 arithmetic as image_ops.deconv: mirror padding, look-up tables for the
w-subproblems (np.interp semantics), FFT solution of the x-subproblem, 9 beta steps x 16 passes, data
term only on the observed pixels.  The results agree with image_ops.deconv to about 1e-10 (the FFT
libraries round differently), and the 8-bit outputs are identical.  The lambdas are stacked along a
batch axis and solved together.

Used by main.py when the environment variable DEBLUR_GPU=1 is set.  Requires an NVIDIA GPU and CuPy,
which is imported only here.  DEBLUR_GPU_MEM_GB (default 3) bounds the GPU memory of one batch.
"""
import os

import numpy as np

N_INNER = 16                                  # w/x alternations per beta, as in image_ops.deconv
_LUT_V = np.arange(-10, 10 + 0.0001, 0.0001)  # look-up table grid, as in image_ops.deconv
_GAMMA = 1 / 50                               # beta_g / beta_n, as in image_ops.deconv

_cp = None
_interp = None


def _cupy():
    global _cp, _interp
    if _cp is None:
        import cupy
        _cp = cupy
        # np.interp on the table grid, one table per batch entry (row); no fused multiply-add, so that
        # the rounding is that of numpy
        _interp = cupy.ElementwiseKernel(
            "float64 v, int64 row, raw float64 xp, raw float64 tab, int64 G",
            "float64 out",
            r"""
            const long long o = row * G;
            if (!(v > xp[0])) {
                out = tab[o];
            } else if (v >= xp[G - 1]) {
                out = tab[o + G - 1];
            } else {
                long long j = (long long)floor((v - xp[0]) / (xp[1] - xp[0]));
                if (j < 0) j = 0;
                if (j > G - 2) j = G - 2;
                while (j > 0 && v < xp[j]) j--;
                while (j < G - 2 && v >= xp[j + 1]) j++;
                double slope = (tab[o + j + 1] - tab[o + j]) / (xp[j + 1] - xp[j]);
                out = __dadd_rn(__dmul_rn(slope, __dsub_rn(v, xp[j])), tab[o + j]);
            }
            """,
            "lut_interp")
    return _cp


def _psf2otf(k, shape):
    K = np.zeros(shape, dtype=np.complex128)
    h, w = k.shape
    K[:h, :w] = k
    K = np.roll(K, -(h // 2), axis=0)
    K = np.roll(K, -(w // 2), axis=1)
    return np.fft.fft2(K)


def _tables(betas, alpha):
    """Look-up tables of argmin_w |w|^alpha + beta/2 (w - v)^2 for the distinct betas (4 Newton steps
    from w = v, then w or 0, whichever has the lower cost, as in image_ops.deconv) and, per batch entry,
    the row of its table."""
    if any(abs(alpha - a) < 1e-9 for a in (1, 2 / 3, 1 / 2)):
        raise NotImplementedError("the GPU version implements only the Newton solver "
                                  "(alpha not 1, 2/3 or 1/2); use the CPU version")
    cp = _cupy()
    uniq, inv = np.unique(np.asarray(betas, dtype=np.float64), return_inverse=True)
    v = cp.asarray(_LUT_V)[None, :]
    beta = cp.asarray(uniq)[:, None]
    w = cp.repeat(v, len(uniq), axis=0)
    for _ in range(4):
        df = alpha * cp.sign(w) * cp.abs(w) ** (alpha - 1) + beta * (w - v)
        ddf = alpha * (alpha - 1) * cp.abs(w) ** (alpha - 2) + beta
        w -= df / ddf
    w = cp.where(cp.isfinite(w), w, 0)
    cost0 = (beta / 2) * v ** 2
    costw = cp.abs(w) ** alpha + (beta / 2) * (w - v) ** 2
    tab = cp.where(costw < cost0, w, 0)
    return cp.ascontiguousarray(tab), cp.asarray(inv.astype(np.int64)).reshape(-1, 1, 1)


def _hqs(y, k, alpha, alpha_n, lams, p, n_inner):
    cp = _cupy()
    gamma = _GAMMA
    M, N = y.shape
    K = cp.asarray(_psf2otf(k, (M, N)))
    DtD = cp.asarray(np.abs(_psf2otf(np.array([[1, -1]]), (M, N))) ** 2
                     + np.abs(_psf2otf(np.array([[1], [-1]]), (M, N))) ** 2)
    yg = cp.asarray(y)
    KtY = cp.conj(K) * cp.fft.fft2(yg)
    denom = cp.abs(K) ** 2 + gamma * DtD
    mask = cp.zeros((M, N), dtype=bool)
    mask[p:-p, p:-p] = True
    grid = cp.asarray(_LUT_V)
    G = grid.size
    blur = lambda img: cp.fft.ifft2(cp.fft.fft2(img) * K).real            # noqa: E731
    blur_T = lambda img: cp.fft.ifft2(cp.fft.fft2(img) * K.conj()).real   # noqa: E731
    dx = lambda a: cp.roll(a, -1, axis=-1) - a                            # noqa: E731
    dy = lambda a: cp.roll(a, -1, axis=-2) - a                            # noqa: E731
    dx_T = lambda a: cp.roll(a, 1, axis=-1) - a                           # noqa: E731
    dy_T = lambda a: cp.roll(a, 1, axis=-2) - a                           # noqa: E731

    x = cp.repeat(yg[None], len(lams), axis=0)
    for beta_g in np.geomspace(1, 2 ** 8, num=9):
        tn, rn = _tables(beta_g * lams / gamma, alpha_n)   # data term, one table per lambda
        tg, rg = _tables([beta_g], alpha)                  # gradients
        for _ in range(n_inner):
            r = yg - blur(x)
            w_n = cp.where(mask, _interp(r, rn, grid, tn, G), r)   # no data term on the padded pixels
            w_x = _interp(dx(x), rg, grid, tg, G)
            w_y = _interp(dy(x), rg, grid, tg, G)
            rhs = KtY + cp.fft.fft2(-blur_T(w_n) + gamma * (dx_T(w_x) + dy_T(w_y)))
            x = cp.clip(cp.fft.ifft2(rhs / denom).real, 0, 1)
    return x


def deconv_batch(blurimg, alpha, alpha_n, lams, kernel, n_inner=N_INNER):
    """image_ops.deconv(blurimg, alpha, alpha_n, lams[i], kernel) for every i, on the GPU.
    Returns a list of numpy arrays."""
    cp = _cupy()
    lams = np.asarray(lams, dtype=np.float64).ravel()
    p = kernel.shape[0]
    if p % 2 == 0:
        raise ValueError("kernel size must be odd")
    y = np.pad(blurimg, p, mode="reflect")          # mirror padding of image_ops.deconv
    per_entry = 23 * 8 * y.size                     # ~23 arrays of doubles per batch entry
    batch = max(1, int(float(os.environ.get("DEBLUR_GPU_MEM_GB", "3")) * 2 ** 30 // per_entry))
    out = []
    try:
        for s in range(0, len(lams), batch):
            x = _hqs(y, kernel, alpha, alpha_n, lams[s:s + batch], p, n_inner)
            out.extend(cp.asnumpy(x[:, p:-p, p:-p]))
            del x
    finally:
        cp.get_default_memory_pool().free_all_blocks()
    return out
