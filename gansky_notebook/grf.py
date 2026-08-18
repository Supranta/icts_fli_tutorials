"""
grf.py
======
Everything related to flat-sky power spectra and Gaussian Random Field (GRF)
generation lives here:

  - Estimating the (auto + cross, tomographic) power spectrum of a set of
    real simulation maps, via windowed 2D FFTs, radially binned.
  - Building a per-Fourier-mode covariance matrix from those binned spectra
    and Cholesky-factorizing it.
  - Sampling correlated multivariate GRFs that match that target spectrum
    (used as the GAN's input distribution, replacing the paper's lognormal
    model).

Everything is bundled into a single GRFModel class so that img_size/n_bins/
n_radial_bins (and the derived k-grid, window, bin indices) are computed
once and reused, rather than recomputed on every call.
"""

import os
import pickle

import numpy as np

from utils import log, gb


class GRFModel:
    def __init__(self, img_size, n_bins, n_radial_bins):
        self.img_size = img_size
        self.n_bins = n_bins
        self.n_radial_bins = n_radial_bins
        self.pair_idx = [(i, j) for i in range(n_bins) for j in range(i, n_bins)]

        self.k_grid = self._get_k_grid(img_size)
        k_max = self.k_grid.max()
        self.k_bin_edges = np.linspace(0, k_max, n_radial_bins + 1)
        self.k_bin_centers = 0.5 * (self.k_bin_edges[1:] + self.k_bin_edges[:-1])
        self._bin_idx = np.clip(
            np.digitize(self.k_grid.ravel(), self.k_bin_edges) - 1, 0, n_radial_bins - 1
        )

        self.window = self._hann_window(img_size)
        self.window_corr = np.mean(self.window ** 2)

    # ------------------------------------------------------------------
    # basic FFT / binning utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _get_k_grid(n):
        kfreq = np.fft.fftfreq(n)
        kx, ky = np.meshgrid(kfreq, kfreq, indexing='ij')
        return np.sqrt(kx ** 2 + ky ** 2)

    @staticmethod
    def _hann_window(n):
        w1d = np.hanning(n)
        return np.outer(w1d, w1d)

    @staticmethod
    def fft2_ortho(x, axes=(-2, -1)):
        return np.fft.fft2(x, norm='ortho', axes=axes)

    def radial_bin(self, power2d):
        flat = power2d.ravel()
        sums = np.bincount(self._bin_idx, weights=flat, minlength=self.n_radial_bins)
        counts = np.bincount(self._bin_idx, minlength=self.n_radial_bins)
        return sums / np.maximum(counts, 1)

    # ------------------------------------------------------------------
    # power spectrum estimation
    # ------------------------------------------------------------------
    def cross_power_all_pairs(self, m, window=True):
        """m: (n_bins, H, W) raw map. Returns dict (i,j) -> radially binned power."""
        mw = m * self.window[None, :, :] if window else m
        X = self.fft2_ortho(mw)  # (n_bins, H, W) complex
        out = {}
        for (i, j) in self.pair_idx:
            p2d = np.real(X[i] * np.conj(X[j]))
            if window:
                p2d = p2d / self.window_corr
            out[(i, j)] = self.radial_bin(p2d)
        return out

    def cross_power_all_pairs_batch(self, arr, window=True):
        """arr: (N, n_bins, H, W) raw maps. Returns dict (i,j) -> mean radially-binned
        power over the batch, fully vectorized. Call in chunks for large N to bound
        peak memory (FFT output is complex128)."""
        mw = arr * self.window[None, None, :, :] if window else arr
        X = self.fft2_ortho(mw)  # (N, n_bins, H, W) complex
        out = {}
        for (i, j) in self.pair_idx:
            p2d = np.real(X[:, i] * np.conj(X[:, j]))
            if window:
                p2d = p2d / self.window_corr
            p2d_mean = p2d.mean(axis=0)
            out[(i, j)] = self.radial_bin(p2d_mean)
        return out

    def compute_stats(self, train_arr, cache_path=None, chunk=200):
        """train_arr: (N, n_bins, H, W) raw float32 array already in RAM.
        If cache_path is given and already exists, the cached (mean, std, P_mean)
        result is loaded instead of recomputed (useful across script re-runs)."""
        if cache_path is not None and os.path.exists(cache_path):
            log(f'Loading cached stats from {cache_path}')
            with open(cache_path, 'rb') as f:
                return pickle.load(f)

        n = train_arr.shape[0]
        log(f'Computing target statistics (mean/std/power spectra) over {n} maps...')

        mean = train_arr.mean(axis=(0, 2, 3)).astype(np.float64)
        var = train_arr.var(axis=(0, 2, 3)).astype(np.float64)
        std = np.sqrt(np.maximum(var, 1e-20))

        P_sum = {p: np.zeros(self.n_radial_bins) for p in self.pair_idx}
        n_done = 0
        for start in range(0, n, chunk):
            batch = train_arr[start:start + chunk]
            P_chunk = self.cross_power_all_pairs_batch(batch)
            w = batch.shape[0]
            for p in self.pair_idx:
                P_sum[p] += P_chunk[p] * w
            n_done += w
            log(f'  power spectrum: {min(start + chunk, n)}/{n}')
        P_mean = {p: P_sum[p] / n_done for p in self.pair_idx}

        stats = {'mean': mean, 'std': std, 'P_mean': P_mean}
        if cache_path is not None:
            with open(cache_path, 'wb') as f:
                pickle.dump(stats, f)
        return stats

    def compute_val_reference_stats(self, val_arr):
        """val_arr: (N, n_bins, H, W) raw validation maps. Returns (P dict, list of
        flattened per-bin pixel value arrays) used as the 'ground truth' curves in
        the evaluation plots."""
        P = self.cross_power_all_pairs_batch(val_arr)
        real_vals = [val_arr[:, b].ravel() for b in range(self.n_bins)]
        return P, real_vals

    # ------------------------------------------------------------------
    # target covariance model + GRF sampling
    # ------------------------------------------------------------------
    def build_cov_grid(self, P_mean):
        """Interpolate binned P_ij(k) onto the full 2D k-grid -> (H,W,B,B) covariance field."""
        n = self.img_size
        C_grid = np.zeros((n, n, self.n_bins, self.n_bins))
        for (i, j) in self.pair_idx:
            p = P_mean[(i, j)]
            interp = np.interp(self.k_grid.ravel(), self.k_bin_centers, p, left=p[0], right=p[-1])
            interp = interp.reshape(n, n)
            C_grid[:, :, i, j] = interp
            C_grid[:, :, j, i] = interp
        return C_grid

    def cholesky_grid(self, C_grid, eps=1e-10):
        """PSD-clip + Cholesky factor at every Fourier mode, vectorized."""
        H, W, B, _ = C_grid.shape
        C_flat = C_grid.reshape(-1, B, B)
        C_flat = 0.5 * (C_flat + np.transpose(C_flat, (0, 2, 1)))
        evals, evecs = np.linalg.eigh(C_flat)
        evals = np.clip(evals, eps, None)
        C_flat = np.einsum('nij,nj,nkj->nik', evecs, evals, evecs)
        L_flat = np.linalg.cholesky(C_flat + eps * np.eye(B)[None])
        return L_flat.reshape(H, W, B, B)

    def sample_grf_batch(self, batch_size, L_grid):
        """Vectorized generation of correlated multivariate GRFs (raw units)."""
        n = self.img_size
        white = np.random.randn(batch_size, self.n_bins, n, n).astype(np.float32)
        W_hat = np.fft.fft2(white, norm='ortho')
        W_hat_r = np.moveaxis(W_hat, 1, -1)                      # (batch,H,W,B)
        Y_hat_r = np.einsum('hwij,bhwj->bhwi', L_grid, W_hat_r)  # (batch,H,W,B)
        Y_hat = np.moveaxis(Y_hat_r, -1, 1)                      # (batch,B,H,W)
        Y = np.fft.ifft2(Y_hat, norm='ortho').real
        return Y.astype(np.float32)

    def pregenerate_grf_pool(self, n_total, L_grid, std, chunk=250):
        """Generate the fixed GRF pool once, already normalized by std. Chunked to
        bound peak RAM during generation (the einsum step is the memory-heavy part)."""
        n = self.img_size
        log(f'Pregenerating {n_total} GRF maps '
            f'({gb(n_total * self.n_bins * n * n):.2f} GB, in chunks of {chunk})...')
        std32 = std.astype(np.float32).reshape(1, self.n_bins, 1, 1)
        pool = np.empty((n_total, self.n_bins, n, n), dtype=np.float32)
        for start in range(0, n_total, chunk):
            bs = min(chunk, n_total - start)
            pool[start:start + bs] = self.sample_grf_batch(bs, L_grid) / std32
            log(f'  GRF pool: {start + bs}/{n_total}')
        return pool
