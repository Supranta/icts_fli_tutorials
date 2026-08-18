"""
data.py
=======
Disk -> RAM -> GPU data pipeline.

Real simulation maps are loaded from disk once into a RAM array, then (along
with the pregenerated GRF pool from grf.py) moved onto the GPU once, so that
training iterations only ever index into already-resident tensors -- no
per-iteration disk reads or host->device copies.
"""

import os
import glob

import numpy as np
import torch

from utils import log, gb


def list_data_files(data_dir, n_maps_total):
    files = glob.glob(os.path.join(data_dir, '*.npy'))
    files = sorted(files, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    if len(files) < n_maps_total:
        raise RuntimeError(f'Expected >= {n_maps_total} .npy files in {data_dir}, found {len(files)}')
    return files[:n_maps_total]


def load_map(path, n_bins, img_size):
    m = np.load(path).astype(np.float32)
    if m.shape[0] != n_bins and m.shape[-1] == n_bins:
        m = np.moveaxis(m, -1, 0)
    if m.shape != (n_bins, img_size, img_size):
        raise ValueError(f'Unexpected map shape {m.shape} for {path}, expected ({n_bins},{img_size},{img_size})')
    return m


def load_all_maps(file_list, n_bins, img_size, tag=''):
    """Load every file into one preallocated (N,B,H,W) float32 array (RAM, once)."""
    n = len(file_list)
    arr = np.empty((n, n_bins, img_size, img_size), dtype=np.float32)
    log(f'Loading {n} {tag} maps into RAM ({gb(arr.size):.2f} GB)...')
    for k, path in enumerate(file_list):
        arr[k] = load_map(path, n_bins, img_size)
        if (k + 1) % 1000 == 0:
            log(f'  loaded {k + 1}/{n}')
    return arr


def to_device_with_fallback(arr, name, device):
    """Try to move a numpy array to `device` as a single tensor. If that fails
    (out of GPU memory), keep it on CPU (pinned, for faster later transfers)
    and return on_gpu=False so the training loop knows to .to(device) per batch."""
    t_cpu = torch.from_numpy(arr)
    if device.type != 'cuda':
        return t_cpu, False
    try:
        t_gpu = t_cpu.to(device)
        log(f'{name}: preloaded onto GPU ({gb(arr.size):.2f} GB).')
        return t_gpu, True
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            torch.cuda.empty_cache()
            log(f'WARNING: {name} did not fit on GPU ({gb(arr.size):.2f} GB) -- '
                f'falling back to CPU storage with per-batch transfer. ({e})')
            return t_cpu.pin_memory(), False
        raise


class GPUIndexSampler:
    """Epoch-style shuffled index sampler. Works whether the underlying tensor
    lives on GPU or CPU -- the sampler itself just tracks index order."""
    def __init__(self, n, batch_size, device_for_indices):
        self.n = n
        self.batch_size = batch_size
        self.device = device_for_indices
        self._reset()

    def _reset(self):
        self.perm = torch.randperm(self.n, device=self.device)
        self.pos = 0

    def next_idx(self):
        if self.pos + self.batch_size > self.n:
            self._reset()
        idx = self.perm[self.pos:self.pos + self.batch_size]
        self.pos += self.batch_size
        return idx


def get_batch(data_tensor, idx, on_gpu, device):
    """Index into the (possibly CPU-resident) data tensor and return a GPU batch."""
    batch = data_tensor[idx]
    if not on_gpu:
        batch = batch.to(device, non_blocking=True)
    return batch
