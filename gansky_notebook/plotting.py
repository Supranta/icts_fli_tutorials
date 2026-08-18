"""
plotting.py
===========
All figure-saving functions used during / after training:
  - loss curves
  - map comparisons (real sim / GRF input / GAN output, per tomographic bin)
  - power spectrum + PDF comparison ("full evaluation")

Nothing here trains anything -- these functions just consume a trained
(or in-training) generator plus a GRFModel instance (see grf.py) and write
PNGs to disk.
"""

import os

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_loss_plot(loss_history, out_path):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(loss_history['disc_real'], label='D real', alpha=0.7, lw=0.8)
    axes[0].plot(loss_history['disc_fake'], label='D fake', alpha=0.7, lw=0.8)
    axes[0].set_ylabel('Discriminator hinge loss')
    axes[0].legend()
    axes[1].plot(loss_history['gen_adv'], label='G adversarial', alpha=0.7, lw=0.8)
    axes[1].plot(loss_history['gen_scale'], label='G scale', alpha=0.7, lw=0.8)
    axes[1].set_ylabel('Generator loss')
    axes[1].set_xlabel('Iteration')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def save_map_comparison(gen_ema, val_arr, grf_model, L_grid, std, device,
                         out_prefix, n_examples=3):
    """val_arr: (N,B,H,W) raw validation maps preloaded in RAM.
    grf_model: a grf.GRFModel instance (provides sample_grf_batch, n_bins)."""
    gen_ema.eval()
    n_bins = grf_model.n_bins
    idxs = np.random.choice(val_arr.shape[0], n_examples, replace=False)
    real_maps = val_arr[idxs]  # (n,B,H,W) raw

    grf_raw = grf_model.sample_grf_batch(n_examples, L_grid)          # raw units
    grf_norm = grf_raw / std.astype(np.float32).reshape(1, n_bins, 1, 1)
    with torch.no_grad():
        gan_out = gen_ema(torch.from_numpy(grf_norm).float().to(device)).cpu().numpy()
    gan_out_raw = gan_out * std.astype(np.float32).reshape(1, n_bins, 1, 1)

    for b in range(n_bins):
        fig, axes = plt.subplots(n_examples, 3, figsize=(9, 3 * n_examples))
        if n_examples == 1:
            axes = axes[None, :]
        vmin, vmax = np.percentile(real_maps[:, b], [1, 99])
        col_titles = ['Real sim', 'GRF input', 'GAN output']
        col_data = [real_maps[:, b], grf_raw[:, b], gan_out_raw[:, b]]
        for e in range(n_examples):
            for c in range(3):
                axes[e, c].imshow(col_data[c][e], vmin=vmin, vmax=vmax, cmap='viridis')
                axes[e, c].axis('off')
                if e == 0:
                    axes[e, c].set_title(col_titles[c])
        fig.suptitle(f'Bin {b + 1}')
        fig.tight_layout()
        fig.savefig(f'{out_prefix}_bin{b + 1}.png', dpi=130)
        plt.close(fig)
    gen_ema.train()


def full_evaluation(gen_ema, real_P, real_vals, grf_model, L_grid, std, device,
                     out_dir, n_eval=500, tag=''):
    """Compares real sim / GRF input / GAN output via power spectrum + PDF,
    using n_eval freshly generated GAN mocks (independent of the training pool)."""
    gen_ema.eval()
    n_bins = grf_model.n_bins
    pair_idx = grf_model.pair_idx
    k_bin_centers = grf_model.k_bin_centers

    grf_P = {p: np.zeros(grf_model.n_radial_bins) for p in pair_idx}
    gan_P = {p: np.zeros(grf_model.n_radial_bins) for p in pair_idx}
    grf_vals = [[] for _ in range(n_bins)]
    gan_vals = [[] for _ in range(n_bins)]

    n_done = 0
    eval_batch = 25
    while n_done < n_eval:
        bs = min(eval_batch, n_eval - n_done)
        grf_raw = grf_model.sample_grf_batch(bs, L_grid)
        grf_norm = grf_raw / std.astype(np.float32).reshape(1, n_bins, 1, 1)
        with torch.no_grad():
            gan_out = gen_ema(torch.from_numpy(grf_norm).float().to(device)).cpu().numpy()
        gan_raw = gan_out * std.astype(np.float32).reshape(1, n_bins, 1, 1)

        Pg = grf_model.cross_power_all_pairs_batch(grf_raw)
        Pa = grf_model.cross_power_all_pairs_batch(gan_raw)
        for p in pair_idx:
            grf_P[p] += Pg[p] * bs
            gan_P[p] += Pa[p] * bs
        for b in range(n_bins):
            grf_vals[b].append(grf_raw[:, b].ravel())
            gan_vals[b].append(gan_raw[:, b].ravel())
        n_done += bs

    for p in pair_idx:
        grf_P[p] /= n_done
        gan_P[p] /= n_done
    grf_vals = [np.concatenate(v) for v in grf_vals]
    gan_vals = [np.concatenate(v) for v in gan_vals]

    # ---- power spectrum (auto, per bin) ----
    fig, axes = plt.subplots(1, n_bins, figsize=(4 * n_bins, 4))
    for b in range(n_bins):
        ax = axes[b]
        ax.loglog(k_bin_centers[1:], real_P[(b, b)][1:], 'k-', label='Real sim')
        ax.loglog(k_bin_centers[1:], grf_P[(b, b)][1:], 'C1--', label='GRF input')
        ax.loglog(k_bin_centers[1:], gan_P[(b, b)][1:], 'C3-.', label='GAN output')
        ax.set_title(f'Bin {b + 1} auto power')
        ax.set_xlabel(r'k [pixel$^{-1}$]')
        if b == 0:
            ax.set_ylabel('P(k)')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'power_spectrum{tag}.png'), dpi=130)
    plt.close(fig)

    # ---- PDF ----
    fig, axes = plt.subplots(1, n_bins, figsize=(4 * n_bins, 4))
    for b in range(n_bins):
        ax = axes[b]
        lo, hi = np.percentile(real_vals[b], [0.5, 99.5])
        bins = np.linspace(lo, hi, 60)
        ax.hist(real_vals[b], bins=bins, histtype='step', density=True, color='k', label='Real sim')
        ax.hist(grf_vals[b], bins=bins, histtype='step', density=True, color='C1', label='GRF input')
        ax.hist(gan_vals[b], bins=bins, histtype='step', density=True, color='C3', label='GAN output')
        ax.set_title(f'Bin {b + 1} PDF')
        ax.set_xlabel(r'$\kappa$')
        if b == 0:
            ax.set_ylabel(r'P($\kappa$)')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'pdf_comparison{tag}.png'), dpi=130)
    plt.close(fig)

    gen_ema.train()
