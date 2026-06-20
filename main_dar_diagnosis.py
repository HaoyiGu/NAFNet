#!/usr/bin/env python3
"""
DAR-style diagnosis of NAFNet: forward magnitude inflation,
backward gradient decay, and block-wise similarity/redundancy.

Reference: "Rethinking Cross-Layer Information Routing in Diffusion Transformers"
           (arXiv:2605.20708), Figure 2 / Section 3.

Usage:
    python main_dar_diagnosis.py
    python main_dar_diagnosis.py --opt options/test_nafnet.json --n_images 8 --crop 128
"""

import os
import re
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils import utils_image as util
from models.network_nafnet import NAFNet


# ------------------------------------------------------------------ #
#  helpers                                                             #
# ------------------------------------------------------------------ #

def parse_json_with_comments(path):
    with open(path) as f:
        content = f.read()
    content = re.sub(r'//[^\n]*', '', content)
    return json.loads(content)


def build_model(opt):
    return NAFNet(
        in_nc=1, out_nc=1,
        nc=opt['nc'],
        nb_s=opt['nb_s'],
        nb_c=opt['nb_c'],
        mode=opt['mode'],
        DW_Expand=opt.get('DW_Expand', 2),
        FFN_Expand=opt.get('FFN_Expand', 2),
        drop_out_rate=opt.get('drop_out_rate', 0.0),
        n_dw3=opt.get('n_dw3', None),
        dw_pattern=opt.get('dw_pattern', None),
        dwconv_type=opt.get('dwconv_type', 'default'),
        dw_dilation=opt.get('dw_dilation', 1),
        group_pw=opt.get('group_pw', 1),
        use_low=opt.get('use_low', False),
        low_rank=opt.get('low_rank', None) if opt.get('use_low', False) else None,
    )


def center_crop(img_np, size):
    """img_np: [H, W] or [H, W, C].  Returns [size, size, ...] crop."""
    h, w = img_np.shape[:2]
    top  = max((h - size) // 2, 0)
    left = max((w - size) // 2, 0)
    return img_np[top:top + size, left:left + size]


def load_images(folder, n_images, crop, n_channels=1):
    paths = sorted(util.get_image_paths(folder))[:n_images]
    imgs = []
    for p in paths:
        img = util.imread_uint(p, n_channels=n_channels)   # uint8 [H,W,C]
        img = center_crop(img, crop)
        img = util.uint2single(img)                         # float32 [0,1]
        t   = util.single2tensor4(img)                      # [1,C,H,W]
        imgs.append(t)
    return imgs


# ------------------------------------------------------------------ #
#  core diagnostic                                                     #
# ------------------------------------------------------------------ #

def run_diagnosis(model, images, noise_level, device):
    """
    Returns three arrays of length n_blocks:
      fwd_mags   – RMS(z_k), forward hidden-state magnitude per block
      grad_mags  – RMS(∂L/∂z_k), backward gradient magnitude per block
      sims       – cos(z_k, z_{k+1}), adjacent-block cosine similarity
                   (length n_blocks-1)
    All averaged over the provided images.
    """
    model.eval()
    n_blocks = len(model.body)

    all_fwd  = []
    all_grad = []
    all_sim  = []

    for clean in images:
        clean = clean.to(device)
        noisy = clean + torch.randn_like(clean) * (noise_level / 255.0)

        block_outs = []
        fwd_mags   = []
        grad_mags  = [None] * n_blocks

        # --- forward hook: capture block outputs and retain their grads ---
        def make_fwd_hook(idx):
            def hook(module, inp, out):
                out.retain_grad()
                block_outs.append(out)
                fwd_mags.append(out.detach().pow(2).mean().sqrt().item())
            return hook

        # --- backward hook: capture ∂L/∂(block output) ---
        def make_bwd_hook(idx):
            def hook(module, grad_in, grad_out):
                g = grad_out[0]
                if g is not None:
                    grad_mags[idx] = g.detach().pow(2).mean().sqrt().item()
            return hook

        fwd_handles = []
        bwd_handles = []
        for i, blk in enumerate(model.body):
            fwd_handles.append(blk.register_forward_hook(make_fwd_hook(i)))
            bwd_handles.append(blk.register_full_backward_hook(make_bwd_hook(i)))

        # forward + backward
        pred = model(noisy)
        loss = F.mse_loss(pred, clean)
        loss.backward()

        # adjacent-block cosine similarities
        sims = []
        for i in range(n_blocks - 1):
            z1 = block_outs[i].detach()
            z2 = block_outs[i + 1].detach()
            C  = z1.shape[1]
            # per-pixel cosine similarity along channel dim, then average
            z1f = z1.permute(0, 2, 3, 1).reshape(-1, C)
            z2f = z2.permute(0, 2, 3, 1).reshape(-1, C)
            sims.append(F.cosine_similarity(z1f, z2f, dim=1).mean().item())

        all_fwd.append(fwd_mags)
        all_grad.append([g if g is not None else float('nan') for g in grad_mags])
        all_sim.append(sims)

        # clean up
        for h in fwd_handles + bwd_handles:
            h.remove()
        model.zero_grad()

    return (np.nanmean(all_fwd,  axis=0),
            np.nanmean(all_grad, axis=0),
            np.nanmean(all_sim,  axis=0))


# ------------------------------------------------------------------ #
#  plotting                                                            #
# ------------------------------------------------------------------ #

def plot_and_save(fwd, grad, sim, model_tag, save_dir):
    n_blocks = len(fwd)
    x        = np.arange(1, n_blocks + 1)
    x_sim    = np.arange(1, len(sim) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f'NAFNet DAR Diagnosis — {model_tag}', fontsize=13)

    # 1) Forward magnitude
    ax = axes[0]
    ax.plot(x, fwd, color='#1f77b4', linewidth=1.8)
    ax.set_xlabel('Block index')
    ax.set_ylabel('RMS magnitude')
    ax.set_title('Forward Magnitude  RMS($z_k$)')
    ax.grid(True, alpha=0.3)

    # 2) Gradient magnitude
    ax = axes[1]
    ax.plot(x, grad, color='#ff7f0e', linewidth=1.8)
    ax.set_xlabel('Block index')
    ax.set_ylabel('Gradient RMS')
    ax.set_title('Gradient Magnitude  RMS($\\partial\\mathcal{L}/\\partial z_k$)')
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.grid(True, alpha=0.3)

    # 3) Block similarity
    ax = axes[2]
    ax.plot(x_sim, sim, color='#2ca02c', linewidth=1.8)
    ax.set_xlabel('Adjacent block index $k$')
    ax.set_ylabel('Cosine similarity')
    ax.set_title('Block Similarity  cos($z_k$, $z_{k+1}$)')
    ax.set_ylim([max(0, sim.min() - 0.05), 1.0])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'{model_tag}_dar_diagnosis.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[Saved] {save_path}')
    return save_path


def print_summary(fwd, grad, sim):
    print('\n========== Diagnosis Summary ==========')
    print(f'  Forward magnitude:')
    print(f'    block-1  = {fwd[0]:.4f}')
    print(f'    block-{len(fwd):2d} = {fwd[-1]:.4f}')
    if fwd[0] > 0:
        print(f'    inflation ratio = {fwd[-1]/fwd[0]:.1f}×')

    print(f'  Gradient magnitude:')
    n5 = min(5, len(grad))
    print(f'    first {n5} blocks mean = {np.nanmean(grad[:n5]):.3e}')
    print(f'    last  {n5} blocks mean = {np.nanmean(grad[-n5:]):.3e}')
    ratio = np.nanmean(grad[:n5]) / (np.nanmean(grad[-n5:]) + 1e-30)
    print(f'    decay ratio (early/late) = {ratio:.1f}×')

    print(f'  Block similarity:')
    print(f'    mean = {np.nanmean(sim):.4f}')
    print(f'    min  = {np.nanmin(sim):.4f}')
    print(f'    max  = {np.nanmax(sim):.4f}')
    print('=======================================\n')


# ------------------------------------------------------------------ #
#  main                                                                #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt',         type=str, default='options/test_nafnet.json')
    parser.add_argument('--n_images',    type=int, default=8,
                        help='number of test images to average over')
    parser.add_argument('--crop',        type=int, default=256,
                        help='center-crop size (use smaller values to save memory)')
    parser.add_argument('--save_dir',    type=str, default='results/dar_diagnosis')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    opt = parse_json_with_comments(args.opt)
    model = build_model(opt)

    ckpt = torch.load(opt['model_path'], map_location='cpu')
    if isinstance(ckpt, dict) and 'params' in ckpt:
        ckpt = ckpt['params']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    model.load_state_dict(ckpt, strict=True)
    model = model.to(device)
    print(f'Loaded: {opt["model_path"]}')
    print(f'Blocks: {len(model.body)}  (mode={opt["mode"]}, nb_s={opt["nb_s"]}, nb_c={opt["nb_c"]})')

    testset = os.path.join(opt.get('testsets', 'testsets'), opt.get('testset_name', 'bsd68'))
    if not os.path.isdir(testset):
        testset = os.path.join('testsets', 'bsd68')
    print(f'Test set: {testset}')

    images = load_images(testset, args.n_images, args.crop, n_channels=1)
    print(f'Loaded {len(images)} images  (crop={args.crop}×{args.crop})')

    noise_level = opt.get('noise_level_img', 50)
    print(f'Noise level: σ={noise_level}')

    fwd, grad, sim = run_diagnosis(model, images, noise_level, device)

    model_tag = opt.get('model_name', 'nafnet')
    plot_and_save(fwd, grad, sim, model_tag, args.save_dir)
    print_summary(fwd, grad, sim)

    np.savez(os.path.join(args.save_dir, f'{model_tag}_stats.npz'),
             fwd=fwd, grad=grad, sim=sim)
    print(f'[Saved] raw stats → {args.save_dir}/{model_tag}_stats.npz')


if __name__ == '__main__':
    main()
