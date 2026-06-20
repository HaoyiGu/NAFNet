import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description='Create an AWGN noise demo from one clean image.')
    parser.add_argument('--input', type=str, required=True, help='Path to the clean input image.')
    parser.add_argument('--sigma', type=float, default=50.0, help='AWGN sigma in 0-255 intensity space.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for AWGN generation.')
    parser.add_argument('--mode', choices=['gray', 'rgb'], default='gray', help='Image mode used for the demo.')
    parser.add_argument('--out_dir', type=str, default='figures/awgn_demo', help='Directory to save outputs.')
    parser.add_argument('--out_name', type=str, default=None, help='Base output filename. Defaults to input stem.')
    parser.add_argument('--dpi', type=int, default=300, help='Output dpi for the combined figure.')
    return parser.parse_args()


def read_image(path, mode):
    image = Image.open(path)
    if mode == 'gray':
        image = image.convert('L')
    else:
        image = image.convert('RGB')
    return np.asarray(image, dtype=np.float32) / 255.0


def add_awgn(clean, sigma, rng):
    noise_std = sigma / 255.0
    noise = rng.normal(loc=0.0, scale=noise_std, size=clean.shape).astype(np.float32)
    noisy = np.clip(clean + noise, 0.0, 1.0)
    return noisy, noise


def make_noise_image(noise, sigma):
    noise_std = sigma / 255.0
    return np.clip(0.5 + noise / (2.0 * noise_std), 0.0, 1.0)


def save_image(array, path):
    array_uint8 = np.round(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(array_uint8).save(path)


def _style_axis(ax, image, title):
    if image.ndim == 2:
        ax.imshow(image, cmap='gray', vmin=0.0, vmax=1.0, aspect='equal')
    else:
        ax.imshow(image, vmin=0.0, vmax=1.0, aspect='equal')
    ax.set_title(title, fontsize=10, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_figure(clean, noisy, noise_image, out_png, out_pdf, dpi):
    sample_h, sample_w = clean.shape[:2]
    fig_w = 3 * sample_w / 100.0
    fig_h = sample_h / 100.0
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(fig_w, fig_h),
        facecolor='white',
        constrained_layout=False,
    )

    _style_axis(axes[0], clean, 'Clean')
    _style_axis(axes[1], noise_image, 'Noise')
    _style_axis(axes[2], noisy, 'Noisy')

    fig.subplots_adjust(left=0.0, right=1.0, top=0.92, bottom=0.0, wspace=0.0, hspace=0.0)
    fig.savefig(out_png, dpi=dpi, bbox_inches='tight', pad_inches=0, facecolor='white')
    fig.savefig(out_pdf, dpi=dpi, bbox_inches='tight', pad_inches=0, facecolor='white')
    plt.close(fig)


def main():
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f'input image does not exist: {input_path}')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or input_path.stem

    rng = np.random.default_rng(args.seed)
    clean = read_image(input_path, args.mode)
    noisy, noise = add_awgn(clean, args.sigma, rng)
    noise_image = make_noise_image(noise, args.sigma)

    clean_path = out_dir / f'{out_name}_clean.png'
    noisy_path = out_dir / f'{out_name}_noisy_sigma{args.sigma:g}.png'
    noise_path = out_dir / f'{out_name}_noise_sigma{args.sigma:g}.png'
    figure_png = out_dir / f'{out_name}_awgn_demo_sigma{args.sigma:g}.png'
    figure_pdf = out_dir / f'{out_name}_awgn_demo_sigma{args.sigma:g}.pdf'

    save_image(clean, clean_path)
    save_image(noisy, noisy_path)
    save_image(noise_image, noise_path)
    make_figure(clean, noisy, noise_image, figure_png, figure_pdf, args.dpi)

    print(f'Saved clean image: {clean_path}')
    print(f'Saved noisy image: {noisy_path}')
    print(f'Saved noise image: {noise_path}')
    print(f'Saved figure PNG: {figure_png}')
    print(f'Saved figure PDF: {figure_pdf}')


if __name__ == '__main__':
    main()
