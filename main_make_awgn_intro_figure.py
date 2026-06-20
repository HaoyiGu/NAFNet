import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


VALID_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def parse_args():
    parser = argparse.ArgumentParser(description='Create an AWGN denoising intro figure from Set12.')
    parser.add_argument('--dataroot', type=str, default='testsets/set12', help='Directory containing clean images.')
    parser.add_argument('--sigma', type=float, default=50.0, help='AWGN sigma in 0-255 intensity space.')
    parser.add_argument('--num_images', type=int, default=5, help='Number of images to visualize.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for AWGN generation.')
    parser.add_argument('--out_dir', type=str, default='figures', help='Directory to save the output figure.')
    parser.add_argument('--out_name', type=str, default='awgn_set12_intro', help='Base filename without extension.')
    parser.add_argument('--dpi', type=int, default=300, help='Output dpi.')
    return parser.parse_args()


def list_images(dataroot):
    root = Path(dataroot)
    if not root.exists():
        raise FileNotFoundError(f'dataroot does not exist: {root}')
    if not root.is_dir():
        raise NotADirectoryError(f'dataroot is not a directory: {root}')

    image_paths = sorted(
        [path for path in root.iterdir() if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS],
        key=lambda p: p.name,
    )
    if not image_paths:
        raise FileNotFoundError(f'No image found in {root}. Supported extensions: {sorted(VALID_EXTENSIONS)}')
    return image_paths


def read_gray_image(path):
    image = Image.open(path).convert('L')
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array


def add_awgn(clean, sigma, rng):
    noise_std = sigma / 255.0
    noise = rng.normal(loc=0.0, scale=noise_std, size=clean.shape).astype(np.float32)
    noisy = np.clip(clean + noise, 0.0, 1.0)
    return noisy


def _style_axis(ax, image):
    ax.imshow(image, cmap='gray', vmin=0.0, vmax=1.0, aspect='equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_figure(clean_images, noisy_images, names, sigma, out_png, out_pdf, dpi):
    num_images = len(clean_images)
    sample_h, sample_w = clean_images[0].shape
    fig_w = num_images * sample_w / 100.0
    fig_h = 2 * sample_h / 100.0
    fig, axes = plt.subplots(
        2,
        num_images,
        figsize=(fig_w, fig_h),
        facecolor='white',
        constrained_layout=False,
    )

    if num_images == 1:
        axes = np.array(axes).reshape(2, 1)

    for idx in range(num_images):
        _style_axis(axes[0, idx], noisy_images[idx])
        _style_axis(axes[1, idx], clean_images[idx])

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0, wspace=0.0, hspace=0.0)

    fig.savefig(out_png, dpi=dpi, bbox_inches='tight', pad_inches=0, facecolor='white')
    fig.savefig(out_pdf, dpi=dpi, bbox_inches='tight', pad_inches=0, facecolor='white')
    plt.close(fig)


def main():
    args = parse_args()

    image_paths = list_images(args.dataroot)
    selected_paths = image_paths[: max(1, args.num_images)]

    rng = np.random.default_rng(args.seed)
    clean_images = []
    noisy_images = []
    names = []

    for path in selected_paths:
        clean = read_gray_image(path)
        noisy = add_awgn(clean, args.sigma, rng)
        clean_images.append(clean)
        noisy_images.append(noisy)
        names.append(path.stem)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f'{args.out_name}.png'
    out_pdf = out_dir / f'{args.out_name}.pdf'

    make_figure(clean_images, noisy_images, names, args.sigma, out_png, out_pdf, args.dpi)

    print(f'Saved PNG: {out_png}')
    print(f'Saved PDF: {out_pdf}')


if __name__ == '__main__':
    main()
