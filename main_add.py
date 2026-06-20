import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description='Add AWGN to one image and save the noisy result.')
    parser.add_argument('--input', type=str, required=True, help='Path to the clean input image.')
    parser.add_argument(
        '--out',
        type=str,
        default=None,
        help='Output path. Defaults to figures/<input_stem>_noisy_sigma<sigma>.png.',
    )
    parser.add_argument('--sigma', type=float, default=50.0, help='AWGN sigma in 0-255 intensity space.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for AWGN generation.')
    parser.add_argument('--mode', choices=['gray', 'rgb'], default='gray', help='Image mode used for noise generation.')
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
    return noisy


def save_image(array, path):
    array = np.round(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(array).save(path)


def main():
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f'Input image does not exist: {input_path}')

    out_path = Path(args.out) if args.out else Path('figures') / f'{input_path.stem}_noisy_sigma{args.sigma:g}.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    clean = read_image(input_path, args.mode)
    noisy = add_awgn(clean, args.sigma, rng)
    save_image(noisy, out_path)

    print(f'Saved: {out_path}')


if __name__ == '__main__':
    main()
