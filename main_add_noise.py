import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description='Create a clean-to-noisy AWGN row from one input image.')
    parser.add_argument('--input', type=str, required=True, help='Path to the clean input image.')
    parser.add_argument(
        '--out',
        type=str,
        default=None,
        help='Output image path. Defaults to figures/<input_stem>_awgn_row.png.',
    )
    parser.add_argument('--mode', choices=['gray', 'rgb'], default='gray', help='Image mode for noise generation.')
    parser.add_argument('--sigmas', type=float, nargs='+', default=[15.0, 25.0, 50.0], help='AWGN sigmas.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for AWGN generation.')
    parser.add_argument('--gap', type=int, default=0, help='White gap width between images.')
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
    return np.clip(clean + noise, 0.0, 1.0)


def to_image(array):
    array = np.round(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(array)


def make_row(images, gap):
    width = sum(image.width for image in images) + gap * (len(images) - 1)
    height = max(image.height for image in images)
    mode = images[0].mode
    fill = 255 if mode == 'L' else (255, 255, 255)
    row = Image.new(mode, (width, height), fill)

    x = 0
    for image in images:
        y = (height - image.height) // 2
        row.paste(image, (x, y))
        x += image.width + gap
    return row


def main():
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f'Input image does not exist: {input_path}')

    clean = read_image(input_path, args.mode)
    rng = np.random.default_rng(args.seed)

    images = [to_image(clean)]
    for sigma in args.sigmas:
        images.append(to_image(add_awgn(clean, sigma, rng)))

    if args.out is None:
        out_path = Path('figures') / f'{input_path.stem}_awgn_row.png'
    else:
        out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    make_row(images, args.gap).save(out_path)
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    main()
