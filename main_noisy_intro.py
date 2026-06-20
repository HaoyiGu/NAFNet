import argparse
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_IMAGES = [
    'testsets/real_faces/face_13.png',
    'testsets/set5/butterfly.bmp',
    'testsets/set12/09.png',
    'testsets/urban100/img014.png',
    'testsets/bsd68/test044.png',
]


def parse_args():
    parser = argparse.ArgumentParser(description='Create a grayscale AWGN intro row from selected test images.')
    parser.add_argument(
        '--inputs',
        nargs='+',
        default=DEFAULT_IMAGES,
        help='Input image paths. Defaults to one image from each selected KAIR testset.',
    )
    parser.add_argument('--sigma', type=float, default=25.0, help='AWGN sigma in 0-255 intensity space.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for AWGN generation.')
    parser.add_argument('--size', type=int, default=256, help='Output square tile size.')
    parser.add_argument('--gap', type=int, default=8, help='White gap width between tiles.')
    parser.add_argument(
        '--out',
        type=str,
        default='figures/testsets_gray_awgn_sigma50_row.png',
        help='Output path for the combined PNG.',
    )
    return parser.parse_args()


def center_crop_square(image):
    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def read_gray(path, size):
    image = Image.open(path).convert('L')
    image = center_crop_square(image)
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    return image


def add_awgn(clean, sigma, rng):
    clean = np.asarray(clean, dtype=np.float32) / 255.0
    noise_std = sigma / 255.0
    noise = rng.normal(loc=0.0, scale=noise_std, size=clean.shape).astype(np.float32)
    noisy = np.clip(clean + noise, 0.0, 1.0)
    return Image.fromarray(np.round(noisy * 255.0).astype(np.uint8), mode='L')


def make_row(images, gap):
    height = images[0].height
    width = sum(image.width for image in images) + gap * (len(images) - 1)
    row = Image.new('L', (width, height), 255)
    x = 0
    for image in images:
        row.paste(image, (x, 0))
        x += image.width + gap
    return row


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    noisy_images = []
    for input_path in args.inputs:
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f'Input image does not exist: {path}')
        clean = read_gray(path, args.size)
        noisy_images.append(add_awgn(clean, args.sigma, rng))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    make_row(noisy_images, args.gap).save(out_path)
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    main()
