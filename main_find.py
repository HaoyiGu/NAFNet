import argparse
import re
from pathlib import Path


PATTERN = re.compile(r'iter:\s*([\d,]+),\s*Average PSNR\s*:\s*([\d.]+)dB')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Find the maximum Average PSNR and its iteration from a KAIR train.log file.'
    )
    parser.add_argument(
        '--log_path',
        type=str,
        required=True,
        help='Path to the train.log file.',
    )
    return parser.parse_args()


def find_best_psnr(log_path):
    path = Path(log_path)
    if not path.exists():
        raise FileNotFoundError(f'log file does not exist: {path}')
    if not path.is_file():
        raise ValueError(f'log path is not a file: {path}')

    best_psnr = None
    best_iter = -1
    best_line = None

    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        match = PATTERN.search(line)
        if not match:
            continue

        iteration = int(match.group(1).replace(',', ''))
        psnr = float(match.group(2))

        if best_psnr is None or psnr > best_psnr or (psnr == best_psnr and iteration > best_iter):
            best_psnr = psnr
            best_iter = iteration
            best_line = line

    if best_psnr is None:
        raise ValueError(f'No "Average PSNR" record found in: {path}')

    return best_iter, best_psnr, best_line


def main():
    args = parse_args()
    best_iter, best_psnr, best_line = find_best_psnr(args.log_path)

    print(f'log_path: {args.log_path}')
    print(f'best_iter: {best_iter}')
    print(f'best_average_psnr: {best_psnr:.2f} dB')
    print(f'best_record: {best_line}')


if __name__ == '__main__':
    main()
