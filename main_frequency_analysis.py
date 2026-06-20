import argparse
import os
import subprocess
import sys
from datetime import datetime

import numpy as np

from utils import utils_frequency


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_dir', type=str, default=None, help='Ground-truth image directory. Defaults to testsets/<testset_name>.')
    parser.add_argument('--testset_name', type=str, default='set12', help='Test dataset name when gt_dir is not provided.')
    parser.add_argument('--testsets', type=str, default='testsets', help='Root folder of test datasets.')
    parser.add_argument('--model_a_results_dir', type=str, default=None, help='Result directory for model A outputs.')
    parser.add_argument('--model_b_results_dir', type=str, default=None, help='Result directory for model B outputs.')
    parser.add_argument('--image_list', type=str, nargs='*', default=None, help='Optional explicit image names to analyze.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save frequency analysis outputs.')
    parser.add_argument('--log_spectrum', action='store_true', help='Also save average log magnitude spectra.')
    parser.add_argument('--model_a_test_opt', type=str, default=None, help='Optional test JSON for model A; used to generate results if model_a_results_dir is missing.')
    parser.add_argument('--model_b_test_opt', type=str, default=None, help='Optional test JSON for model B; used to generate results if model_b_results_dir is missing.')
    parser.add_argument('--python_exec', type=str, default=sys.executable, help='Python executable used when invoking main_test_nafnet.py.')
    parser.add_argument('--spectrum_align', type=str, default='trim', choices=['trim'], help='How to align per-image radial spectra before dataset averaging.')
    return parser.parse_args()


def infer_gt_dir(args):
    if args.gt_dir is not None:
        return args.gt_dir
    return os.path.join(args.testsets, args.testset_name)


def load_test_opt(json_path):
    import json

    json_str = ''
    with open(json_path, 'r') as f:
        for line in f:
            json_str += line.split('//')[0] + '\n'
    return json.loads(json_str)


def infer_results_dir_from_opt(opt):
    result_name = opt['testset_name'] + '_' + opt['model_name']
    return os.path.join(opt.get('results', 'results'), result_name)


def ensure_results_dir(results_dir, test_opt_path, python_exec):
    if results_dir is not None and os.path.isdir(results_dir):
        return results_dir
    if test_opt_path is None:
        raise ValueError('Missing results directory and no test opt was provided to generate outputs.')

    opt = load_test_opt(test_opt_path)
    generated_dir = infer_results_dir_from_opt(opt)
    if os.path.isdir(generated_dir):
        return generated_dir

    cmd = [python_exec, 'main_test_nafnet.py', '--opt', test_opt_path]
    subprocess.run(cmd, check=True, cwd=os.path.dirname(__file__))
    return generated_dir


def get_image_paths(root):
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for filename in sorted(filenames):
            if filename.lower().endswith(valid_exts):
                paths.append(os.path.join(dirpath, filename))
    if not paths:
        raise RuntimeError(f'No image files found in: {root}')
    return sorted(paths)


def build_image_triplets(gt_dir, model_a_dir, model_b_dir, image_list=None):
    gt_paths = get_image_paths(gt_dir)
    gt_map = {os.path.basename(path): path for path in gt_paths}
    model_a_paths = get_image_paths(model_a_dir)
    model_a_map = {os.path.basename(path): path for path in model_a_paths}
    model_b_paths = get_image_paths(model_b_dir)
    model_b_map = {os.path.basename(path): path for path in model_b_paths}

    names = image_list if image_list else sorted(set(gt_map.keys()) & set(model_a_map.keys()) & set(model_b_map.keys()))
    triplets = []
    for name in names:
        if name not in gt_map or name not in model_a_map or name not in model_b_map:
            continue
        triplets.append((name, gt_map[name], model_a_map[name], model_b_map[name]))
    if not triplets:
        raise RuntimeError('No matched image triplets found for frequency analysis.')
    return triplets


def save_average_spectrum_images(output_dir, gt_avg_spectrum, model_a_avg_spectrum, model_b_avg_spectrum):
    import matplotlib.pyplot as plt

    for name, spectrum in [
        ('gt_average_log_spectrum.png', gt_avg_spectrum),
        ('model_a_average_log_spectrum.png', model_a_avg_spectrum),
        ('model_b_average_log_spectrum.png', model_b_avg_spectrum),
    ]:
        plt.figure(figsize=(5, 5))
        plt.imshow(spectrum, cmap='magma')
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, name), dpi=200)
        plt.close()


def main():
    args = parse_args()
    utils_frequency.ensure_dir(args.output_dir)

    gt_dir = infer_gt_dir(args)
    model_a_results_dir = ensure_results_dir(args.model_a_results_dir, args.model_a_test_opt, args.python_exec)
    model_b_results_dir = ensure_results_dir(args.model_b_results_dir, args.model_b_test_opt, args.python_exec)
    triplets = build_image_triplets(gt_dir, model_a_results_dir, model_b_results_dir, args.image_list)

    per_image_payload = []
    per_image_csv_rows = []
    gt_aligned = []
    model_a_aligned = []
    model_b_aligned = []
    gt_spectra = []
    model_a_spectra = []
    model_b_spectra = []

    for image_name, gt_path, model_a_path, model_b_path in triplets:
        gt_image = utils_frequency.load_image_gray(gt_path)
        model_a_image = utils_frequency.load_image_gray(model_a_path)
        model_b_image = utils_frequency.load_image_gray(model_b_path)

        _, gt_power = utils_frequency.radial_power_spectrum(gt_image)
        _, model_a_power = utils_frequency.radial_power_spectrum(model_a_image)
        _, model_b_power = utils_frequency.radial_power_spectrum(model_b_image)

        radii, aligned = utils_frequency.align_power_spectra({
            'gt': gt_power,
            'model_a': model_a_power,
            'model_b': model_b_power,
        })
        gt_aligned.append(aligned['gt'])
        model_a_aligned.append(aligned['model_a'])
        model_b_aligned.append(aligned['model_b'])

        for idx, radius in enumerate(radii):
            per_image_csv_rows.append([
                image_name,
                int(radius),
                float(aligned['gt'][idx]) if not np.isnan(aligned['gt'][idx]) else '',
                float(aligned['model_a'][idx]) if not np.isnan(aligned['model_a'][idx]) else '',
                float(aligned['model_b'][idx]) if not np.isnan(aligned['model_b'][idx]) else '',
            ])

        per_image_payload.append({
            'image_name': image_name,
            'radii': radii.tolist(),
            'gt_power': aligned['gt'].tolist(),
            'model_a_power': aligned['model_a'].tolist(),
            'model_b_power': aligned['model_b'].tolist(),
        })

        if args.log_spectrum:
            gt_spectra.append(utils_frequency.fft_magnitude_spectrum(gt_image))
            model_a_spectra.append(utils_frequency.fft_magnitude_spectrum(model_a_image))
            model_b_spectra.append(utils_frequency.fft_magnitude_spectrum(model_b_image))

    gt_aligned, gt_lengths, target_length = utils_frequency.trim_spectra_to_common_length(gt_aligned)
    model_a_aligned, model_a_lengths, model_a_target_length = utils_frequency.trim_spectra_to_common_length(model_a_aligned)
    model_b_aligned, model_b_lengths, model_b_target_length = utils_frequency.trim_spectra_to_common_length(model_b_aligned)

    target_length = min(target_length, model_a_target_length, model_b_target_length)
    gt_aligned = [arr[:target_length] for arr in gt_aligned]
    model_a_aligned = [arr[:target_length] for arr in model_a_aligned]
    model_b_aligned = [arr[:target_length] for arr in model_b_aligned]

    print(f'Radial spectrum align mode: {args.spectrum_align}')
    print(f'GT spectrum lengths: {gt_lengths}')
    print(f'Model A spectrum lengths: {model_a_lengths}')
    print(f'Model B spectrum lengths: {model_b_lengths}')
    print(f'Unified spectrum length: {target_length}')

    radii = list(range(target_length))
    gt_avg = utils_frequency.nanmean_stack(gt_aligned)
    model_a_avg = utils_frequency.nanmean_stack(model_a_aligned)
    model_b_avg = utils_frequency.nanmean_stack(model_b_aligned)

    timestamp = datetime.now().isoformat(timespec='seconds')
    json_payload = {
        'meta': {
            'timestamp': timestamp,
            'gt_dir': gt_dir,
            'model_a_results_dir': model_a_results_dir,
            'model_b_results_dir': model_b_results_dir,
            'num_images': len(per_image_payload),
            'spectrum_align': args.spectrum_align,
            'gt_spectrum_lengths': gt_lengths,
            'model_a_spectrum_lengths': model_a_lengths,
            'model_b_spectrum_lengths': model_b_lengths,
            'unified_spectrum_length': target_length,
        },
        'per_image': per_image_payload,
        'average': {
            'radii': radii,
            'gt_power': gt_avg.tolist(),
            'model_a_power': model_a_avg.tolist(),
            'model_b_power': model_b_avg.tolist(),
        },
    }

    json_path = os.path.join(args.output_dir, 'frequency_analysis.json')
    avg_csv_path = os.path.join(args.output_dir, 'frequency_average.csv')
    per_image_csv_path = os.path.join(args.output_dir, 'frequency_per_image.csv')
    plot_path = os.path.join(args.output_dir, 'radial_power_spectrum.png')

    utils_frequency.save_json(json_path, json_payload)
    utils_frequency.save_average_csv(avg_csv_path, radii, gt_avg, model_a_avg, model_b_avg)
    utils_frequency.save_per_image_csv(per_image_csv_path, per_image_csv_rows)
    utils_frequency.plot_average_spectra(plot_path, radii, gt_avg, model_a_avg, model_b_avg, title='Average Radial Power Spectrum')

    if args.log_spectrum and gt_spectra:
        save_average_spectrum_images(
            args.output_dir,
            utils_frequency.nanmean_stack(gt_spectra),
            utils_frequency.nanmean_stack(model_a_spectra),
            utils_frequency.nanmean_stack(model_b_spectra),
        )

    print(f'Saved frequency analysis json: {json_path}')
    print(f'Saved frequency average csv: {avg_csv_path}')
    print(f'Saved frequency per-image csv: {per_image_csv_path}')
    print(f'Saved radial power plot: {plot_path}')


if __name__ == '__main__':
    main()
