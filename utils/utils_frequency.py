import csv
import json
import os

import numpy as np


def load_image_gray(path):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError('PIL is required for frequency analysis image loading.') from exc

    image = Image.open(path).convert('L')
    return np.asarray(image, dtype=np.float32) / 255.0


def fft_magnitude_spectrum(image, log_scale=True, eps=1e-8):
    fft = np.fft.fft2(image)
    fft_shift = np.fft.fftshift(fft)
    power = np.abs(fft_shift) ** 2
    if log_scale:
        return np.log(power + eps)
    return power


def radial_power_spectrum(image, eps=1e-8):
    # Compute the centered power spectrum, then average pixels with the same
    # integer radius from the frequency center to get a 1D radial profile.
    fft = np.fft.fft2(image)
    fft_shift = np.fft.fftshift(fft)
    power = np.abs(fft_shift) ** 2 + eps

    h, w = power.shape
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    yy, xx = np.indices((h, w))
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rr_int = np.rint(rr).astype(np.int32)

    max_radius = rr_int.max()
    radial_sum = np.bincount(rr_int.ravel(), weights=power.ravel(), minlength=max_radius + 1)
    radial_count = np.bincount(rr_int.ravel(), minlength=max_radius + 1)
    radial_mean = radial_sum / np.maximum(radial_count, 1)
    radii = np.arange(radial_mean.shape[0], dtype=np.int32)
    return radii, radial_mean.astype(np.float64)


def align_power_spectra(power_dict):
    max_len = max(len(power) for power in power_dict.values())
    aligned = {}
    for key, power in power_dict.items():
        padded = np.full(max_len, np.nan, dtype=np.float64)
        padded[:len(power)] = power
        aligned[key] = padded
    radii = np.arange(max_len, dtype=np.int32)
    return radii, aligned


def nanmean_stack(arrays):
    stacked = np.stack(arrays, axis=0)
    return np.nanmean(stacked, axis=0)


def trim_spectra_to_common_length(arrays):
    lengths = [len(arr) for arr in arrays]
    if not lengths:
        raise ValueError('No spectra provided for trimming.')
    target_length = min(lengths)
    trimmed = [arr[:target_length] for arr in arrays]
    return trimmed, lengths, target_length


def save_json(path, payload):
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)


def save_average_csv(path, radii, gt_power, model_a_power, model_b_power):
    with open(path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['radius', 'gt_power', 'model_a_power', 'model_b_power', 'image_name'])
        for idx, radius in enumerate(radii):
            writer.writerow([int(radius), float(gt_power[idx]), float(model_a_power[idx]), float(model_b_power[idx]), 'average'])


def save_per_image_csv(path, rows):
    with open(path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['image_name', 'radius', 'gt_power', 'model_a_power', 'model_b_power'])
        for row in rows:
            writer.writerow(row)


def plot_average_spectra(save_path, radii, gt_power, model_a_power, model_b_power, title):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    plt.plot(radii[1:], gt_power[1:], label='GT', linewidth=2)
    plt.plot(radii[1:], model_a_power[1:], label='Model A', linewidth=2)
    plt.plot(radii[1:], model_b_power[1:], label='Model B', linewidth=2)
    plt.yscale('log')
    plt.xlabel('frequency radius')
    plt.ylabel('energy / power')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
