import argparse
import csv
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import torch

from KAIR.main_cka import (
    BODY_BLOCK_PATTERN,
    build_model_from_test_opt,
    cleanup_feature_collectors,
    infer_model_path,
    register_feature_collectors,
)
from main_test_nafnet import load_json_with_comments
from utils import utils_image as util


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default='options/test_nafnet.json', help='Path to test_nafnet.json.')
    parser.add_argument('--model_path', type=str, default=None, help='Optional checkpoint override.')
    parser.add_argument('--output_dir', type=str, default=None, help='Optional output directory override.')
    parser.add_argument('--max_images', type=int, default=None, help='Optional cap on number of test images.')
    parser.add_argument('--device', type=str, default=None, help='Optional device override, e.g. cpu or cuda.')
    return parser.parse_args()


def infer_output_dir(opt, model_path, override_dir=None):
    if override_dir is not None:
        return override_dir
    result_name = opt['testset_name'] + '_' + opt['model_name']
    ckpt_name = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join(opt.get('results', 'results'), result_name, f'layer_delta_{ckpt_name}')


def center_crop_pair(tensor_a, tensor_b):
    min_h = min(tensor_a.shape[-2], tensor_b.shape[-2])
    min_w = min(tensor_a.shape[-1], tensor_b.shape[-1])

    def crop(tensor):
        _, h, w = tensor.shape
        start_h = max((h - min_h) // 2, 0)
        start_w = max((w - min_w) // 2, 0)
        return tensor[:, start_h:start_h + min_h, start_w:start_w + min_w]

    return crop(tensor_a), crop(tensor_b)


def compute_relative_delta(feature_a, feature_b):
    feature_a, feature_b = center_crop_pair(feature_a.float(), feature_b.float())
    diff = feature_b - feature_a
    diff_norm = torch.norm(diff.reshape(-1), p=2)
    base_norm = torch.norm(feature_a.reshape(-1), p=2)
    return float((diff_norm / (base_norm + 1e-8)).item())


def save_delta_csv(path, transitions, delta_values):
    with open(path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['transition', 'delta_value'])
        for transition, value in zip(transitions, delta_values):
            writer.writerow([transition, float(value)])


def save_delta_plot(path, transitions, delta_values, title):
    plt.figure(figsize=(12, 5), dpi=220)
    x = np.arange(len(delta_values))
    plt.plot(x, delta_values, marker='o', linewidth=2.0, color='#1f77b4')
    plt.xticks(x, transitions, rotation=45, ha='right')
    plt.xlabel('layer transition')
    plt.ylabel('delta value')
    plt.title(title)
    plt.grid(True, axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close()


def main():
    args = parse_args()
    opt = load_json_with_comments(args.opt)

    model, n_channels = build_model_from_test_opt(opt)
    model_path = infer_model_path(opt, args.model_path)
    device = torch.device(args.device if args.device is not None else ('cuda' if torch.cuda.is_available() else 'cpu'))

    model.load_state_dict(torch.load(model_path, map_location='cpu'), strict=True)
    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    feature_store = {}
    layer_names = []
    for name, _ in model.named_modules():
        if BODY_BLOCK_PATTERN.match(name):
            feature_store[name] = []
            layer_names.append(name)

    handles, restore_items = register_feature_collectors(model, opt.get('net_type', 'nafnet'), feature_store)

    l_path = os.path.join(opt['testsets'], opt['testset_name'])
    image_paths = util.get_image_paths(l_path)
    if args.max_images is not None:
        image_paths = image_paths[:args.max_images]

    print(f'Model: {opt.get("model_name")}')
    print(f'Checkpoint: {model_path}')
    print(f'Testset: {opt.get("testset_name")}')
    print(f'Samples: {len(image_paths)}')
    print(f'Extracted layers: {len(layer_names)}')

    try:
        with torch.no_grad():
            for image_path in image_paths:
                img_l = util.imread_uint(image_path, n_channels=n_channels)
                img_l = util.uint2single(img_l)
                if opt.get('need_degradation', True):
                    np.random.seed(seed=0)
                    img_l += np.random.normal(0, opt.get('noise_level_img', 25) / 255.0, img_l.shape)
                img_l = util.single2tensor4(img_l).to(device)
                _ = model(img_l)
    finally:
        cleanup_feature_collectors(handles, restore_items)

    transitions = [f'{i}->{i+1}' for i in range(len(layer_names) - 1)]
    delta_lists = [[] for _ in transitions]

    for sample_idx in range(len(image_paths)):
        for layer_idx in range(len(layer_names) - 1):
            feat_a = feature_store[layer_names[layer_idx]][sample_idx]
            feat_b = feature_store[layer_names[layer_idx + 1]][sample_idx]
            delta_lists[layer_idx].append(compute_relative_delta(feat_a, feat_b))

    delta_array = np.array([np.mean(values) for values in delta_lists], dtype=np.float32)

    output_dir = infer_output_dir(opt, model_path, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    delta_npy_path = os.path.join(output_dir, 'layer_delta.npy')
    delta_csv_path = os.path.join(output_dir, 'layer_delta.csv')
    delta_png_path = os.path.join(output_dir, 'layer_delta.png')

    np.save(delta_npy_path, delta_array)
    save_delta_csv(delta_csv_path, transitions, delta_array)
    save_delta_plot(
        delta_png_path,
        transitions,
        delta_array,
        title=f'Layer Delta | {opt.get("model_name")} | {os.path.basename(model_path)} | {opt.get("testset_name")}'
    )

    print(f'Delta array shape: {delta_array.shape}')
    print(f'Saved layer delta npy: {delta_npy_path}')
    print(f'Saved layer delta csv: {delta_csv_path}')
    print(f'Saved layer delta plot: {delta_png_path}')


if __name__ == '__main__':
    main()
