import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.select_dataset import define_Dataset
from main_test_nafnet import load_json_with_comments


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('true', '1', 'yes', 'y', 'on'):
        return True
    if value in ('false', '0', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError(f'Invalid boolean value: {value}')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default='options/test_nafnet.json', help='Path to test_nafnet.json.')
    parser.add_argument('--model_path', type=str, default=None, help='Checkpoint path. Overrides model_path in opt.')
    parser.add_argument('--max_images', type=int, default=None, help='Analyze only the first N test images.')
    parser.add_argument('--save_features', type=str2bool, default=False, help='Save per-image layer-change deltas.')
    parser.add_argument('--device', type=str, default='cuda', help='Device, e.g. cuda, cuda:0, or cpu.')
    parser.add_argument('--feature_source', type=str, default='block_output', help='Reserved. Currently only block_output is supported.')
    return parser.parse_args()


def normalize_test_opt(raw_opt):
    if 'netG' not in raw_opt:
        return raw_opt

    net_opt = dict(raw_opt['netG'])
    test_opt = raw_opt.get('datasets', {}).get('test', {})
    model_name = raw_opt.get('task', 'nafnet')

    opt = {
        'model_name': model_name,
        'model_path': raw_opt.get('path', {}).get('pretrained_netG'),
        'net_type': net_opt.get('net_type', 'nafnet'),
        'mode': net_opt.get('mode', 'SC'),
        'nb_s': net_opt.get('nb_s', 20),
        'nb_c': net_opt.get('nb_c', 20),
        'nc': net_opt.get('nc', 64),
        'DW_Expand': net_opt.get('DW_Expand', 2),
        'FFN_Expand': net_opt.get('FFN_Expand', 2),
        'drop_out_rate': net_opt.get('drop_out_rate', 0.0),
        'n_dw3': net_opt.get('n_dw3'),
        'dw_pattern': net_opt.get('dw_pattern'),
        'dwconv_type': net_opt.get('dwconv_type', 'default'),
        'dw_dilation': net_opt.get('dw_dilation', 1),
        'group_pw': net_opt.get('group_pw', 1),
        'use_low': net_opt.get('use_low', False),
        'low_rank': net_opt.get('low_rank'),
        'testset_name': os.path.basename(test_opt.get('dataroot_H', 'set12')),
        'noise_level_img': test_opt.get('sigma_test', test_opt.get('sigma', 25)),
        'testsets': os.path.dirname(test_opt.get('dataroot_H', 'testsets/set12')) or 'testsets',
        'need_degradation': True,
        'results': raw_opt.get('path', {}).get('root', 'results'),
        'in_nc': net_opt.get('in_nc', raw_opt.get('n_channels', 1)),
        'out_nc': net_opt.get('out_nc', raw_opt.get('n_channels', 1)),
    }
    opt['_dataset_test_opt'] = dict(test_opt)
    return opt


def infer_device(device_arg):
    if device_arg.startswith('cuda') and not torch.cuda.is_available():
        print(f'Device {device_arg} requested but CUDA is unavailable. Falling back to cpu.')
        return torch.device('cpu')
    return torch.device(device_arg)


def infer_model_path(opt, override_path):
    if override_path is not None:
        return override_path
    if opt.get('model_path') is not None:
        return opt['model_path']
    if opt.get('model_pool') is not None and opt.get('model_name') is not None:
        return os.path.join(opt.get('model_pool', 'model_zoo'), opt['model_name'] + '.pth')
    raise ValueError('No checkpoint was provided. Use --model_path or set model_path in opt.')


def checkpoint_name(model_path):
    return os.path.splitext(os.path.basename(model_path))[0]


def get_model_from_opt(opt, model_path, device):
    net_type = opt.get('net_type', 'nafnet')
    if net_type != 'nafnet':
        raise ValueError(f"main_layer_change.py currently supports only net_type='nafnet', got '{net_type}'.")

    n_channels = opt.get('in_nc', 3 if 'color' in opt.get('model_name', '') else 1)
    from models.network_nafnet import NAFNet

    model = NAFNet(
        in_nc=n_channels,
        out_nc=opt.get('out_nc', n_channels),
        nc=opt.get('nc', 64),
        nb_s=opt.get('nb_s', 20),
        nb_c=opt.get('nb_c', 20),
        mode=opt.get('mode', 'SC'),
        DW_Expand=opt.get('DW_Expand', 2),
        FFN_Expand=opt.get('FFN_Expand', 2),
        drop_out_rate=opt.get('drop_out_rate', 0.0),
        n_dw3=opt.get('n_dw3'),
        dw_pattern=opt.get('dw_pattern'),
        dwconv_type=opt.get('dwconv_type', 'default'),
        dw_dilation=opt.get('dw_dilation', 1),
        group_pw=opt.get('group_pw', 1),
        use_low=opt.get('use_low', False),
        low_rank=opt.get('low_rank'),
    )

    state = torch.load(model_path, map_location='cpu')
    if isinstance(state, dict):
        if 'params' in state:
            state = state['params']
        elif 'params_ema' in state:
            state = state['params_ema']
    model.load_state_dict(state, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model.to(device), n_channels


def build_test_dataloader(opt, n_channels):
    print('building dataset...')
    if '_dataset_test_opt' in opt and opt['_dataset_test_opt']:
        dataset_opt = dict(opt['_dataset_test_opt'])
    else:
        testset_name = opt.get('testset_name', 'set12')
        testsets = opt.get('testsets', 'testsets')
        dataset_opt = {
            'name': 'layer_change_test_dataset',
            'dataset_type': 'dncnn',
            'dataroot_H': os.path.join(testsets, testset_name),
            'dataroot_L': None,
            'sigma': opt.get('noise_level_img', 25),
            'sigma_test': opt.get('noise_level_img', 25),
        }

    dataset_opt['phase'] = 'test'
    dataset_opt['scale'] = dataset_opt.get('scale', 1)
    dataset_opt['n_channels'] = dataset_opt.get('n_channels', n_channels)
    dataset_opt['H_size'] = dataset_opt.get('H_size', None)
    dataset = define_Dataset(dataset_opt)
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1, drop_last=False, pin_memory=True)


def find_body_blocks(model):
    if not hasattr(model, 'body'):
        names = [name for name, _ in model.named_children()]
        raise RuntimeError(
            "Could not find model.body. Available top-level modules: "
            + (', '.join(names) if names else '<none>')
        )

    blocks = []
    for idx, block in enumerate(model.body):
        blocks.append((f'body.{idx}', block))
    if not blocks:
        raise RuntimeError('model.body exists but contains no blocks.')
    return blocks


def register_feature_hooks(blocks, feature_cache):
    handles = []
    for name, block in blocks:
        def make_hook(block_name):
            def hook(_, __, output):
                if isinstance(output, (tuple, list)):
                    output = output[0]
                if output.dim() != 4:
                    raise RuntimeError(f'Expected 4D block output [B,C,H,W], got shape {tuple(output.shape)}')
                feature_cache[block_name] = output.detach().float().cpu()
            return hook
        handles.append(block.register_forward_hook(make_hook(name)))
    return handles


def remove_hooks(handles):
    for handle in handles:
        handle.remove()


def center_crop_to_min(a, b):
    if a.shape == b.shape:
        return a, b

    min_c = min(a.shape[0], b.shape[0])
    min_h = min(a.shape[1], b.shape[1])
    min_w = min(a.shape[2], b.shape[2])

    def crop(x):
        top = (x.shape[1] - min_h) // 2
        left = (x.shape[2] - min_w) // 2
        return x[:min_c, top:top + min_h, left:left + min_w]

    return crop(a), crop(b)


def compute_sample_deltas(layer_names, sample_features):
    deltas = []
    for idx in range(len(layer_names) - 1):
        f_l = sample_features[layer_names[idx]]
        f_next = sample_features[layer_names[idx + 1]]
        f_l, f_next = center_crop_to_min(f_l, f_next)

        diff_norm = torch.linalg.vector_norm((f_next - f_l).reshape(-1), ord=2)
        base_norm = torch.linalg.vector_norm(f_l.reshape(-1), ord=2)
        delta = diff_norm / (base_norm + 1e-8)
        deltas.append(float(delta.item()))
    return np.asarray(deltas, dtype=np.float32)


def save_mean_csv(path, delta_mean, delta_std):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['layer_idx', 'delta_mean', 'delta_std'])
        for idx, (mean_value, std_value) in enumerate(zip(delta_mean, delta_std)):
            writer.writerow([idx, float(mean_value), float(std_value)])


def plot_layer_change(path, delta_mean, delta_std, model_name, ckpt_name, testset_name):
    x = np.arange(len(delta_mean))

    mean_color = "#4e90ca"   # 蓝色
    std_color = '#97c1e7'    # 浅蓝色

    plt.figure(figsize=(4.2, 3.2))
    plt.plot(x, delta_mean, color=mean_color, linewidth=1.8)
    plt.fill_between(
        x,
        delta_mean - delta_std,
        delta_mean + delta_std,
        color=std_color,
        alpha=0.35,
    )
    plt.xlabel('layer index')
    plt.ylabel('Delta_l')
    plt.grid(True, linestyle='--', linewidth=0.4, alpha=0.22)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_summary(path, opt, model_path, save_dir, num_samples, num_layers, delta_shape, feature_source):
    with open(path, 'w') as f:
        f.write(f"model_name: {opt.get('model_name', 'nafnet')}\n")
        f.write(f"net_type: {opt.get('net_type', 'nafnet')}\n")
        f.write(f"mode: {opt.get('mode', 'SC')}\n")
        f.write(f"checkpoint: {model_path}\n")
        f.write(f"testset_name: {opt.get('testset_name', 'set12')}\n")
        f.write(f"noise_level_img: {opt.get('noise_level_img', 25)}\n")
        f.write(f"feature_source: {feature_source}\n")
        f.write(f"num_samples: {num_samples}\n")
        f.write(f"num_layers: {num_layers}\n")
        f.write(f"delta_shape: {tuple(delta_shape)}\n")
        f.write(f"save_dir: {save_dir}\n")


def main():
    args = parse_args()
    if args.feature_source != 'block_output':
        raise ValueError("Only --feature_source block_output is currently supported.")

    raw_opt = load_json_with_comments(args.opt)
    opt = normalize_test_opt(raw_opt)
    device = infer_device(args.device)
    model_path = infer_model_path(opt, args.model_path)
    ckpt_name = checkpoint_name(model_path)
    save_dir = os.path.join(opt.get('results', 'results'), opt.get('model_name', 'nafnet'), 'layer_change')
    os.makedirs(save_dir, exist_ok=True)

    print('building model...')
    model, n_channels = get_model_from_opt(opt, model_path, device)
    test_loader = build_test_dataloader(opt, n_channels)

    blocks = find_body_blocks(model)
    layer_names = [name for name, _ in blocks]
    print(f'registering hooks on {len(blocks)} body blocks...')

    feature_cache = {}
    handles = register_feature_hooks(blocks, feature_cache)
    per_image_deltas = []
    processed = 0

    try:
        with torch.no_grad():
            for batch in test_loader:
                if args.max_images is not None and processed >= args.max_images:
                    break

                inputs = batch['L'].to(device)
                batch_size = inputs.size(0)
                feature_cache.clear()
                _ = model(inputs)

                missing = [name for name in layer_names if name not in feature_cache]
                if missing:
                    raise RuntimeError(f'Missing features for layers: {missing}')

                for sample_idx in range(batch_size):
                    if args.max_images is not None and processed >= args.max_images:
                        break
                    sample_features = {
                        name: feature_cache[name][sample_idx]
                        for name in layer_names
                    }
                    per_image_deltas.append(compute_sample_deltas(layer_names, sample_features))
                    processed += 1
                    print(f'processed image {processed}')

                feature_cache.clear()
    finally:
        remove_hooks(handles)

    if not per_image_deltas:
        raise RuntimeError('No samples were processed. Check test dataset and --max_images.')

    per_image_deltas = np.stack(per_image_deltas, axis=0)
    delta_mean = per_image_deltas.mean(axis=0).astype(np.float32)
    delta_std = per_image_deltas.std(axis=0).astype(np.float32)

    mean_csv_path = os.path.join(save_dir, 'layer_change_mean.csv')
    mean_npy_path = os.path.join(save_dir, 'layer_change_mean.npy')
    plot_path = os.path.join(save_dir, 'layer_change_plot.png')
    summary_path = os.path.join(save_dir, 'summary.txt')
    per_image_path = os.path.join(save_dir, 'layer_change_per_image.npy')

    save_mean_csv(mean_csv_path, delta_mean, delta_std)
    np.save(mean_npy_path, delta_mean)
    if args.save_features:
        np.save(per_image_path, per_image_deltas)
    plot_layer_change(
        plot_path,
        delta_mean,
        delta_std,
        opt.get('model_name', 'nafnet'),
        ckpt_name,
        opt.get('testset_name', 'set12'),
    )
    save_summary(
        summary_path,
        opt,
        model_path,
        save_dir,
        processed,
        len(layer_names),
        delta_mean.shape,
        args.feature_source,
    )

    print(f'samples: {processed}')
    print(f'layers: {len(layer_names)}')
    print(f'delta shape: {delta_mean.shape}')
    print(f'saved to {mean_csv_path}')
    print(f'saved to {mean_npy_path}')
    if args.save_features:
        print(f'saved to {per_image_path}')
    print(f'saved to {plot_path}')
    print(f'saved to {summary_path}')


if __name__ == '__main__':
    main()
