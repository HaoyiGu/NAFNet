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
    parser.add_argument('--device', type=str, default='cuda', help='Device, e.g. cuda, cuda:0, or cpu.')
    parser.add_argument('--target_mode', type=str, default='center', choices=['center'], help='Target output position mode.')
    parser.add_argument('--save_individual', type=str2bool, default=False, help='Save each individual ERF heatmap as .npy.')
    parser.add_argument('--save_radial', type=str2bool, default=True, help='Save radial average curve.')
    parser.add_argument('--normalize_mode', type=str, default='max', choices=['max'], help='Normalization mode for ERF heatmap.')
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
        'res_size': net_opt.get('res_size', 8),
        'testset_name': os.path.basename(test_opt.get('dataroot_H', 'set12')),
        'noise_level_img': test_opt.get('sigma_test', test_opt.get('sigma', 25)),
        'testsets': os.path.dirname(test_opt.get('dataroot_H', 'testsets/set12')) or 'testsets',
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
    n_channels = opt.get('in_nc', 3 if 'color' in opt.get('model_name', '') else 1)
    net_type = opt.get('net_type', 'nafnet')

    common_kwargs = dict(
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

    if net_type == 'nafnet':
        from models.network_nafnet import NAFNet as Net
        model = Net(**common_kwargs)
    elif net_type == 'nafnet_r':
        from models.network_nafnet_r import NAFNet as Net
        model = Net(res_size=opt.get('res_size', 8), **common_kwargs)
    else:
        raise ValueError(f'Unsupported net_type: {net_type}')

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
            'name': 'erf_test_dataset',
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


def select_target(output, target_mode):
    if output.dim() != 4:
        raise RuntimeError(f'Expected output [B,C,H,W], got shape {tuple(output.shape)}')
    if target_mode != 'center':
        raise ValueError(f'Unsupported target_mode: {target_mode}')
    _, _, height, width = output.shape
    return output[0, 0, height // 2, width // 2]


def gradient_to_erf_map(grad):
    grad_abs = grad.detach().abs()
    if grad_abs.size(1) == 1:
        return grad_abs[0, 0].cpu().numpy().astype(np.float32)
    return grad_abs[0].mean(dim=0).cpu().numpy().astype(np.float32)


def center_crop_to_shape(arr, target_h, target_w):
    top = (arr.shape[0] - target_h) // 2
    left = (arr.shape[1] - target_w) // 2
    return arr[top:top + target_h, left:left + target_w]


def align_erf_maps(erf_maps):
    heights = [arr.shape[0] for arr in erf_maps]
    widths = [arr.shape[1] for arr in erf_maps]
    min_h = min(heights)
    min_w = min(widths)
    if len(set(heights)) > 1 or len(set(widths)) > 1:
        print(
            'Input image sizes differ. Center-cropping ERF maps to common minimum size: '
            f'height={min_h}, width={min_w}'
        )
    aligned = [center_crop_to_shape(arr, min_h, min_w) for arr in erf_maps]
    return aligned, min_h, min_w


def normalize_erf_map(erf_map, normalize_mode):
    if normalize_mode != 'max':
        raise ValueError(f'Unsupported normalize_mode: {normalize_mode}')
    max_value = float(np.max(erf_map))
    if max_value <= 0:
        return np.zeros_like(erf_map, dtype=np.float32)
    return (erf_map / max_value).astype(np.float32)


def radial_average(erf_map):
    height, width = erf_map.shape
    cy = (height - 1) / 2.0
    cx = (width - 1) / 2.0
    yy, xx = np.indices((height, width))
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    radius = np.rint(radius).astype(np.int32)

    max_radius = int(radius.max())
    response = np.zeros(max_radius + 1, dtype=np.float64)
    counts = np.zeros(max_radius + 1, dtype=np.int64)

    for r in range(max_radius + 1):
        mask = radius == r
        counts[r] = int(mask.sum())
        if counts[r] > 0:
            response[r] = float(erf_map[mask].mean())

    return np.arange(max_radius + 1, dtype=np.int32), response.astype(np.float32)


def save_radial_csv(path, radius, response):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['radius', 'response'])
        for r, value in zip(radius, response):
            writer.writerow([int(r), float(value)])


def plot_heatmap(path, erf_map, title):
    plt.figure(figsize=(4.8, 4.2))
    im = plt.imshow(erf_map, cmap='viridis')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_radial_curve(path, radius, response):
    plt.figure(figsize=(4.8, 3.4))
    plt.plot(radius, response, color='#1f5aa6', linewidth=1.8)
    plt.xlabel('radius')
    plt.ylabel('normalized response')
    plt.grid(True, linestyle='--', linewidth=0.4, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


def save_summary(path, opt, model_path, save_dir, num_samples, shape, target_mode, normalize_mode, min_h, min_w):
    with open(path, 'w') as f:
        f.write('ERF is computed from the input gradient magnitude of a selected output scalar.\n')
        f.write('For each image: target = output center pixel; ERF = mean(abs(d target / d input)) over channels.\n')
        f.write('If image sizes differ, ERF maps are center-cropped to the common minimum size before averaging.\n')
        f.write('Radial average is computed by integer radius bins around the heatmap center.\n')
        f.write('\n')
        f.write(f"model_name: {opt.get('model_name', 'nafnet')}\n")
        f.write(f"net_type: {opt.get('net_type', 'nafnet')}\n")
        f.write(f"checkpoint: {model_path}\n")
        f.write(f"testset_name: {opt.get('testset_name', 'set12')}\n")
        f.write(f"num_samples: {num_samples}\n")
        f.write(f"mean_erf_shape: {tuple(shape)}\n")
        f.write(f"target_mode: {target_mode}\n")
        f.write(f"normalize_mode: {normalize_mode}\n")
        f.write(f"aligned_height: {min_h}\n")
        f.write(f"aligned_width: {min_w}\n")
        f.write(f"save_dir: {save_dir}\n")


def main():
    args = parse_args()
    raw_opt = load_json_with_comments(args.opt)
    opt = normalize_test_opt(raw_opt)
    device = infer_device(args.device)
    model_path = infer_model_path(opt, args.model_path)
    save_dir = os.path.join(opt.get('results', 'results'), 'erf', opt.get('model_name', 'nafnet'))
    os.makedirs(save_dir, exist_ok=True)

    individual_dir = None
    if args.save_individual:
        individual_dir = os.path.join(save_dir, 'individual')
        os.makedirs(individual_dir, exist_ok=True)

    print('building model...')
    model, n_channels = get_model_from_opt(opt, model_path, device)
    test_loader = build_test_dataloader(opt, n_channels)

    erf_maps = []
    processed = 0

    for batch in test_loader:
        if args.max_images is not None and processed >= args.max_images:
            break

        inp = batch['H'].to(device)
        inp.requires_grad_(True)

        model.zero_grad(set_to_none=True)
        if inp.grad is not None:
            inp.grad = None

        output = model(inp)
        target = select_target(output, args.target_mode)
        target.backward()

        if inp.grad is None:
            raise RuntimeError('Input gradient is None. ERF computation failed.')

        erf_map = gradient_to_erf_map(inp.grad)
        erf_maps.append(erf_map)

        if args.save_individual:
            image_name = os.path.splitext(os.path.basename(batch['H_path'][0]))[0]
            np.save(os.path.join(individual_dir, f'{processed:03d}_{image_name}_erf.npy'), erf_map)

        processed += 1
        print(f'processed image {processed}')

        model.zero_grad(set_to_none=True)
        inp.grad = None
        del target, output, inp
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if not erf_maps:
        raise RuntimeError('No samples were processed. Check test dataset and --max_images.')

    aligned_erf_maps, min_h, min_w = align_erf_maps(erf_maps)
    stacked = np.stack(aligned_erf_maps, axis=0)
    erf_mean = stacked.mean(axis=0).astype(np.float32)
    erf_mean_normalized = normalize_erf_map(erf_mean, args.normalize_mode)

    erf_mean_path = os.path.join(save_dir, 'erf_mean.npy')
    erf_mean_normalized_path = os.path.join(save_dir, 'erf_mean_normalized.npy')
    heatmap_path = os.path.join(save_dir, 'erf_heatmap.png')
    heatmap_norm_path = os.path.join(save_dir, 'erf_heatmap_normalized.png')
    summary_path = os.path.join(save_dir, 'summary.txt')

    np.save(erf_mean_path, erf_mean)
    np.save(erf_mean_normalized_path, erf_mean_normalized)
    plot_heatmap(heatmap_path, erf_mean, 'Average ERF')
    plot_heatmap(heatmap_norm_path, erf_mean_normalized, 'Average ERF (normalized)')

    if args.save_radial:
        radius, response = radial_average(erf_mean_normalized)
        radial_csv_path = os.path.join(save_dir, 'erf_radial_curve.csv')
        radial_plot_path = os.path.join(save_dir, 'erf_radial_curve.png')
        save_radial_csv(radial_csv_path, radius, response)
        plot_radial_curve(radial_plot_path, radius, response)
        print(f'saved to {radial_csv_path}')
        print(f'saved to {radial_plot_path}')

    save_summary(
        summary_path,
        opt,
        model_path,
        save_dir,
        processed,
        erf_mean.shape,
        args.target_mode,
        args.normalize_mode,
        min_h,
        min_w,
    )

    print(f'samples: {processed}')
    print(f'mean ERF shape: {erf_mean.shape}')
    print(f'saved to {erf_mean_path}')
    print(f'saved to {erf_mean_normalized_path}')
    print(f'saved to {heatmap_path}')
    print(f'saved to {heatmap_norm_path}')
    print(f'saved to {summary_path}')


if __name__ == '__main__':
    main()
