import argparse
import csv
import os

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
    parser.add_argument('--opt', type=str, required=True, help='Path to test_nafnet.json or train_nafnet.json.')
    parser.add_argument('--model_path', type=str, default=None, help='Checkpoint path. Overrides model_path/pretrained path in opt.')
    parser.add_argument('--save_dir', type=str, default=None, help='Directory to save correlation outputs. Defaults to results/<model_name>/correlation.')
    parser.add_argument('--max_images', type=int, default=12, help='Maximum number of test images to analyze.')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device, e.g. cuda:0 or cpu. Falls back to cpu if unavailable.')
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
        'need_degradation': True,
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
    if opt.get('pretrained_netG') is not None:
        return opt['pretrained_netG']
    if opt.get('model_pool') is not None and opt.get('model_name') is not None:
        return os.path.join(opt.get('model_pool', 'model_zoo'), opt['model_name'] + '.pth')
    raise ValueError('No checkpoint was provided. Use --model_path or set model_path/pretrained path in opt.')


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
            'name': 'correlation_test_dataset',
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
    target = model
    if not hasattr(target, 'body') and hasattr(target, 'netG'):
        target = target.netG
    if not hasattr(target, 'body'):
        raise RuntimeError('Could not find body blocks. Expected model.body or model.netG.body.')

    blocks = []
    for idx, block in enumerate(target.body):
        blocks.append((f'body.{idx}', block))
    if not blocks:
        raise RuntimeError('model.body exists but contains no blocks.')
    return blocks


def global_pool_feature(output):
    if isinstance(output, (tuple, list)):
        output = output[0]
    if output.dim() != 4:
        raise RuntimeError(f'Expected 4D block output [B,C,H,W], got shape {tuple(output.shape)}')
    return output.detach().float().mean(dim=(-2, -1)).cpu()


def register_feature_hooks(blocks, feature_cache):
    handles = []
    restore_items = []

    for name, block in blocks:
        if hasattr(block, 'forward_res'):
            original_forward_res = block.forward_res

            def make_wrapped(block_name, original_fn):
                def wrapped(inp):
                    output = original_fn(inp)
                    feature_cache[block_name] = global_pool_feature(output)
                    return output
                return wrapped

            block.forward_res = make_wrapped(name, original_forward_res)
            restore_items.append((block, original_forward_res))
        else:
            def make_hook(block_name):
                def hook(_, __, output):
                    feature_cache[block_name] = global_pool_feature(output)
                return hook

            handles.append(block.register_forward_hook(make_hook(name)))

    return handles, restore_items


def remove_feature_hooks(handles, restore_items):
    for handle in handles:
        handle.remove()
    for block, original_forward_res in restore_items:
        block.forward_res = original_forward_res


def pearson_corr(x, y):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y)) + 1e-8
    corr = float(np.sum(x * y) / denom)
    return max(-1.0, min(1.0, corr))


def descriptor_to_vector(descriptor):
    vector = descriptor.detach().float().cpu().numpy().reshape(-1)
    norm = np.linalg.norm(vector)
    if norm > 1e-8:
        vector = vector / norm
    return vector


def fallback_summary_vector(vector):
    return np.array([vector.mean(), vector.std(), np.linalg.norm(vector)], dtype=np.float64)


def compute_sample_correlation(layer_names, sample_features):
    vectors = [descriptor_to_vector(sample_features[name]) for name in layer_names]
    lengths = [len(vector) for vector in vectors]
    if len(set(lengths)) != 1:
        vectors = [fallback_summary_vector(vector) for vector in vectors]

    num_layers = len(layer_names)
    matrix = np.zeros((num_layers, num_layers), dtype=np.float32)
    for i in range(num_layers):
        for j in range(num_layers):
            matrix[i, j] = pearson_corr(vectors[i], vectors[j])
    np.fill_diagonal(matrix, 1.0)
    return matrix


def save_matrix_csv(path, layer_names, matrix):
    with open(path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['layer_name'] + layer_names)
        for idx, layer_name in enumerate(layer_names):
            writer.writerow([layer_name] + [float(value) for value in matrix[idx]])


def plot_correlation_heatmap(path, layer_names, matrix):
    num_layers = len(layer_names)
    figsize = (max(8, num_layers * 0.35), max(6, num_layers * 0.35))
    plt.figure(figsize=figsize)
    im = plt.imshow(matrix, cmap='coolwarm', vmin=0.0, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(num_layers), layer_names, rotation=90, fontsize=max(5, min(9, 160 // max(num_layers, 1))))
    plt.yticks(range(num_layers), layer_names, fontsize=max(5, min(9, 160 // max(num_layers, 1))))
    plt.title('NAFNet Feature Correlation')
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_layer_names(path, layer_names):
    with open(path, 'w') as f:
        for layer_name in layer_names:
            f.write(layer_name + '\n')


def main():
    args = parse_args()
    raw_opt = load_json_with_comments(args.opt)
    opt = normalize_test_opt(raw_opt)
    if args.save_dir is None:
        args.save_dir = os.path.join(opt.get('results', 'results'), opt.get('model_name', 'nafnet'), 'correlation')
    os.makedirs(args.save_dir, exist_ok=True)

    device = infer_device(args.device)
    model_path = infer_model_path(opt, args.model_path)

    print('building model...')
    model, n_channels = get_model_from_opt(opt, model_path, device)
    test_loader = build_test_dataloader(opt, n_channels)

    blocks = find_body_blocks(model)
    layer_names = [name for name, _ in blocks]
    print(f'registering hooks on {len(blocks)} body blocks...')

    feature_cache = {}
    handles, restore_items = register_feature_hooks(blocks, feature_cache)
    sample_matrices = []
    processed = 0

    try:
        with torch.no_grad():
            for batch in test_loader:
                if processed >= args.max_images:
                    break

                inputs = batch['L'].to(device)
                batch_size = inputs.size(0)
                feature_cache.clear()
                _ = model(inputs)

                missing = [name for name in layer_names if name not in feature_cache]
                if missing:
                    raise RuntimeError(f'Missing features for layers: {missing}')

                for sample_idx in range(batch_size):
                    if processed >= args.max_images:
                        break
                    print(f'processing image {processed + 1}/{args.max_images} ...')
                    sample_features = {
                        name: feature_cache[name][sample_idx]
                        for name in layer_names
                    }
                    sample_matrices.append(compute_sample_correlation(layer_names, sample_features))
                    processed += 1
    finally:
        remove_feature_hooks(handles, restore_items)

    if not sample_matrices:
        raise RuntimeError('No samples were processed. Check test dataset and --max_images.')

    sample_matrices = np.stack(sample_matrices, axis=0)
    mean_matrix = sample_matrices.mean(axis=0).astype(np.float32)
    print(f'collected correlation matrix shape: {mean_matrix.shape}')

    matrix_npy_path = os.path.join(args.save_dir, 'correlation_matrix.npy')
    samples_npy_path = os.path.join(args.save_dir, 'correlation_matrices_per_sample.npy')
    matrix_csv_path = os.path.join(args.save_dir, 'correlation_matrix.csv')
    heatmap_path = os.path.join(args.save_dir, 'correlation_heatmap.png')
    layer_names_path = os.path.join(args.save_dir, 'layer_names.txt')

    np.save(matrix_npy_path, mean_matrix)
    np.save(samples_npy_path, sample_matrices)
    save_matrix_csv(matrix_csv_path, layer_names, mean_matrix)
    save_layer_names(layer_names_path, layer_names)
    plot_correlation_heatmap(heatmap_path, layer_names, mean_matrix)

    print(f'saved to {matrix_npy_path}')
    print(f'saved to {samples_npy_path}')
    print(f'saved to {matrix_csv_path}')
    print(f'saved to {layer_names_path}')
    print(f'saved to {heatmap_path}')


if __name__ == '__main__':
    main()
