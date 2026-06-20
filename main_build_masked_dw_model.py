import argparse
import copy
import csv
import os

import torch

from main_test_nafnet import load_json_with_comments


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default='options/test_nafnet.json', help='Path to test_nafnet.json.')
    parser.add_argument('--model_path', type=str, default=None, help='Baseline checkpoint path. Overrides model_path in opt.')
    parser.add_argument('--mask_path', type=str, required=True, help='Path to dw_importance_masks.pth.')
    parser.add_argument('--device', type=str, default='cuda', help='Device, e.g. cuda, cuda:0, or cpu.')
    parser.add_argument('--mask_type', type=str, default='all', choices=['bottomk', 'topk', 'randomk', 'all'],
                        help='Which mask type to build.')
    parser.add_argument('--replace_mode', type=str, default='pointwise', choices=['pointwise', 'identity'],
                        help='Replacement mode for masked depthwise channels.')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Output dir. Defaults to results/masked_dw_init/<checkpoint_name>.')
    return parser.parse_args()


def normalize_test_opt(raw_opt):
    if 'netG' not in raw_opt:
        return raw_opt

    net_opt = dict(raw_opt['netG'])
    return {
        'model_name': raw_opt.get('task', 'nafnet'),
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
        'results': raw_opt.get('path', {}).get('root', 'results'),
        'in_nc': net_opt.get('in_nc', raw_opt.get('n_channels', 1)),
        'out_nc': net_opt.get('out_nc', raw_opt.get('n_channels', 1)),
    }


def infer_device(device_arg):
    if device_arg.startswith('cuda') and not torch.cuda.is_available():
        print(f'Device {device_arg} requested but CUDA is unavailable. Falling back to cpu.')
        return torch.device('cpu')
    return torch.device(device_arg)


def checkpoint_name(model_path):
    return os.path.splitext(os.path.basename(model_path))[0]


def infer_model_path(opt, override_path):
    if override_path is not None:
        return override_path
    if opt.get('model_path') is not None:
        return opt['model_path']
    if opt.get('model_pool') is not None and opt.get('model_name') is not None:
        return os.path.join(opt.get('model_pool', 'model_zoo'), opt['model_name'] + '.pth')
    raise ValueError('No checkpoint was provided. Use --model_path or set model_path in opt.')


def build_model_from_opt(opt, model_path, device):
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
    primary_state_dict = extract_primary_state_dict(state)
    model.load_state_dict(primary_state_dict, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model.to(device)


def extract_primary_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if 'params' in checkpoint and isinstance(checkpoint['params'], dict):
            return checkpoint['params']
        if 'params_ema' in checkpoint and isinstance(checkpoint['params_ema'], dict):
            return checkpoint['params_ema']
    return checkpoint


def is_depthwise_3x3_conv(module):
    if not isinstance(module, torch.nn.Conv2d):
        return False
    if module.kernel_size != (3, 3):
        return False
    if module.in_channels != module.out_channels:
        return False
    if module.groups != module.in_channels:
        return False
    if tuple(module.weight.shape[1:]) != (1, 3, 3):
        return False
    return True


def find_depthwise_layers(model):
    layers = []
    for name, module in model.named_modules():
        if is_depthwise_3x3_conv(module):
            layers.append((name, module))
    return layers


def load_mask_file(mask_path):
    mask_data = torch.load(mask_path, map_location='cpu')
    if not isinstance(mask_data, dict) or 'layers' not in mask_data:
        raise ValueError(f'Invalid mask file format: {mask_path}')
    if not isinstance(mask_data['layers'], dict):
        raise ValueError(f'Invalid mask file format: layers must be a dict in {mask_path}')
    return mask_data


def validate_mask_layers(depthwise_layers, mask_layers):
    model_layer_names = [name for name, _ in depthwise_layers]
    mask_layer_names = list(mask_layers.keys())

    missing = sorted(set(model_layer_names) - set(mask_layer_names))
    extra = sorted(set(mask_layer_names) - set(model_layer_names))

    if missing:
        raise ValueError(f'Mask file is missing model depthwise layers: {missing}')
    if extra:
        raise ValueError(f'Mask file contains unknown layers: {extra}')


def get_mask_tensor(layer_info, mask_type):
    key = f'{mask_type}_mask'
    if key not in layer_info:
        raise ValueError(f'Mask file missing key "{key}" for a layer.')
    mask = layer_info[key]
    if not isinstance(mask, torch.Tensor):
        mask = torch.tensor(mask)
    return mask.to(dtype=torch.bool, device='cpu')


def apply_masked_pointwise_replacement(weight, mask):
    # For masked channels, keep only the center coefficient and zero the other 8
    # positions, which removes spatial mixing while preserving the current-position response.
    new_weight = weight.clone()
    channel_count = new_weight.size(0)
    if mask.numel() != channel_count:
        raise ValueError(f'Mask channel count {mask.numel()} does not match weight channels {channel_count}.')

    replaced_idx = torch.nonzero(mask, as_tuple=False).flatten()
    if replaced_idx.numel() == 0:
        return new_weight

    center_values = new_weight[replaced_idx, :, 1, 1].clone()
    new_weight[replaced_idx, :, :, :] = 0
    new_weight[replaced_idx, :, 1, 1] = center_values
    return new_weight


def apply_replacement(weight, mask, replace_mode):
    if replace_mode == 'pointwise':
        return apply_masked_pointwise_replacement(weight, mask)
    if replace_mode == 'identity':
        raise NotImplementedError('replace_mode=identity is reserved for future extension.')
    raise ValueError(f'Unsupported replace_mode: {replace_mode}')


def clone_state_dict(state_dict):
    cloned = {}
    for key, value in state_dict.items():
        if torch.is_tensor(value):
            cloned[key] = value.clone()
        else:
            cloned[key] = copy.deepcopy(value)
    return cloned


def build_masked_checkpoint(checkpoint, mask_data, mask_type, replace_mode):
    masked_checkpoint = copy.deepcopy(checkpoint)
    layer_stats = []
    masked_indices_lines = []

    state_dict_keys = []
    if isinstance(masked_checkpoint, dict):
        if 'params' in masked_checkpoint and isinstance(masked_checkpoint['params'], dict):
            state_dict_keys.append('params')
        if 'params_ema' in masked_checkpoint and isinstance(masked_checkpoint['params_ema'], dict):
            state_dict_keys.append('params_ema')

    if not state_dict_keys:
        state_dict_keys = [None]

    for state_key in state_dict_keys:
        if state_key is None:
            state_dict = clone_state_dict(masked_checkpoint)
        else:
            state_dict = clone_state_dict(masked_checkpoint[state_key])

        for layer_name, layer_info in mask_data['layers'].items():
            weight_key = f'{layer_name}.weight'
            if weight_key not in state_dict:
                raise ValueError(f'Layer weight "{weight_key}" not found in checkpoint state_dict.')

            weight = state_dict[weight_key]
            if not torch.is_tensor(weight):
                raise ValueError(f'Weight "{weight_key}" is not a tensor.')

            mask = get_mask_tensor(layer_info, mask_type)
            channel_count = int(weight.size(0))
            if mask.numel() != channel_count:
                raise ValueError(
                    f'Layer "{layer_name}" mask has {mask.numel()} channels, but checkpoint has {channel_count}.'
                )

            replaced_count = int(mask.sum().item())
            replaced_idx = torch.nonzero(mask, as_tuple=False).flatten().tolist()
            state_dict[weight_key] = apply_replacement(weight, mask, replace_mode)

            if state_key in (None, 'params'):
                layer_stats.append({
                    'mask_type': mask_type,
                    'layer_name': layer_name,
                    'channel_count': channel_count,
                    'replaced_count': replaced_count,
                })
                masked_indices_lines.append(
                    f'{mask_type} | {layer_name} | replaced_count={replaced_count} | indices={replaced_idx}\n'
                )
                print(f'{mask_type} | {layer_name}: total={channel_count}, replaced={replaced_count}')

        if state_key is None:
            masked_checkpoint = state_dict
        else:
            masked_checkpoint[state_key] = state_dict

    return masked_checkpoint, layer_stats, masked_indices_lines


def save_outputs(save_dir, outputs, baseline_path, mask_path, replace_mode):
    os.makedirs(save_dir, exist_ok=True)

    summary_path = os.path.join(save_dir, 'summary.txt')
    csv_path = os.path.join(save_dir, 'layer_mask_stats.csv')
    indices_path = os.path.join(save_dir, 'masked_indices.txt')

    with open(summary_path, 'w') as f:
        f.write(f'baseline_checkpoint: {baseline_path}\n')
        f.write(f'mask_path: {mask_path}\n')
        f.write(f'replace_mode: {replace_mode}\n')
        f.write(f'num_outputs: {len(outputs)}\n')
        f.write('\n')
        for output_name, output_info in outputs.items():
            f.write(f'[{output_name}]\n')
            f.write(f'checkpoint_path: {output_info["checkpoint_path"]}\n')
            f.write(f'num_layers: {len(output_info["layer_stats"])}\n')
            for row in output_info['layer_stats']:
                f.write(
                    f'  {row["layer_name"]}: channel_count={row["channel_count"]}, '
                    f'replaced_count={row["replaced_count"]}\n'
                )
            f.write('\n')

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['mask_type', 'layer_name', 'channel_count', 'replaced_count'])
        for output_info in outputs.values():
            for row in output_info['layer_stats']:
                writer.writerow([
                    row['mask_type'],
                    row['layer_name'],
                    row['channel_count'],
                    row['replaced_count'],
                ])

    with open(indices_path, 'w') as f:
        for output_info in outputs.values():
            f.writelines(output_info['masked_indices_lines'])
            f.write('\n')

    return summary_path, csv_path, indices_path


def save_checkpoint(path, checkpoint):
    torch.save(checkpoint, path)


def main():
    args = parse_args()
    raw_opt = load_json_with_comments(args.opt)
    opt = normalize_test_opt(raw_opt)
    device = infer_device(args.device)
    model_path = infer_model_path(opt, args.model_path)

    if args.save_dir is None:
        args.save_dir = os.path.join(opt.get('results', 'results'), 'masked_dw_init', checkpoint_name(model_path))
    os.makedirs(args.save_dir, exist_ok=True)

    print('building model...')
    model = build_model_from_opt(opt, model_path, device)

    print('searching depthwise 3x3 conv layers...')
    depthwise_layers = find_depthwise_layers(model)
    if not depthwise_layers:
        raise RuntimeError('No depthwise 3x3 convolution layers were found in the model.')
    for name, _ in depthwise_layers:
        print(f'  {name}')

    print('loading mask file...')
    mask_data = load_mask_file(args.mask_path)
    validate_mask_layers(depthwise_layers, mask_data['layers'])

    baseline_checkpoint = torch.load(model_path, map_location='cpu')

    if args.mask_type == 'all':
        mask_types = ['bottomk', 'topk', 'randomk']
    else:
        mask_types = [args.mask_type]

    filename_map = {
        'bottomk': 'bottomk_init.pth',
        'topk': 'topk_init.pth',
        'randomk': 'randomk_init.pth',
    }

    outputs = {}
    for mask_type in mask_types:
        print(f'building masked checkpoint for {mask_type}...')
        masked_checkpoint, layer_stats, masked_indices_lines = build_masked_checkpoint(
            baseline_checkpoint,
            mask_data,
            mask_type,
            args.replace_mode,
        )
        checkpoint_path = os.path.join(args.save_dir, filename_map[mask_type])
        save_checkpoint(checkpoint_path, masked_checkpoint)
        outputs[mask_type] = {
            'checkpoint_path': checkpoint_path,
            'layer_stats': layer_stats,
            'masked_indices_lines': masked_indices_lines,
        }
        print(f'saved to {checkpoint_path}')

    summary_path, csv_path, indices_path = save_outputs(
        args.save_dir,
        outputs,
        model_path,
        args.mask_path,
        args.replace_mode,
    )

    print(f'saved to {summary_path}')
    print(f'saved to {csv_path}')
    print(f'saved to {indices_path}')


if __name__ == '__main__':
    main()
