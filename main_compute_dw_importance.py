import argparse
import csv
import os
import random

import torch

from main_test_nafnet import load_json_with_comments


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default='options/test_nafnet.json', help='Path to test_nafnet.json.')
    parser.add_argument('--model_path', type=str, default='denoising/nafnet50no_sc/models/800000_G.pth', help='Checkpoint path. Overrides model_path in opt.')
    parser.add_argument('--device', type=str, default='cuda', help='Device, e.g. cuda, cuda:0, or cpu.')
    parser.add_argument('--score_mode', type=str, default='l1', choices=['l1', 'noncenter_l1'],
                        help='Channel importance score mode.')
    parser.add_argument('--replace_k', type=int, default=64, help='Number of channels to replace per layer.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for Random-K mask.')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Output dir. Defaults to results/dw_importance/<checkpoint_name>.')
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
    if isinstance(state, dict):
        if 'params' in state:
            state = state['params']
        elif 'params_ema' in state:
            state = state['params_ema']
    model.load_state_dict(state, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model.to(device)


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


def find_depthwise_conv_layers(model):
    layers = []
    for name, module in model.named_modules():
        if is_depthwise_3x3_conv(module):
            layers.append((name, module))
    return layers


def compute_channel_scores(weight, score_mode):
    weight = weight.detach().float().cpu()
    if score_mode == 'l1':
        return weight.abs().sum(dim=(1, 2, 3))
    if score_mode == 'noncenter_l1':
        mask = torch.ones((3, 3), dtype=weight.dtype)
        mask[1, 1] = 0.0
        masked = weight * mask.view(1, 1, 3, 3)
        return masked.abs().sum(dim=(1, 2, 3))
    raise ValueError(f'Unsupported score_mode: {score_mode}')


def build_masks(scores, replace_k, rng):
    channel_count = int(scores.numel())
    if channel_count < replace_k:
        raise ValueError(f'Layer has only {channel_count} channels, but replace_k={replace_k}.')

    bottom_indices = torch.argsort(scores, descending=False)[:replace_k]
    top_indices = torch.argsort(scores, descending=True)[:replace_k]
    random_indices = torch.tensor(rng.sample(range(channel_count), replace_k), dtype=torch.long)

    bottom_mask = torch.zeros(channel_count, dtype=torch.uint8)
    top_mask = torch.zeros(channel_count, dtype=torch.uint8)
    random_mask = torch.zeros(channel_count, dtype=torch.uint8)
    bottom_mask[bottom_indices] = 1
    top_mask[top_indices] = 1
    random_mask[random_indices] = 1

    return {
        'bottomk_mask': bottom_mask,
        'topk_mask': top_mask,
        'randomk_mask': random_mask,
        'bottom_indices': bottom_indices,
        'top_indices': top_indices,
        'random_indices': random_indices,
    }


def print_layer_summary(name, scores, masks):
    channel_count = int(scores.numel())
    score_min = float(scores.min().item())
    score_max = float(scores.max().item())
    score_mean = float(scores.mean().item())
    bottom_preview = masks['bottom_indices'][: min(10, len(masks['bottom_indices']))].tolist()
    top_preview = masks['top_indices'][: min(10, len(masks['top_indices']))].tolist()
    random_preview = masks['random_indices'][: min(10, len(masks['random_indices']))].tolist()

    print(
        f'{name}: channels={channel_count}, '
        f'score_min={score_min:.6f}, score_max={score_max:.6f}, score_mean={score_mean:.6f}'
    )
    print(f'  bottom-k preview: {bottom_preview}')
    print(f'  top-k preview:    {top_preview}')
    print(f'  random-k preview: {random_preview}')


def save_results(save_dir, model_path, score_mode, replace_k, seed, layer_results):
    os.makedirs(save_dir, exist_ok=True)

    pth_path = os.path.join(save_dir, 'dw_importance_masks.pth')
    summary_path = os.path.join(save_dir, 'summary.txt')
    csv_path = os.path.join(save_dir, 'layer_scores.csv')

    output = {
        'meta': {
            'checkpoint': model_path,
            'score_mode': score_mode,
            'replace_k': replace_k,
            'seed': seed,
        },
        'layers': {},
    }

    for name, result in layer_results.items():
        output['layers'][name] = {
            'score': result['score'],
            'bottomk_mask': result['bottomk_mask'],
            'topk_mask': result['topk_mask'],
            'randomk_mask': result['randomk_mask'],
            'channel_count': result['channel_count'],
        }

    torch.save(output, pth_path)

    with open(summary_path, 'w') as f:
        f.write(f'checkpoint: {model_path}\n')
        f.write(f'score_mode: {score_mode}\n')
        f.write(f'replace_k: {replace_k}\n')
        f.write(f'seed: {seed}\n')
        f.write(f'num_depthwise_layers: {len(layer_results)}\n')
        f.write('\n')
        for name, result in layer_results.items():
            scores = result['score']
            f.write(
                f'{name}: channel_count={result["channel_count"]}, '
                f'score_min={float(scores.min()):.6f}, '
                f'score_max={float(scores.max()):.6f}, '
                f'score_mean={float(scores.mean()):.6f}\n'
            )

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['layer_name', 'channel_idx', 'score', 'is_bottomk', 'is_topk', 'is_randomk'])
        for name, result in layer_results.items():
            scores = result['score']
            bottom_mask = result['bottomk_mask']
            top_mask = result['topk_mask']
            random_mask = result['randomk_mask']
            for idx in range(int(scores.numel())):
                writer.writerow([
                    name,
                    idx,
                    float(scores[idx].item()),
                    int(bottom_mask[idx].item()),
                    int(top_mask[idx].item()),
                    int(random_mask[idx].item()),
                ])

    return pth_path, summary_path, csv_path


def main():
    args = parse_args()
    raw_opt = load_json_with_comments(args.opt)
    opt = normalize_test_opt(raw_opt)
    device = infer_device(args.device)
    model_path = infer_model_path(opt, args.model_path)

    if args.save_dir is None:
        args.save_dir = os.path.join(opt.get('results', 'results'), 'dw_importance', checkpoint_name(model_path))

    print('building model...')
    model = build_model_from_opt(opt, model_path, device)

    print('searching depthwise 3x3 conv layers...')
    layers = find_depthwise_conv_layers(model)
    if not layers:
        raise RuntimeError('No depthwise 3x3 convolution layers were found.')

    print(f'found {len(layers)} depthwise 3x3 layers:')
    for name, _ in layers:
        print(f'  {name}')

    rng = random.Random(args.seed)
    layer_results = {}

    for name, module in layers:
        scores = compute_channel_scores(module.weight, args.score_mode)
        masks = build_masks(scores, args.replace_k, rng)
        print_layer_summary(name, scores, masks)
        layer_results[name] = {
            'score': scores.clone(),
            'bottomk_mask': masks['bottomk_mask'].clone(),
            'topk_mask': masks['topk_mask'].clone(),
            'randomk_mask': masks['randomk_mask'].clone(),
            'channel_count': int(scores.numel()),
        }

    pth_path, summary_path, csv_path = save_results(
        args.save_dir,
        model_path,
        args.score_mode,
        args.replace_k,
        args.seed,
        layer_results,
    )

    print(f'saved to {pth_path}')
    print(f'saved to {summary_path}')
    print(f'saved to {csv_path}')


if __name__ == '__main__':
    main()
