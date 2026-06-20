import csv
import json
import os


def load_json_with_comments(json_path):
    json_str = ''
    with open(json_path, 'r') as f:
        for line in f:
            json_str += line.split('//')[0] + '\n'
    return json.loads(json_str)


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_count(num):
    if num is None:
        return 'N/A'
    if num >= 1e9:
        return f'{num / 1e9:.3f}G'
    if num >= 1e6:
        return f'{num / 1e6:.3f}M'
    if num >= 1e3:
        return f'{num / 1e3:.3f}K'
    return str(num)


def normalize_profile_opt(raw_opt):
    if 'netG' in raw_opt:
        return raw_opt

    net_keys = [
        'net_type', 'in_nc', 'out_nc', 'nc', 'nb_s', 'nb_c', 'mode',
        'DW_Expand', 'FFN_Expand', 'drop_out_rate', 'n_dw3', 'dw_pattern',
        'dwconv_type', 'dw_dilation', 'group_pw', 'use_low', 'low_rank',
        'res_size'
    ]
    net_opt = {key: raw_opt[key] for key in net_keys if key in raw_opt}

    if 'in_nc' not in net_opt:
        model_name = raw_opt.get('model_name', '')
        net_opt['in_nc'] = 3 if 'color' in model_name else 1
    if 'out_nc' not in net_opt:
        net_opt['out_nc'] = net_opt['in_nc']

    return {
        'scale': raw_opt.get('scale', 1),
        'n_channels': raw_opt.get('n_channels', net_opt['in_nc']),
        'netG': net_opt,
        'datasets': raw_opt.get('datasets', {}),
        'testsets': raw_opt.get('testsets'),
        'testset_name': raw_opt.get('testset_name'),
        'model_name': raw_opt.get('model_name'),
    }


def infer_input_shape(opt, fallback_size=256):
    n_channels = opt.get('n_channels') or opt.get('netG', {}).get('in_nc', 1)

    train_dataset = opt.get('datasets', {}).get('train', {})
    if train_dataset.get('H_size') is not None:
        size = int(train_dataset['H_size'])
        return n_channels, size, size, 'train.H_size'

    gt_root = None
    if opt.get('datasets', {}).get('test', {}).get('dataroot_H'):
        gt_root = opt['datasets']['test']['dataroot_H']
    elif opt.get('testsets') and opt.get('testset_name'):
        gt_root = os.path.join(opt['testsets'], opt['testset_name'])

    if gt_root and os.path.isdir(gt_root):
        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
        for dirpath, _, filenames in os.walk(gt_root):
            for filename in sorted(filenames):
                if filename.lower().endswith(valid_exts):
                    try:
                        from PIL import Image
                    except ImportError:
                        break
                    image = Image.open(os.path.join(dirpath, filename))
                    width, height = image.size
                    return n_channels, height, width, 'first_test_image'

    return n_channels, fallback_size, fallback_size, 'fallback'


def try_external_macs(model, input_tensor):
    try:
        from thop import profile
        macs, _ = profile(model, inputs=(input_tensor,), verbose=False)
        return int(macs), 'thop'
    except Exception:
        pass

    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, input_tensor).total()
        return int(flops), 'fvcore_flops'
    except Exception:
        pass

    return None, None


def estimate_macs_lightweight(model, input_tensor):
    import torch
    import torch.nn as nn

    macs = {'total': 0}
    hooks = []

    def conv_hook(module, inputs, output):
        input_tensor_local = inputs[0]
        batch_size = input_tensor_local.shape[0]
        out_channels = output.shape[1]
        out_h = output.shape[2]
        out_w = output.shape[3]
        kernel_h, kernel_w = module.kernel_size
        in_channels = module.in_channels
        groups = module.groups
        kernel_mul = (in_channels // groups) * kernel_h * kernel_w
        macs['total'] += batch_size * out_channels * out_h * out_w * kernel_mul

    def linear_hook(module, inputs, output):
        batch = inputs[0].shape[0] if inputs[0].ndim > 1 else 1
        macs['total'] += batch * module.in_features * module.out_features

    def avgpool_hook(module, inputs, output):
        input_tensor_local = inputs[0]
        batch_size = input_tensor_local.shape[0]
        out_elements = output.numel() // batch_size
        in_h = input_tensor_local.shape[-2]
        in_w = input_tensor_local.shape[-1]
        out_h = output.shape[-2]
        out_w = output.shape[-1]
        kernel_h = max(in_h // max(out_h, 1), 1)
        kernel_w = max(in_w // max(out_w, 1), 1)
        macs['total'] += batch_size * out_elements * kernel_h * kernel_w

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, nn.AdaptiveAvgPool2d):
            hooks.append(module.register_forward_hook(avgpool_hook))

    model.eval()
    with torch.no_grad():
        _ = model(input_tensor)

    for hook in hooks:
        hook.remove()

    return int(macs['total']), 'lightweight'


def save_profile_json(path, payload):
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)


def save_profile_csv(path, payload):
    with open(path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['field', 'value'])
        for key, value in payload.items():
            writer.writerow([key, value])
