import argparse
import os

import torch

from main_test_nafnet import load_json_with_comments
from utils import utils_profile


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, required=True, help='Path to a test option JSON file.')
    parser.add_argument('--height', type=int, default=None, help='Optional input height override.')
    parser.add_argument('--width', type=int, default=None, help='Optional input width override.')
    parser.add_argument('--in_ch', type=int, default=None, help='Optional input channel override.')
    parser.add_argument('--output_json', type=str, default=None, help='Optional path to save profile summary as json.')
    parser.add_argument('--output_csv', type=str, default=None, help='Optional path to save profile summary as csv.')
    parser.add_argument('--device', type=str, default='cpu', help='Device for profiling, e.g. cpu or cuda.')
    return parser.parse_args()


def build_model_from_test_opt(opt):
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
        n_dw3=opt.get('n_dw3', None),
        dw_pattern=opt.get('dw_pattern', None),
        dwconv_type=opt.get('dwconv_type', 'default'),
        dw_dilation=opt.get('dw_dilation', 1),
        group_pw=opt.get('group_pw', 1),
        use_low=opt.get('use_low', False),
        low_rank=opt.get('low_rank', None),
    )

    if net_type == 'nafnet':
        from models.network_nafnet import NAFNet as net
        model = net(**common_kwargs)
    elif net_type == 'nafnet_r':
        from models.network_nafnet_r import NAFNet as net
        model = net(res_size=opt.get('res_size', 8), **common_kwargs)
    else:
        raise ValueError(f'Unsupported net_type for profiling: {net_type}')

    return model, n_channels


def main():
    args = parse_args()
    opt = load_json_with_comments(args.opt)

    model, inferred_in_ch = build_model_from_test_opt(opt)
    model = model.to(args.device)

    input_h = args.height if args.height is not None else 256
    input_w = args.width if args.width is not None else 256
    input_c = args.in_ch if args.in_ch is not None else inferred_in_ch

    input_tensor = torch.randn(1, input_c, input_h, input_w, device=args.device)

    total_params, trainable_params = utils_profile.count_parameters(model)

    macs, macs_source = utils_profile.try_external_macs(model, input_tensor)
    if macs is None:
        macs, macs_source = utils_profile.estimate_macs_lightweight(model, input_tensor)
        macs_note = 'External FLOPs dependency not found. Using lightweight MAC estimator for Conv2d/Linear/AdaptiveAvgPool2d.'
    else:
        macs_note = f'MACs/FLOPs estimated with {macs_source}.'

    payload = {
        'opt_path': args.opt,
        'model_name': model.__class__.__name__,
        'net_type': opt.get('net_type', 'nafnet'),
        'input_shape': [1, input_c, input_h, input_w],
        'input_size_source': 'cli_override' if args.height is not None or args.width is not None or args.in_ch is not None else 'default_256',
        'total_params': total_params,
        'trainable_params': trainable_params,
        'macs': macs,
        'macs_source': macs_source,
        'note': macs_note,
    }

    print(f"Model name       : {payload['model_name']}")
    print(f"Net type         : {payload['net_type']}")
    print(f"Input shape      : {payload['input_shape']}")
    print(f"Input size source: {payload['input_size_source']}")
    print(f"Total params     : {total_params} ({utils_profile.format_count(total_params)})")
    print(f"Trainable params : {trainable_params} ({utils_profile.format_count(trainable_params)})")
    print(f"MACs/FLOPs       : {macs} ({utils_profile.format_count(macs)})")
    print(f"MACs source      : {macs_source}")
    print(f"Note             : {macs_note}")

    if args.output_json:
        output_dir = os.path.dirname(args.output_json)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        utils_profile.save_profile_json(args.output_json, payload)
        print(f'Saved profile json: {args.output_json}')

    if args.output_csv:
        output_dir = os.path.dirname(args.output_csv)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        utils_profile.save_profile_csv(args.output_csv, payload)
        print(f'Saved profile csv: {args.output_csv}')


if __name__ == '__main__':
    main()
