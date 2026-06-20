import argparse
import torch
import time
from thop import profile

from main_test_nafnet import load_json_with_comments


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default='options/test_nafnet.json', help='Path to a test option JSON file.')
    parser.add_argument('--height', type=int, default=None, help='Optional input height override.')
    parser.add_argument('--width', type=int, default=None, help='Optional input width override.')
    parser.add_argument('--in_ch', type=int, default=None, help='Optional input channel override.')
    parser.add_argument('--device', type=str, default='cuda', help='Device for profiling, e.g. cpu or cuda.')
    return parser.parse_args()


def build_model_from_test_opt(opt):
    net_opt = opt.get('netG', opt)
    model_name = opt.get('model_name', opt.get('task', ''))
    n_channels = net_opt.get('in_nc', opt.get('n_channels', 3 if 'color' in model_name else 1))
    net_type = net_opt.get('net_type', 'nafnet')

    common_kwargs = dict(
        in_nc=n_channels,
        out_nc=net_opt.get('out_nc', n_channels),
        nc=net_opt.get('nc', 64),
        nb_s=net_opt.get('nb_s', 20),
        nb_c=net_opt.get('nb_c', 20),
        mode=net_opt.get('mode', 'SC'),
        DW_Expand=net_opt.get('DW_Expand', 2),
        FFN_Expand=net_opt.get('FFN_Expand', 2),
        drop_out_rate=net_opt.get('drop_out_rate', 0.0),
        n_dw3=net_opt.get('n_dw3', None),
        dw_pattern=net_opt.get('dw_pattern', None),
        dwconv_type=net_opt.get('dwconv_type', 'default'),
        dw_dilation=net_opt.get('dw_dilation', 1),
        group_pw=net_opt.get('group_pw', 1),
        use_low=net_opt.get('use_low', False),
        low_rank=net_opt.get('low_rank', None),
    )

    if net_type == 'nafnet':
        from models.network_nafnet import NAFNet as Net
        model = Net(**common_kwargs)
    elif net_type == 'nafnet_r':
        from models.network_nafnet_r import NAFNet as Net
        model = Net(res_size=net_opt.get('res_size', 8), **common_kwargs)
    elif net_type == 'dncnn':
        from models.network_dncnn import DnCNN as Net
        model = Net(
            in_nc=n_channels,
            out_nc=net_opt.get('out_nc', n_channels),
            nc=net_opt.get('nc', 64),
            nb=net_opt.get('nb', 17),
            act_mode=net_opt.get('act_mode', 'BR'),
        )
    else:
        raise ValueError(f'Unsupported net_type for profiling: {net_type}')

    return model, n_channels


def main():
    args = parse_args()
    opt = load_json_with_comments(args.opt)

    net, inferred_in_ch = build_model_from_test_opt(opt)
    net = net.to(args.device)
    net.eval()

    input_h = args.height if args.height is not None else 256
    input_w = args.width if args.width is not None else 256
    input_c = args.in_ch if args.in_ch is not None else inferred_in_ch

    inp = torch.randn(1, input_c, input_h, input_w).to(args.device)

    if args.device.startswith('cuda'):
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    time1 = time.time()
    with torch.no_grad():
        out = net(inp)
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    time2 = time.time()

    print(f"Model runtime: {time2 - time1} seconds")
    print(out.shape)

    flops, params = profile(net, inputs=(inp,), verbose=False)
    print(f"MAC: {flops / 10 ** 9:.3f}G")
    print(f"Params: {params / 10 ** 6:.3f}M")


if __name__ == '__main__':
    main()
