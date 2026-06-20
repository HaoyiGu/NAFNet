import os.path
import logging
import argparse
import json
import csv

import numpy as np
from collections import OrderedDict

import torch

from utils import utils_logger
from utils import utils_model
from utils import utils_image as util
from utils import utils_lpips


'''
# --------------------------------------------
# Testing code for NAFNet ablation study
# Based on KAIR's main_test_dncnn.py
# --------------------------------------------
# Usage example:
#   python main_test_nafnet.py \
#       --model_name nafnet25_or \
#       --mode SC \
#       --nb_s 20 \
#       --nb_c 20 \
#       --testset_name bsd68 \
#       --noise_level_img 25
# --------------------------------------------
'''


def load_json_with_comments(json_path):
    json_str = ''
    with open(json_path, 'r') as f:
        for line in f:
            json_str += line.split('//')[0] + '\n'
    return json.loads(json_str)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('true', '1', 'yes', 'y', 'on'):
        return True
    if value in ('false', '0', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError(f'Invalid boolean value: {value}')


def main():

    # ----------------------------------------
    # Preparation
    # ----------------------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt',              type=str,   default='options/test_nafnet.json',
                        help='path to a test option JSON file')
    parser.add_argument('--model_name',       type=str,   default='nafnet25_or',
                        help='model name, must match the .pth filename in model_zoo/')
    parser.add_argument('--net_type',         type=str,   default='nafnet',
                        choices=['nafnet', 'nafnet_r'],
                        help='which NAFNet variant to instantiate')
    parser.add_argument('--mode',             type=str,   default='SC',
                        choices=['SC', 'CS', 'S_C', 'C_S', 'S2C2', 'S4C4'],
                        help='block arrangement mode, must match training config')
    parser.add_argument('--nb_s',             type=int,   default=20,
                        help='number of SpatialBlocks, must match training config')
    parser.add_argument('--nb_c',             type=int,   default=20,
                        help='number of ChannelBlocks, must match training config')
    parser.add_argument('--nc',               type=int,   default=64,
                        help='number of feature channels')
    parser.add_argument('--DW_Expand',        type=int,   default=2)
    parser.add_argument('--FFN_Expand',       type=int,   default=2)
    parser.add_argument('--drop_out_rate',    type=float, default=0.)
    parser.add_argument('--n_dw3',            type=int,   default=None,
                        help='number of 3x3 depthwise channels in SpatialBlock')
    parser.add_argument('--dw_pattern',       type=str,   default=None,
                        choices=['3_1', '1_3', '3131', '3113'],
                        help='depthwise channel layout pattern')
    parser.add_argument('--dwconv_type',      type=str,   default='default',
                        choices=['default', 'asym', 'asym_serial'],
                        help='depthwise conv type for 3x3 branch')
    parser.add_argument('--dw_dilation',      type=int,   default=1,
                        help='dilation for default 3x3 depthwise conv; ignored by asym')
    parser.add_argument('--group_pw',         type=int,   default=1,
                        help='groups for block pointwise 1x1 convolutions')
    parser.add_argument('--use_low',          type=str2bool, default=False,
                        help='replace the first expansion pointwise conv in each block with low-rank projection')
    parser.add_argument('--low_rank',         type=int,   default=None,
                        help='rank for low-rank pointwise projection')
    parser.add_argument('--res_size',         type=int,   default=8,
                        help='AttnRes block size for nafnet_r')
    parser.add_argument('--testset_name',     type=str,   default='bsd68',
                        help='test set name: bsd68 | set12')
    parser.add_argument('--noise_level_img',  type=int,   default=25,
                        help='noise level: 15 | 25 | 50')
    parser.add_argument('--x8',              type=str2bool, default=False,
                        help='x8 self-ensemble to boost performance')
    parser.add_argument('--show_img',        type=str2bool, default=False,
                        help='display images during testing')
    parser.add_argument('--model_pool',      type=str,   default='model_zoo',
                        help='folder containing .pth files')
    parser.add_argument('--testsets',        type=str,   default='testsets',
                        help='root folder of test datasets')
    parser.add_argument('--results',         type=str,   default='results',
                        help='folder to save results')
    parser.add_argument('--need_degradation',type=str2bool, default=True,
                        help='add noise to test images on-the-fly')
    parser.add_argument('--model_path', type=str, default=None,
                    help='直接指定完整的 .pth 路径，指定后 model_pool 和 model_name 失效')
    parser.add_argument('--enable_lpips',     type=str2bool, default=False,
                        help='compute LPIPS in addition to PSNR/SSIM when lpips is available')
    parser.add_argument('--lpips_net',        type=str, default='alex',
                        help='LPIPS backbone name, typically alex or vgg')
    parser.add_argument('--metrics_output',   type=str, default=None,
                        help='optional path prefix for per-image metrics export; defaults to result dir')
    args = parser.parse_args()

    if args.opt is not None:
        opt = load_json_with_comments(args.opt)
        valid_keys = {action.dest for action in parser._actions}
        for key, value in opt.items():
            if key not in valid_keys:
                raise ValueError(f'Unknown key "{key}" in test option file: {args.opt}')
            setattr(args, key, value)

    # ----------------------------------------
    # derived settings
    # ----------------------------------------
    n_channels   = 3 if 'color' in args.model_name else 1
    result_name  = args.testset_name + '_' + args.model_name
    if args.model_path is not None:
        model_path = args.model_path
    else:
        model_path = os.path.join(args.model_pool, args.model_name + '.pth')
    L_path = os.path.join(args.testsets, args.testset_name)
    H_path = L_path
    E_path = os.path.join(args.results, result_name)
    util.mkdir(E_path)

    if H_path == L_path:
        args.need_degradation = True

    # ----------------------------------------
    # logger
    # ----------------------------------------
    logger_name = result_name
    utils_logger.logger_info(logger_name,
                             log_path=os.path.join(E_path, logger_name + '.log'))
    logger = logging.getLogger(logger_name)
    logger.info('model: {}  |  net_type: {}  |  mode: {}  |  nb_s: {}  |  nb_c: {}  |  sigma: {}'.format(
        args.model_name, args.net_type, args.mode, args.nb_s, args.nb_c, args.noise_level_img))

    need_H = H_path is not None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ----------------------------------------
    # load model
    # ----------------------------------------
    if args.net_type == 'nafnet':
        from models.network_nafnet import NAFNet as net
    else:
        from models.network_nafnet_r import NAFNet as net

    common_kwargs = dict(
        in_nc=n_channels,
        out_nc=n_channels,
        nc=args.nc,
        nb_s=args.nb_s,
        nb_c=args.nb_c,
        mode=args.mode,
        DW_Expand=args.DW_Expand,
        FFN_Expand=args.FFN_Expand,
        drop_out_rate=args.drop_out_rate,
        n_dw3=args.n_dw3,
        dw_pattern=args.dw_pattern,
        dwconv_type=args.dwconv_type,
        dw_dilation=args.dw_dilation,
        group_pw=args.group_pw,
        use_low=args.use_low,
        low_rank=args.low_rank,
    )

    if args.net_type == 'nafnet':
        model = net(**common_kwargs)
    else:
        model = net(res_size=args.res_size, **common_kwargs)

    model.load_state_dict(torch.load(model_path), strict=True)
    model.eval()
    for _, v in model.named_parameters():
        v.requires_grad = False
    model = model.to(device)

    logger.info('Model path: {:s}'.format(model_path))
    n_params = sum(p.numel() for p in model.parameters())
    logger.info('Params number: {:,d}'.format(n_params))

    # ----------------------------------------
    # test
    # ----------------------------------------
    test_results = OrderedDict()
    test_results['psnr'] = []
    test_results['ssim'] = []
    test_results['lpips'] = []
    per_image_metrics = []

    lpips_model = None
    if args.enable_lpips:
        lpips_model = utils_lpips.load_lpips_model(args.lpips_net, device=device)
        logger.info('LPIPS enabled with backbone: %s', args.lpips_net)
        logger.info('Grayscale images are replicated to 3 channels for LPIPS evaluation.')

    L_paths = util.get_image_paths(L_path)
    H_paths = util.get_image_paths(H_path) if need_H else None

    for idx, img in enumerate(L_paths):

        # ------------------------------------
        # (1) load & degrade img_L
        # ------------------------------------
        img_name, ext = os.path.splitext(os.path.basename(img))
        img_L = util.imread_uint(img, n_channels=n_channels)
        img_L = util.uint2single(img_L)

        if args.need_degradation:
            np.random.seed(seed=0)  # fixed seed for reproducibility
            img_L += np.random.normal(0, args.noise_level_img / 255., img_L.shape)

        if args.show_img:
            util.imshow(util.single2uint(img_L),
                        title='Noisy image (sigma={})'.format(args.noise_level_img))

        img_L = util.single2tensor4(img_L).to(device)

        # ------------------------------------
        # (2) inference
        # ------------------------------------
        if not args.x8:
            img_E = model(img_L)
        else:
            img_E = utils_model.test_mode(model, img_L, mode=3)

        img_E = util.tensor2uint(img_E)

        # ------------------------------------
        # (3) metrics & save
        # ------------------------------------
        if need_H:
            img_H = util.imread_uint(H_paths[idx], n_channels=n_channels).squeeze()

            psnr = util.calculate_psnr(img_E, img_H, border=0)
            ssim = util.calculate_ssim(img_E, img_H, border=0)
            lpips_value = None
            if lpips_model is not None:
                img_e_for_lpips = img_E if img_E.ndim == 3 else img_E[:, :, None]
                img_h_for_lpips = img_H if img_H.ndim == 3 else img_H[:, :, None]
                lpips_value = utils_lpips.calculate_lpips(lpips_model, img_e_for_lpips, img_h_for_lpips, device=device)

            test_results['psnr'].append(psnr)
            test_results['ssim'].append(ssim)
            if lpips_value is not None:
                test_results['lpips'].append(lpips_value)
                logger.info('{:s} - PSNR: {:.2f} dB; SSIM: {:.4f}; LPIPS: {:.6f}'.format(
                    img_name + ext, psnr, ssim, lpips_value))
            else:
                logger.info('{:s} - PSNR: {:.2f} dB; SSIM: {:.4f}'.format(
                    img_name + ext, psnr, ssim))

            per_image_metrics.append({
                'image_name': img_name + ext,
                'psnr': psnr,
                'ssim': ssim,
                'lpips': lpips_value,
                'model_name': args.model_name,
                'checkpoint': model_path,
                'testset_name': args.testset_name,
            })

            if args.show_img:
                util.imshow(np.concatenate([img_E, img_H], axis=1),
                            title='Estimated / Ground-truth')

        util.imsave(img_E, os.path.join(E_path, img_name + ext))

    # ----------------------------------------
    # summary
    # ----------------------------------------
    if need_H:
        ave_psnr = sum(test_results['psnr']) / len(test_results['psnr'])
        ave_ssim = sum(test_results['ssim']) / len(test_results['ssim'])
        if test_results['lpips']:
            ave_lpips = sum(test_results['lpips']) / len(test_results['lpips'])
            logger.info('Average Metrics - {} - PSNR: {:.2f} dB; SSIM: {:.4f}; LPIPS: {:.6f}'.format(
                result_name, ave_psnr, ave_ssim, ave_lpips))
        else:
            ave_lpips = None
            logger.info('Average PSNR/SSIM - {} - PSNR: {:.2f} dB; SSIM: {:.4f}'.format(
                result_name, ave_psnr, ave_ssim))

        metrics_base = args.metrics_output or os.path.join(E_path, result_name + '_metrics')
        metrics_json_path = metrics_base + '.json'
        metrics_csv_path = metrics_base + '.csv'

        summary_payload = {
            'model_name': args.model_name,
            'checkpoint': model_path,
            'testset_name': args.testset_name,
            'average_psnr': ave_psnr,
            'average_ssim': ave_ssim,
            'average_lpips': ave_lpips,
            'images': per_image_metrics,
        }
        with open(metrics_json_path, 'w') as f:
            json.dump(summary_payload, f, indent=2)
        with open(metrics_csv_path, 'w', newline='') as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=['image_name', 'psnr', 'ssim', 'lpips', 'model_name', 'checkpoint', 'testset_name']
            )
            writer.writeheader()
            for row in per_image_metrics:
                writer.writerow(row)
        logger.info('Saved metrics json: %s', metrics_json_path)
        logger.info('Saved metrics csv: %s', metrics_csv_path)


if __name__ == '__main__':
    main()
