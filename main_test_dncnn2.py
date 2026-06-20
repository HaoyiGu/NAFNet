import os
import json
import csv
import logging
import argparse

import numpy as np
from collections import OrderedDict

import torch

from utils import utils_logger
from utils import utils_model
from utils import utils_image as util
from utils.utils_bnorm import merge_bn, tidy_sequential


DEFAULT_TESTSETS = ['set12', 'bsd68', 'urban100']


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


def parse_testset_names(value):
    if value is None:
        return None
    if isinstance(value, list):
        return value
    return [item.strip() for item in value.split(',') if item.strip()]


def build_model(args, device):
    from models.network_dncnn import DnCNN as net

    model = net(
        in_nc=args.in_nc,
        out_nc=args.out_nc,
        nc=args.nc,
        nb=args.nb,
        act_mode=args.act_mode,
    )

    if getattr(args, 'merge_bn', False):
        merge_bn(model)
        tidy_sequential(model)

    state_dict = torch.load(args.model_path, map_location='cpu')
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        model_keys = list(model.state_dict().keys())[:12]
        ckpt_keys = list(state_dict.keys())[:12]
        raise RuntimeError(
            'Failed to load checkpoint.\n'
            f'model_path: {args.model_path}\n'
            f'act_mode: {args.act_mode}\n'
            f'merge_bn: {getattr(args, "merge_bn", False)}\n'
            f'first model keys: {model_keys}\n'
            f'first checkpoint keys: {ckpt_keys}\n'
            f'original error: {exc}'
        ) from exc

    model.eval()
    for _, param in model.named_parameters():
        param.requires_grad = False
    return model.to(device)


def resolve_model_path(args):
    if args.model_path:
        return args.model_path
    return os.path.join(args.model_pool, args.model_name + '.pth')


def run_single_testset(args, model, device, testset_name):
    result_name = f'{testset_name}_{args.model_name}'
    l_path = os.path.join(args.testsets, testset_name)
    h_path = l_path
    e_path = os.path.join(args.results, result_name)
    util.mkdir(e_path)

    logger_name = result_name
    utils_logger.logger_info(
        logger_name,
        log_path=os.path.join(e_path, logger_name + '.log')
    )
    logger = logging.getLogger(logger_name)

    logger.info('Model path: %s', args.model_path)
    logger.info('Testing %s | sigma=%s', testset_name, args.noise_level_img)

    l_paths = util.get_image_paths(l_path)
    h_paths = util.get_image_paths(h_path)

    test_results = OrderedDict(psnr=[], ssim=[])
    per_image_metrics = []

    for idx, img_path in enumerate(l_paths):
        img_name, ext = os.path.splitext(os.path.basename(img_path))

        img_l = util.imread_uint(img_path, n_channels=args.in_nc)
        img_l = util.uint2single(img_l)

        if args.need_degradation:
            np.random.seed(seed=0)
            img_l += np.random.normal(0, args.noise_level_img / 255., img_l.shape)

        if args.show_img:
            util.imshow(
                util.single2uint(img_l),
                title=f'Noisy image (sigma={args.noise_level_img})'
            )

        img_l = util.single2tensor4(img_l).to(device)

        if not args.x8:
            img_e = model(img_l)
        else:
            img_e = utils_model.test_mode(model, img_l, mode=3)

        img_e = util.tensor2uint(img_e)
        img_h = util.imread_uint(h_paths[idx], n_channels=args.in_nc).squeeze()

        psnr = util.calculate_psnr(img_e, img_h, border=0)
        ssim = util.calculate_ssim(img_e, img_h, border=0)
        test_results['psnr'].append(psnr)
        test_results['ssim'].append(ssim)

        logger.info('%s - PSNR: %.2f dB; SSIM: %.4f', img_name + ext, psnr, ssim)

        if args.show_img:
            util.imshow(
                np.concatenate([img_e, img_h], axis=1),
                title='Estimated / Ground-truth'
            )

        util.imsave(img_e, os.path.join(e_path, img_name + ext))

        per_image_metrics.append({
            'image_name': img_name + ext,
            'psnr': psnr,
            'ssim': ssim,
            'model_name': args.model_name,
            'checkpoint': args.model_path,
            'testset_name': testset_name,
        })

    ave_psnr = sum(test_results['psnr']) / len(test_results['psnr'])
    ave_ssim = sum(test_results['ssim']) / len(test_results['ssim'])
    logger.info(
        'Average PSNR/SSIM - %s - PSNR: %.2f dB; SSIM: %.4f',
        result_name,
        ave_psnr,
        ave_ssim,
    )

    metrics_base = os.path.join(e_path, result_name + '_metrics')
    with open(metrics_base + '.json', 'w') as f:
        json.dump({
            'model_name': args.model_name,
            'checkpoint': args.model_path,
            'testset_name': testset_name,
            'average_psnr': ave_psnr,
            'average_ssim': ave_ssim,
            'images': per_image_metrics,
        }, f, indent=2)

    with open(metrics_base + '.csv', 'w', newline='') as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=['image_name', 'psnr', 'ssim', 'model_name', 'checkpoint', 'testset_name']
        )
        writer.writeheader()
        for row in per_image_metrics:
            writer.writerow(row)

    return {
        'testset_name': testset_name,
        'result_name': result_name,
        'average_psnr': ave_psnr,
        'average_ssim': ave_ssim,
        'num_images': len(per_image_metrics),
        'result_dir': e_path,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default='options/test_dncnn.json',
                        help='path to a test option JSON file')
    parser.add_argument('--model_name', type=str, default='dncnn50')
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--in_nc', type=int, default=1)
    parser.add_argument('--out_nc', type=int, default=1)
    parser.add_argument('--nc', type=int, default=64)
    parser.add_argument('--nb', type=int, default=17)
    parser.add_argument('--act_mode', type=str, default='BR')
    parser.add_argument('--merge_bn', type=str2bool, default=False)
    parser.add_argument('--merge_bn_startpoint', type=int, default=400000)
    parser.add_argument('--noise_level_img', type=int, default=50)
    parser.add_argument('--x8', type=str2bool, default=False)
    parser.add_argument('--show_img', type=str2bool, default=False)
    parser.add_argument('--model_pool', type=str, default='model_zoo')
    parser.add_argument('--testsets', type=str, default='testsets')
    parser.add_argument('--results', type=str, default='results')
    parser.add_argument('--need_degradation', type=str2bool, default=True)
    parser.add_argument('--testset_name', type=str, default='set12')
    parser.add_argument('--testset_names', type=str, default=None,
                        help='comma separated testset names; defaults to set12,bsd68,urban100')
    args = parser.parse_args()

    if args.opt is not None:
        opt = load_json_with_comments(args.opt)
        valid_keys = {action.dest for action in parser._actions}
        for key, value in opt.items():
            if key not in valid_keys:
                continue
            setattr(args, key, value)

    args.model_path = resolve_model_path(args)
    testset_names = parse_testset_names(args.testset_names) or DEFAULT_TESTSETS

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(args, device)

    summary_dir = os.path.join(
        args.results,
        f'multi_{args.model_name}_sigma{args.noise_level_img}'
    )
    util.mkdir(summary_dir)

    summary_logger_name = f'multi_{args.model_name}_summary'
    utils_logger.logger_info(
        summary_logger_name,
        log_path=os.path.join(summary_dir, summary_logger_name + '.log')
    )
    summary_logger = logging.getLogger(summary_logger_name)
    summary_logger.info('Model path: %s', args.model_path)
    summary_logger.info('Testsets: %s', ', '.join(testset_names))
    summary_logger.info('Params number: %d', sum(p.numel() for p in model.parameters()))

    dataset_summaries = []
    for testset_name in testset_names:
        dataset_summaries.append(
            run_single_testset(args, model, device, testset_name)
        )

    overall_psnr = sum(item['average_psnr'] for item in dataset_summaries) / len(dataset_summaries)
    overall_ssim = sum(item['average_ssim'] for item in dataset_summaries) / len(dataset_summaries)

    summary_payload = {
        'model_name': args.model_name,
        'checkpoint': args.model_path,
        'noise_level_img': args.noise_level_img,
        'datasets': dataset_summaries,
        'overall_average_psnr': overall_psnr,
        'overall_average_ssim': overall_ssim,
    }

    summary_json_path = os.path.join(summary_dir, 'summary.json')
    summary_csv_path = os.path.join(summary_dir, 'summary.csv')

    with open(summary_json_path, 'w') as f:
        json.dump(summary_payload, f, indent=2)

    with open(summary_csv_path, 'w', newline='') as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=['testset_name', 'result_name', 'average_psnr', 'average_ssim', 'num_images', 'result_dir']
        )
        writer.writeheader()
        for row in dataset_summaries:
            writer.writerow(row)

    summary_logger.info('Overall average PSNR: %.2f dB', overall_psnr)
    summary_logger.info('Overall average SSIM: %.4f', overall_ssim)
    summary_logger.info('Saved summary json: %s', summary_json_path)
    summary_logger.info('Saved summary csv: %s', summary_csv_path)


if __name__ == '__main__':
    main()
