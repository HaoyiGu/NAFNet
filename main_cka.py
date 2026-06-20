import argparse
import csv
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import torch

from main_test_nafnet import load_json_with_comments
from utils import utils_image as util


BODY_BLOCK_PATTERN = re.compile(r'^body\.\d+$')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, required=True, help='Path to test_nafnet.json.')
    parser.add_argument('--model_path', type=str, default=None, help='Optional checkpoint override.')
    parser.add_argument('--max_images', type=int, default=None, help='Optional cap on number of test images.')
    parser.add_argument('--feature_mode', type=str, default='flatten', choices=['flatten', 'gap', 'subsample'],
                        help='Feature vectorization mode. Default keeps spatial information.')
    parser.add_argument('--subsample_stride', type=int, default=2, help='Stride for feature_mode=subsample.')
    parser.add_argument('--output_dir', type=str, default=None, help='Optional output directory override.')
    parser.add_argument('--device', type=str, default=None, help='Optional device override, e.g. cpu or cuda.')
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
        raise ValueError(f'Unsupported net_type for CKA: {net_type}')

    return model, n_channels


def infer_model_path(opt, override_path=None):
    if override_path is not None:
        return override_path
    if opt.get('model_path') is not None:
        return opt['model_path']
    return os.path.join(opt.get('model_pool', 'model_zoo'), opt['model_name'] + '.pth')


def infer_output_dir(opt, model_path, override_dir=None):
    if override_dir is not None:
        return override_dir
    result_name = opt['testset_name'] + '_' + opt['model_name']
    ckpt_name = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join(opt.get('results', 'results'), result_name, f'cka_{ckpt_name}')


def register_feature_collectors(model, net_type, feature_store):
    handles = []
    restore_items = []

    if net_type == 'nafnet':
        for name, module in model.named_modules():
            if BODY_BLOCK_PATTERN.match(name):
                def make_hook(block_name):
                    def hook(_, __, output):
                        output_cpu = output.detach().cpu()
                        for i in range(output_cpu.size(0)):
                            feature_store[block_name].append(output_cpu[i].clone())
                    return hook
                handles.append(module.register_forward_hook(make_hook(name)))
    else:
        for name, module in model.named_modules():
            if BODY_BLOCK_PATTERN.match(name):
                original_forward_res = module.forward_res

                def make_wrapped(block_name, original_fn):
                    def wrapped(inp):
                        output = original_fn(inp)
                        output_cpu = output.detach().cpu()
                        for i in range(output_cpu.size(0)):
                            feature_store[block_name].append(output_cpu[i].clone())
                        return output
                    return wrapped

                module.forward_res = make_wrapped(name, original_forward_res)
                restore_items.append((module, original_forward_res))

    return handles, restore_items


def cleanup_feature_collectors(handles, restore_items):
    for handle in handles:
        handle.remove()
    for module, original_forward_res in restore_items:
        module.forward_res = original_forward_res


def center_crop_to_shape(tensor, target_h, target_w):
    _, h, w = tensor.shape
    start_h = max((h - target_h) // 2, 0)
    start_w = max((w - target_w) // 2, 0)
    return tensor[:, start_h:start_h + target_h, start_w:start_w + target_w]


def vectorize_layer_features(layer_name, tensors, feature_mode, subsample_stride):
    processed = []
    spatial_shapes = []

    for tensor in tensors:
        current = tensor.float()
        if feature_mode == 'gap':
            processed.append(current.mean(dim=(-2, -1)).reshape(-1))
            continue

        if feature_mode == 'subsample':
            current = current[:, ::subsample_stride, ::subsample_stride]

        spatial_shapes.append((current.shape[-2], current.shape[-1]))
        processed.append(current)

    crop_note = None
    if feature_mode in ('flatten', 'subsample'):
        min_h = min(shape[0] for shape in spatial_shapes)
        min_w = min(shape[1] for shape in spatial_shapes)
        max_h = max(shape[0] for shape in spatial_shapes)
        max_w = max(shape[1] for shape in spatial_shapes)

        if min_h != max_h or min_w != max_w:
            crop_note = f'{layer_name}: variable feature sizes {spatial_shapes}, center-cropping to ({min_h}, {min_w})'

        vectors = [center_crop_to_shape(tensor, min_h, min_w).reshape(-1) for tensor in processed]
    else:
        vectors = processed

    feature_matrix = torch.stack(vectors, dim=0)
    return feature_matrix, crop_note


def center_gram(gram):
    row_mean = gram.mean(dim=1, keepdim=True)
    col_mean = gram.mean(dim=0, keepdim=True)
    overall_mean = gram.mean()
    return gram - row_mean - col_mean + overall_mean


def linear_cka(feature_x, feature_y):
    gram_x = center_gram(feature_x @ feature_x.t())
    gram_y = center_gram(feature_y @ feature_y.t())
    hsic = torch.sum(gram_x * gram_y)
    norm_x = torch.sqrt(torch.sum(gram_x * gram_x))
    norm_y = torch.sqrt(torch.sum(gram_y * gram_y))
    return (hsic / (norm_x * norm_y + 1e-8)).item()


def save_matrix_csv(path, layer_names, matrix):
    with open(path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['layer_name'] + layer_names)
        for idx, layer_name in enumerate(layer_names):
            writer.writerow([layer_name] + [float(v) for v in matrix[idx]])


def save_heatmap(path, layer_names, matrix, title):
    plt.figure(figsize=(10, 8))
    plt.imshow(matrix, cmap='viridis', vmin=0.0, vmax=1.0)
    plt.colorbar()
    plt.xticks(range(len(layer_names)), layer_names, rotation=90)
    plt.yticks(range(len(layer_names)), layer_names)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def main():
    args = parse_args()
    opt = load_json_with_comments(args.opt)

    model, n_channels = build_model_from_test_opt(opt)
    model_path = infer_model_path(opt, args.model_path)
    device = torch.device(args.device if args.device is not None else ('cuda' if torch.cuda.is_available() else 'cpu'))

    model.load_state_dict(torch.load(model_path, map_location='cpu'), strict=True)
    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    feature_store = {}
    layer_names = []
    for name, _ in model.named_modules():
        if BODY_BLOCK_PATTERN.match(name):
            feature_store[name] = []
            layer_names.append(name)

    handles, restore_items = register_feature_collectors(model, opt.get('net_type', 'nafnet'), feature_store)

    l_path = os.path.join(opt['testsets'], opt['testset_name'])
    image_paths = util.get_image_paths(l_path)
    if args.max_images is not None:
        image_paths = image_paths[:args.max_images]

    try:
        with torch.no_grad():
            for image_path in image_paths:
                img_l = util.imread_uint(image_path, n_channels=n_channels)
                img_l = util.uint2single(img_l)
                if opt.get('need_degradation', True):
                    np.random.seed(seed=0)
                    img_l += np.random.normal(0, opt.get('noise_level_img', 25) / 255.0, img_l.shape)
                img_l = util.single2tensor4(img_l).to(device)
                _ = model(img_l)
    finally:
        cleanup_feature_collectors(handles, restore_items)

    feature_matrices = {}
    crop_notes = []
    for layer_name in layer_names:
        if not feature_store[layer_name]:
            raise RuntimeError(f'No features were collected for layer {layer_name}')
        feature_matrix, crop_note = vectorize_layer_features(
            layer_name,
            feature_store[layer_name],
            args.feature_mode,
            args.subsample_stride
        )
        feature_matrices[layer_name] = feature_matrix
        if crop_note is not None:
            crop_notes.append(crop_note)

    num_layers = len(layer_names)
    cka_matrix = np.zeros((num_layers, num_layers), dtype=np.float32)
    for i, layer_i in enumerate(layer_names):
        for j, layer_j in enumerate(layer_names):
            cka_matrix[i, j] = linear_cka(feature_matrices[layer_i], feature_matrices[layer_j])

    output_dir = infer_output_dir(opt, model_path, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    matrix_npy_path = os.path.join(output_dir, 'cka_matrix.npy')
    matrix_csv_path = os.path.join(output_dir, 'cka_matrix.csv')
    heatmap_png_path = os.path.join(output_dir, 'cka_heatmap.png')
    np.save(matrix_npy_path, cka_matrix)
    save_matrix_csv(matrix_csv_path, layer_names, cka_matrix)
    save_heatmap(
        heatmap_png_path,
        layer_names,
        cka_matrix,
        title=f'Linear CKA ({opt.get("model_name", "model")})'
    )

    print(f'Checkpoint: {model_path}')
    print(f'Images used: {len(image_paths)}')
    print(f'Feature mode: {args.feature_mode}')
    if args.feature_mode == 'subsample':
        print(f'Subsample stride: {args.subsample_stride}')
    print(f'Saved CKA matrix npy: {matrix_npy_path}')
    print(f'Saved CKA matrix csv: {matrix_csv_path}')
    print(f'Saved CKA heatmap: {heatmap_png_path}')


if __name__ == '__main__':
    main()
