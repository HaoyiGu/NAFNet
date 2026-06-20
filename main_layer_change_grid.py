import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--inputs',
        type=str,
        nargs=6,
        required=True,
        help='Six layer_change_mean.csv files in display order.',
    )
    parser.add_argument(
        '--names',
        type=str,
        nargs=6,
        default=['SC', 'S_C', 'CS', 'C_S', 'S2C2', 'S40_64'],
        help='Six model names shown below subplots.',
    )
    parser.add_argument('--output', type=str, required=True, help='Output png path.')
    parser.add_argument('--ymin', type=float, default=None, help='Manual shared y-axis minimum.')
    parser.add_argument('--ymax', type=float, default=None, help='Manual shared y-axis maximum.')
    parser.add_argument('--fig_w', type=float, default=10.5, help='Figure width.')
    parser.add_argument('--fig_h', type=float, default=5.8, help='Figure height.')
    return parser.parse_args()


def read_layer_change_csv(path):
    layer_idx = []
    delta_mean = []
    delta_std = []

    with open(path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        required = {'layer_idx', 'delta_mean', 'delta_std'}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path} is missing columns: {sorted(missing)}')

        for row in reader:
            layer_idx.append(int(row['layer_idx']))
            delta_mean.append(float(row['delta_mean']))
            delta_std.append(float(row['delta_std']))

    if not layer_idx:
        raise ValueError(f'{path} contains no rows.')

    return {
        'path': path,
        'layer_idx': np.asarray(layer_idx, dtype=np.int32),
        'delta_mean': np.asarray(delta_mean, dtype=np.float32),
        'delta_std': np.asarray(delta_std, dtype=np.float32),
    }


def validate_same_layers(records):
    ref_layers = records[0]['layer_idx']
    for record in records[1:]:
        if len(record['layer_idx']) != len(ref_layers):
            raise ValueError(
                'Layer count mismatch: '
                f"{records[0]['path']} has {len(ref_layers)} layers, "
                f"{record['path']} has {len(record['layer_idx'])} layers."
            )
        if not np.array_equal(record['layer_idx'], ref_layers):
            raise ValueError(
                'Layer index mismatch between files: '
                f"{records[0]['path']} and {record['path']}."
            )


def compute_shared_ylim(records, ymin=None, ymax=None):
    if ymin is not None and ymax is not None:
        return ymin, ymax

    lower_values = []
    upper_values = []
    for record in records:
        mean = record['delta_mean']
        std = record['delta_std']
        lower_values.append(mean - std)
        upper_values.append(mean + std)

    data_min = float(np.min(np.concatenate(lower_values)))
    data_max = float(np.max(np.concatenate(upper_values)))
    padding = 0.05 * max(data_max - data_min, 1e-8)

    if ymin is None:
        ymin = data_min - padding
    if ymax is None:
        ymax = data_max + padding
    return ymin, ymax


def plot_grid(records, names, output_path, ymin, ymax, fig_w, fig_h):
    fig, axes = plt.subplots(2, 3, figsize=(fig_w, fig_h), constrained_layout=True)
    axes = axes.reshape(2, 3)

    for idx, record in enumerate(records):
        row = idx % 2
        col = idx // 2
        ax = axes[row, col]

        x = record['layer_idx']
        mean = record['delta_mean']
        std = record['delta_std']

        ax.plot(x, mean, color='#5894c8', linewidth=1.7)
        ax.fill_between(
            x,
            mean - std,
            mean + std,
            color='#97c1e7',
            alpha=0.32,
            linewidth=0,
        )

        ax.set_xlim(float(x[0]), float(x[-1]))
        ax.set_ylim(ymin, ymax)
        ax.grid(True, linestyle='--', linewidth=0.35, alpha=0.22)
        ax.tick_params(axis='both', labelsize=8, length=3, width=0.6)

        for spine in ax.spines.values():
            spine.set_linewidth(0.7)

        if col == 0:
            ax.set_ylabel(r'$\Delta_l$', fontsize=10)
        else:
            ax.set_ylabel('')

        ax.set_xlabel(names[idx], fontsize=10, labelpad=5)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    args = parse_args()
    records = [read_layer_change_csv(path) for path in args.inputs]
    validate_same_layers(records)
    ymin, ymax = compute_shared_ylim(records, args.ymin, args.ymax)
    plot_grid(records, args.names, args.output, ymin, ymax, args.fig_w, args.fig_h)
    print(f'saved to {args.output}')


if __name__ == '__main__':
    main()
