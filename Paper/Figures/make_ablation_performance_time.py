"""Render the two shared ablation plots without in-figure titles or notes.

The paper data snapshot records each numerical update and its source in its
provenance field. Titles and timing-scope notes belong to the paper.
Run this file to refresh both SVG and PNG assets without editing manuscripts.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
FIGURE_NAMES = {
    '303to304': 'Figure_7_Ablation_Performance_Time',
    '304to303': 'Figure_8_Ablation_Performance_Time_304to303',
}


def render_ablation_figures(scores, times, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10,
                         'svg.fonttype': 'none', 'axes.linewidth': .8})
    for direction, name in FIGURE_NAMES.items():
        values = np.asarray(scores[direction])
        assert values.shape == (5, 2)
        assert len(times[direction]) == 4
        fig, ax = plt.subplots(figsize=(9, 4.2))
        # The lower strip holds a right-aligned, single-row legend. Keeping it
        # outside the axes avoids hiding bars, numerical labels, or the T4 N/A.
        fig.subplots_adjust(left=.08, right=.91, bottom=.21, top=.97)
        ax_time = ax.twinx()
        x = np.arange(5)
        width = .23
        colors = ['#123C69', '#347FC4', '#A6CDE8']
        labels = []
        for j in range(2):
            bars = ax.bar(x + (j - 1) * width, values[:, j], width,
                          color=colors[j], zorder=3)
            for i, (bar, value) in enumerate(zip(bars, values[:, j])):
                padding = 15 if (abs(values[i, 0] - values[i, 1]) < 5
                                 and value == max(values[i])) else 3
                labels.append(ax.annotate(
                    f'{value:.2f}', (bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, padding), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8.5))
        bars = ax_time.bar(x[:4] + width,
                           [t['mean'] for t in times[direction]], width,
                           color=colors[2], zorder=3)
        labels.extend(ax_time.bar_label(
            bars, labels=[f"{t['mean']:.2f}" for t in times[direction]],
            padding=3, fontsize=8.5))
        na_label = ax_time.text(
            4 + width, 12, 'N/A', ha='center', va='bottom', fontsize=7.5,
            color='#36586D',
            bbox=dict(boxstyle='round,pad=.22', facecolor=colors[2], edgecolor='none'))
        ax.set_xticks(x, ['T0', 'T1', 'T2', 'T3', 'T4'])
        ax.set_xlim(-.6, 4.6)
        ax.set_ylim(0, 105)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel('Score (%)')
        ax.set_xlabel('Ablation configuration', labelpad=7)
        ax_time.set_ylim(0, 630)
        ax_time.set_yticks(range(0, 601, 120))
        ax_time.set_ylabel('Mean LLM-stage time (s)', color='#36586D', labelpad=8)
        ax_time.tick_params(axis='y', colors='#36586D')
        ax.spines[['top', 'right']].set_visible(False)
        ax_time.spines[['top', 'left', 'bottom']].set_visible(False)
        ax_time.spines['right'].set_color('#36586D')
        ax.grid(axis='y', color='#E1E6EC', lw=.6, zorder=0)
        ax.set_axisbelow(True)
        legend = fig.legend(
            handles=[Patch(facecolor=c, label=l) for c, l in zip(colors,
                     ['Mean accuracy', 'Macro-F1', 'Mean LLM-stage time'])],
            loc='lower right', bbox_to_anchor=(.91, .008), ncol=3,
            borderaxespad=0, frameon=False, fontsize=9)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [label.get_window_extent(renderer) for label in labels]
        overlaps = [(labels[i].get_text(), labels[j].get_text())
                    for i, a in enumerate(boxes)
                    for j, b in enumerate(boxes) if j > i and a.overlaps(b)]
        assert not overlaps, (direction, overlaps)
        legend_box = legend.get_window_extent(renderer)
        assert legend_box.y1 < ax.xaxis.label.get_window_extent(renderer).y0
        assert not legend_box.overlaps(na_label.get_window_extent(renderer))
        assert all(not legend_box.overlaps(box) for box in boxes)
        for box in [legend_box] + boxes:
            assert fig.bbox.contains(box.x0, box.y0)
            assert fig.bbox.contains(box.x1, box.y1)
        for ext in ['svg', 'png']:
            fig.savefig(output_dir / (name + '.' + ext), dpi=220,
                        facecolor='white', metadata={'Date': None} if ext == 'svg' else None)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    data = json.loads((HERE / 'ablation_performance_time_data.json').read_text(encoding='utf-8'))
    render_ablation_figures(data['scores'], data['timing'], args.output_dir)
    print('Updated both ablation figures; source data unchanged.')
