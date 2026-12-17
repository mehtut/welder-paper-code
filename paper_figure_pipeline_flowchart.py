"""
paper_figure_pipeline_flowchart.py

Publication figure summarizing the Methods pipeline (Section 3): from raw
CMIP6/HadISD inputs, through empirical quantile mapping bias correction,
to the final bias-corrected wind hazard dataset. Intended to help a reader follow the
multi-stage pipeline described in Section 3.

Revised 2026-12-08: the daily-maximum and daily-average
products are separate branches from the point where the station target is aggregated
(each is trained, gap-filled, applied and summarized separately); HadISD wind speed is the
reported value (not computed from components); station-to-cell matching as in Section 3.2;
models vs. members distinguished.

Single-panel schematic, no data plotted -- boxes and arrows only.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

OUT_FILE = 'paper_figure_pipeline_flowchart.pdf'

INPUT_COLOR   = '#dbe9f6'
PROCESS_COLOR = '#eef2e0'
SPLIT_COLOR   = '#fdebd3'
OUTPUT_COLOR  = '#e2d6ec'

LX, RX, CW = 0.03, 0.52, 0.45          # left/right column x and width


def add_box(ax, x, y, w, h, text, facecolor, fontsize=11):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.008,rounding_size=0.015',
        linewidth=1.2, edgecolor='black', facecolor=facecolor, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fontsize, zorder=3, linespacing=1.3)
    return dict(bottom=(x + w / 2, y - 0.008), top=(x + w / 2, y + h + 0.008))


def add_arrow(ax, start, end):
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='-|>', lw=1.3, color='black',
                                shrinkA=0, shrinkB=0), zorder=1)


def main():
    fig, ax = plt.subplots(figsize=(9, 15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # --- inputs and shared preparation -------------------------------------------
    cmip6 = add_box(ax, LX, 0.925, CW, 0.06,
                    'CMIP6 daily uas/vas\n(9 CMIP6 models)', INPUT_COLOR)
    hadisd = add_box(ax, RX, 0.925, CW, 0.06,
                     'HadISD station observations\n(v3.4.3, CONUS, n = 1,819)', INPUT_COLOR)

    prep = add_box(ax, 0.06, 0.805, 0.88, 0.075,
                   'Model: wind speed = sqrt(uas² + vas²) from daily-mean components\n'
                   'Stations: reported 10 m wind speed (point values)      1980–2014',
                   PROCESS_COLOR)
    add_arrow(ax, cmip6['bottom'], (cmip6['bottom'][0], prep['top'][1]))
    add_arrow(ax, hadisd['bottom'], (hadisd['bottom'][0], prep['top'][1]))

    # --- two branches ---------------------------------------------------------------
    def branch(x, tag, label, split_text):
        b = {}
        b['split'] = add_box(ax, x, 0.69, CW, 0.065, split_text, SPLIT_COLOR)
        b['eqm'] = add_box(ax, x, 0.565, CW, 0.08,
                           'Train multiplicative EQM per member\n'
                           'and grid cell (20 quantile nodes);\n'
                           'stations matched → mapping factors', PROCESS_COLOR)
        b['gap'] = add_box(ax, x, 0.475, CW, 0.05,
                           'Gap-fill mapping factors\n(2D linear interpolation)', PROCESS_COLOR)
        b['apply'] = add_box(ax, x, 0.335, CW, 0.095,
                             'Apply to CMIP6 wind, each member:\nhistorical + SSP2-4.5/3-7.0/5-8.5\n'
                             '× warming levels 1.5/2.0/3.0/4.0°C', PROCESS_COLOR)
        b['exc'] = add_box(ax, x, 0.22, CW, 0.07,
                           'Exceedance days per year (per member)\n20 thresholds × 11 percentiles\n'
                           'interpolated across warming levels', PROCESS_COLOR, fontsize=10.5)
        b['mmm'] = add_box(ax, x, 0.105, CW, 0.07,
                           'Multi-model mean (regrid to 1°×1°;\naverage members within each model,\n'
                           'then models equally)', PROCESS_COLOR, fontsize=10.5)
        order = ['split', 'eqm', 'gap', 'apply', 'exc', 'mmm']
        for a, c in zip(order[:-1], order[1:]):
            add_arrow(ax, b[a]['bottom'], b[c]['top'])
        add_arrow(ax, (0.5, prep['bottom'][1]), b['split']['top'])
        return b

    bl = branch(LX, 'max', 'max',
                'Station daily maximum\n(daily-maximum product)')
    br = branch(RX, 'avg', 'avg',
                'Station daily mean\n(daily-average product)')

    # --- output -----------------------------------------------------------------------
    out = add_box(ax, 0.11, 0.015, 0.78, 0.055,
                  'Bias-corrected wind hazard dataset\n'
                  '(daily max = primary product, daily average = reference)',
                  OUTPUT_COLOR, fontsize=12)
    add_arrow(ax, bl['mmm']['bottom'], (out['top'][0] - 0.2, out['top'][1]))
    add_arrow(ax, br['mmm']['bottom'], (out['top'][0] + 0.2, out['top'][1]))

    legend_elements = [
        Patch(facecolor=INPUT_COLOR, edgecolor='black', label='Input data'),
        Patch(facecolor=PROCESS_COLOR, edgecolor='black', label='Processing step'),
        Patch(facecolor=SPLIT_COLOR, edgecolor='black', label='Start of separate daily max / average branch'),
        Patch(facecolor=OUTPUT_COLOR, edgecolor='black', label='Final output'),
    ]
    ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 1.005),
              ncol=2, frameon=False, fontsize=10.5, handlelength=1.5, columnspacing=1.2)

    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    boxes = [p.get_window_extent(rend) for p in ax.patches]
    for t in ax.texts:
        tb = t.get_window_extent(rend)
        host = [b for b in boxes if b.x0 <= (tb.x0+tb.x1)/2 <= b.x1 and b.y0 <= (tb.y0+tb.y1)/2 <= b.y1]
        if host:
            b = host[0]; over = max(b.x0 - tb.x0, tb.x1 - b.x1, b.y0 - tb.y0, tb.y1 - b.y1)
            print(('OVERFLOW %.0fpx' % over if over > 0 else 'ok (margin %.0fpx)' % -over), '|', t.get_text().split(chr(10))[0][:45])
    fig.savefig(OUT_FILE, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_FILE}")


if __name__ == '__main__':
    main()
