"""
paper_figure_pipeline_flowchart.py

Publication figure summarizing the Methods pipeline (Section 3): from raw
CMIP6/HadISD inputs, through empirical quantile mapping bias correction,
to the final bias-corrected wind hazard dataset. Suggested by Pete
(review comment, 2026-08-25) to help a reader follow the multi-stage
pipeline described in Section 3.

Single-panel schematic, no data plotted -- boxes and arrows only. Final
figure number TBD (depends on where the paper places it in Section 3).
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_FILE = 'paper_figure_pipeline_flowchart.pdf'

INPUT_COLOR   = '#dbe9f6'
PROCESS_COLOR = '#eef2e0'
SPLIT_COLOR   = '#fdebd3'
OUTPUT_COLOR  = '#e2d6ec'


def add_box(ax, x, y, w, h, text, facecolor, fontsize=9.5):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.012,rounding_size=0.02',
        linewidth=1.2, edgecolor='black', facecolor=facecolor, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
             fontsize=fontsize, zorder=3, linespacing=1.3)
    return x + w / 2, y, x + w / 2, y + h  # (bottom-center, top-center)


def add_arrow(ax, start, end):
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='-|>', lw=1.3, color='black',
                                 shrinkA=0, shrinkB=0), zorder=1)


def main():
    fig, ax = plt.subplots(figsize=(9, 13))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    boxes = {}

    boxes['cmip6'] = add_box(
        ax, 0.06, 0.925, 0.40, 0.06,
        'CMIP6 daily uas/vas\n(9-member ensemble)',
        INPUT_COLOR)
    boxes['hadisd'] = add_box(
        ax, 0.54, 0.925, 0.40, 0.06,
        'HadISD station observations\n(v3.4.3, CONUS, n = 1,819)',
        INPUT_COLOR)

    boxes['windspeed'] = add_box(
        ax, 0.20, 0.815, 0.60, 0.07,
        'Compute wind speed: sqrt(uas² + vas²)\nmodel grid + HadISD stations, 1980–2014',
        PROCESS_COLOR)

    boxes['eqm'] = add_box(
        ax, 0.20, 0.705, 0.60, 0.07,
        'Train multiplicative Empirical Quantile Mapping\nper grid cell / nearest station → mapping factors',
        PROCESS_COLOR)

    boxes['gapfill'] = add_box(
        ax, 0.24, 0.615, 0.52, 0.055,
        'Gap-fill mapping factors\n(2D linear interpolation)',
        PROCESS_COLOR)

    boxes['apply'] = add_box(
        ax, 0.12, 0.485, 0.76, 0.09,
        'Apply mapping factors to CMIP6 wind speed\n'
        'historical + SSP2-4.5 / SSP3-7.0 / SSP5-8.5\n'
        '× warming levels 1.5 / 2.0 / 3.0 / 4.0°C',
        SPLIT_COLOR)

    boxes['max'] = add_box(
        ax, 0.06, 0.385, 0.40, 0.06,
        'Daily maximum\nbias-corrected wind speed',
        SPLIT_COLOR)
    boxes['avg'] = add_box(
        ax, 0.54, 0.385, 0.40, 0.06,
        'Daily average\nbias-corrected wind speed',
        SPLIT_COLOR)

    boxes['exceed_max'] = add_box(
        ax, 0.06, 0.255, 0.40, 0.09,
        'Exceedance days per year\n20 thresholds × 11 percentiles\n'
        'interpolated across warming levels',
        PROCESS_COLOR)
    boxes['exceed_avg'] = add_box(
        ax, 0.54, 0.255, 0.40, 0.09,
        'Exceedance days per year\n20 thresholds × 11 percentiles\n'
        'interpolated across warming levels',
        PROCESS_COLOR)

    boxes['mmm_max'] = add_box(
        ax, 0.06, 0.135, 0.40, 0.08,
        'Multi-model mean\n(regrid to 1°×1°, average ensembles\n'
        'within model, then models equally)',
        PROCESS_COLOR)
    boxes['mmm_avg'] = add_box(
        ax, 0.54, 0.135, 0.40, 0.08,
        'Multi-model mean\n(regrid to 1°×1°, average ensembles\n'
        'within model, then models equally)',
        PROCESS_COLOR)

    boxes['output'] = add_box(
        ax, 0.16, 0.02, 0.68, 0.08,
        'Bias-corrected wind hazard dataset\n'
        '(daily max = primary product, daily average = reference)',
        OUTPUT_COLOR, fontsize=10)

    add_arrow(ax, (boxes['cmip6'][0], boxes['cmip6'][1]), (boxes['windspeed'][2], boxes['windspeed'][3]))
    add_arrow(ax, (boxes['hadisd'][0], boxes['hadisd'][1]), (boxes['windspeed'][2], boxes['windspeed'][3]))
    add_arrow(ax, (boxes['windspeed'][0], boxes['windspeed'][1]), (boxes['eqm'][2], boxes['eqm'][3]))
    add_arrow(ax, (boxes['eqm'][0], boxes['eqm'][1]), (boxes['gapfill'][2], boxes['gapfill'][3]))
    add_arrow(ax, (boxes['gapfill'][0], boxes['gapfill'][1]), (boxes['apply'][2], boxes['apply'][3]))

    add_arrow(ax, (boxes['apply'][0], boxes['apply'][1]), (boxes['max'][2], boxes['max'][3]))
    add_arrow(ax, (boxes['apply'][0], boxes['apply'][1]), (boxes['avg'][2], boxes['avg'][3]))

    add_arrow(ax, (boxes['max'][0], boxes['max'][1]), (boxes['exceed_max'][2], boxes['exceed_max'][3]))
    add_arrow(ax, (boxes['avg'][0], boxes['avg'][1]), (boxes['exceed_avg'][2], boxes['exceed_avg'][3]))

    add_arrow(ax, (boxes['exceed_max'][0], boxes['exceed_max'][1]), (boxes['mmm_max'][2], boxes['mmm_max'][3]))
    add_arrow(ax, (boxes['exceed_avg'][0], boxes['exceed_avg'][1]), (boxes['mmm_avg'][2], boxes['mmm_avg'][3]))

    add_arrow(ax, (boxes['mmm_max'][0], boxes['mmm_max'][1]), (boxes['output'][2], boxes['output'][3]))
    add_arrow(ax, (boxes['mmm_avg'][0], boxes['mmm_avg'][1]), (boxes['output'][2], boxes['output'][3]))

    fig.savefig(OUT_FILE, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_FILE}")


if __name__ == '__main__':
    main()
