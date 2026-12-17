"""Regenerate Figs. 4 and 5 and the Sec. 4.3 correlation check from the OLD or NEW outputs without touching the submitted figure files.
Usage (eConda2): python regen_figs_4_5.py {old|new}   Figures go to WELDER_revision/figures/{old|new}/"""
import sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
which = sys.argv[1]
root = '/pscratch/sd/e/ebercosh/WELDER2' if which == 'old' else '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11'
out = f'/global/u2/e/ebercosh/Python/WELDER_revision/figures/{which}/'
import matplotlib; matplotlib.use('Agg')
print(f'##### {which}: inputs under {root}', flush=True)

import paper_figure_4_2_corrected_vs_uncorrected as F4
F4.IN_DIR = f'{root}/corrected_windspeeds_max'; F4.OUT_FILE = out + 'fig4_corrected_vs_uncorrected.pdf'
print('--- Fig 4', flush=True); F4.main()

import paper_figure_4_3_max_vs_avg as F5
F5.AVG_DIR = f'{root}/corrected_windspeeds'; F5.MAX_DIR = f'{root}/corrected_windspeeds_max'; F5.OUT_FILE = out + 'fig5_max_vs_avg.pdf'
print('--- Fig 5', flush=True); F5.main()

import check_max_avg_gap_scenario_stability as C
C.AVG_DIR = f'{root}/corrected_windspeeds'; C.MAX_DIR = f'{root}/corrected_windspeeds_max'
print('--- Sec 4.3 scenario-stability check (daily-max minus daily-average gap, 25 mph, p50, 2050)', flush=True); C.main()
