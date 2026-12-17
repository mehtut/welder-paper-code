"""Fig. 6 (multi-model agreement), STANDARD warming-level 2050, corrected-data rerun, with AWI-CM-1-1-MR dropped from panel (a) SSP2-4.5 only
(AWI has no 2050 value there: its last anchor is 2039). Panel (a) = 8 models, agreement rule >=6 of 8; (b),(c) = 9 models, >=6 of 9.
Submitted figure script untouched; only input dir, model exclusion, panel label and output path are swapped."""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, geopandas as gpd
import paper_figure_future_change_agreement as F

F.IN_DIR = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/corrected_windspeeds_max'
F.OUT_FILE = '/global/u2/e/ebercosh/Python/WELDER_revision/figures/new/fig6_agreement_dropAWI.pdf'
F.EXPERIMENT_LABELS['ssp245'] = 'SSP2-4.5 (8 models; AWI-CM-1-1-MR excluded)'
_orig = F.compute_agreement_panel

def wrapped(experiment):
    F.EXCLUDE_MODELS = {'CanESM5'} | ({'AWI-CM-1-1-MR'} if experiment == 'ssp245' else set())
    return _orig(experiment)

F.compute_agreement_panel = wrapped
F.main()
