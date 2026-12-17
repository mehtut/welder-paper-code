"""Fig. 6 (multi-model agreement) with the DIRECT 2041-2060 window for all nine models; submitted figure script untouched.
Reuses plotting/agreement code of paper_figure_future_change_agreement.py, swapping only input dir, the future-slice rule and the output path."""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER'); sys.path.insert(0, '.')
import num_44d_direct_agreement as N   # patches F.compute_model_change; runs the stats print
F = N.F
F.OUT_FILE = '/global/u2/e/ebercosh/Python/WELDER_revision/figures/new/fig6_agreement_direct.pdf'
F.main()
