import os
from tools.param_sweep import run_sweep


def test_param_sweep_smoke(tmp_path):
    out_csv = tmp_path / 'sweep.csv'
    # Use small grid for smoke test
    run_sweep([25], [2.0], out_csv=str(out_csv), use_ml=False)
    assert os.path.exists(str(out_csv))
    # Also expect heatmap file
    assert os.path.exists(str(out_csv).replace('.csv', '_heatmap.png'))
