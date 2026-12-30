# DriftCal-Unroll

Drift calibration and reconstruction for programmable-mask lensless imaging.
Code, weights and per-image results behind the numbers in the manuscript.

    pip install -r requirements.txt
    bash get_data.sh
    bash run_all.sh        # or DEV=cuda bash run_all.sh

Trained weights are in `ckpt/`, so `python evalall.py main` etc. can be run directly.
To retrain, move `ckpt/` and `ckpt1500/` away first: finished checkpoints are skipped.

| File | Content |
|---|---|
| `operators.py` | finite-sensor, circular and sensor-sized-PSF forward models; drift families |
| `whittle.py` | spectral-likelihood estimator, Fisher information, gate statistic |
| `marginal.py` | likelihood with the exact cropped operator (sensor-sized PSF) |
| `nets.py`, `train.py` | reconstructor, learned head, Le-ADMM-U; training |
| `classical.py` | TV-ADMM, PnP-ADMM, blind baselines |
| `evalall.py`, `measured.py`, `runtime.py` | experiments, writing `results/*.json` |
| `report.py`, `figs.py` | tables, macros and figures |
| `audit/` | independent NoCal twin for the previous 48x48 code (set the two paths first) |

Notes
- All reported results were produced on CPU. `--device cuda` has not been tested on a GPU.
- `figs.py` needs the `*_images.pkl` files written by `evalall.py main` and `measured.py`; they are not shipped because of their size.
