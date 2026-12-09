# USF Core — 0.1.0

Research prototype for unified spatial fields, geometry-constrained pose estimation and bidirectional TSDF–NeRF fusion.

## Main components

| File | Purpose |
|---|---|
| `usf.py` | Integrated reconstruction CLI |
| `usf10_core.py` | Sim(3) alignment and reverse TSDF fusion |
| `usf09.py` | Native fields, pose estimation and optimization |
| `usf08.py` | TSDF integration and geometry-guided NeRF |
| `reproduction/` | Capture and baseline reconstruction |
| `results_reference/` | Recorded chair experiment results |

## Setup

Python 3.11 recommended. Install dependencies in a compatible environment:

```bash
python -m pip install -r requirements.txt
```

Install [PyTorch](https://pytorch.org/get-started/locally/) for your CPU/GPU separately. Blender and COLMAP are required for capture and SfM reproduction. See `requirements-optional.txt` for visualization dependencies. The requirements are not an exact environment lock.

## Reconstruction

Prepare the external chair dataset and P1/M1 baseline outputs using [baseline instructions](reproduction/BASELINES.md). Run from `core/` in the configured environment, adapting dataset and result paths with CLI options as needed (`python usf.py --help`).

```bat
python selftest.py
python usf.py reconstruct --mode controlled --optimize fixed --run-name final --steps 5000
python usf.py evaluate --mode controlled --run-name final
python usf.py render --mode controlled --run-name final
python usf.py field-evaluate --mode controlled --run-name final
```

Use a fresh run name for new experiments. The controlled/fixed configuration is recommended; blind reconstruction was unsuccessful in the recorded chair experiment.

## Selected results

In the earlier known-pose chair ablation, geometry guidance reduced validation range RMSE from 131.586 to 75.468 mm (42.65%), with PSNR decreasing from 34.577 to 30.371 dB. The integrated controlled/fixed experiment achieved 27.093 mm pose ATE and 0.850° mean rotation error. These are distinct configurations.

[Recorded results](results_reference/) · [Detailed original algorithm notes](ORIGINAL_V10_README.md) · [Research handoff (Chinese)](HANDOFF_CN.md)

Historical source identifiers are preserved. The detailed notes include data layout, external resources and experimental limitations, including the unresolved Windows OpenMP conflict.
