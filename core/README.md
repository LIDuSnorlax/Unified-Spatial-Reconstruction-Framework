# Unified Spatial Reconstruction Framework (USF) V1.0

Frozen research prototype — 2026-12-08. The algorithm source is unchanged from the tested V1.0 ZIP. The recommended configuration is now **controlled + fixed** (explicit CLI flags); the original CLI defaults remain blind + alternating. No claim of fully autonomous reconstruction.

## Contents
- `usf.py`: integrated CLI; `usf10_core.py`: ray-constrained Sim(3) and bounded reverse TSDF fusion.
- `usf09.py`: native field, alignment, geometry-constrained BA/PnP, neural training/pose guards.
- `usf08.py`: TSDF integration/query/raycast, geometry-guided NeRF, color and evaluation.
- `common.py`, `track_n.py`: data/pose helpers, original NeRF MLP (no downloaded pretrained model).
- `selftest.py`, `test_pnp.py`, `test_reverse.py`, `test_field_eval.py`: synthetic functional tests.
- `reproduction/`: optional P1/M1/N1 and Blender capture/validation scripts.
- `results_reference/`: small recorded metrics/logs, derived summary CSVs; not runnable scene data.
- `ORIGINAL_V10_README.md`: original detailed algorithm and CLI notes; its development-time testing status predates the actual chair experiments.

## Dependencies / external resources
Python 3.11; use existing `usf` Conda environment if available. Install core dependencies with `python -m pip install -r requirements.txt` only in an appropriate environment. Install PyTorch separately using the official installation selector (https://pytorch.org/get-started/locally/) for the GPU driver/CUDA or CPU. Exact tested PyTorch/Pillow/scikit-image versions were not recorded; ranges in requirements are compatibility suggestions, not a fully verified lockfile. Optional Open3D for P1/viewer and matplotlib for depth inspection: `requirements-optional.txt`. COLMAP standalone with compatible CLI (tested user's Windows CUDA build, exact binary version not recorded) is required for SfM generation and binary model conversion; Blender 4.5.3 LTS for capture only. No external pretrained neural weights are required for V1.0; V0.8 fine-tuning requires a locally trained N1 checkpoint.

Windows OpenMP duplicate DLL conflict remains unresolved in the recorded environment. Do not silently set KMP_DUPLICATE_LIB_OK in code. Prior functional results may have been obtained with that unsupported bypass; resolve before a formal benchmark. Inspect `where /r "%CONDA_PREFIX%" libiomp5md.dll` and `conda list | findstr /i "mkl openmp torch numpy scipy"`.

## Required data (external, not bundled)
Default root `E:\A0Render\Render`. Override `--data`, `--out`, `--sfm`, `--colmap`, `--work` as required. The directory structure below assumes the original project layout:

```text
Render/
  datasets/scene_chair_002_full/
    splits.json
    metadata.json
    observations/intrinsics.json
    observations/rgb/0000.png ...
    observations/lidar/0000.ply ...
    ground_truth/camera_poses.json
    ground_truth/lidar_poses.json
    ground_truth/range/0000.npy ...
    ground_truth/target_masks/0000.npy ...
    ground_truth/target.obj (P1 evaluation)
  results/scene_chair_002_full/
    track_p/raw/poses.json
    track_m/raw_sensitive/database.db
    track_m/raw_sensitive/sparse/0/ (COLMAP binary/text model)
    track_m/raw_sensitive/sparse/1/
    track_n/gt/checkpoint.pt (V0.8 only)
    usf_v09/ (optional native field reuse)
    usf_v10/ (generated)
```

LiDAR PLY is binary little-endian float32 XYZ in sensor coordinates; pose JSON contains `sensor_to_map` (4x4 matrices). RGB is calibrated pinhole. Units meters; OpenCV local axes x right/y down/z forward; pixel centers +0.5; range along unit ray, not optical Z. Ground truth is used in controlled initialization and evaluation, not directly as training RGB poses or depths in V1.0. The chair scene uses an assumed height of 1 m. The .blend model, raw images, LiDAR, GT arrays, checkpoints, COLMAP databases, full field files and generated PLYs are not included; preserve them locally. Original chair model redistribution rights have not been verified.

## Recommended run (Windows CMD)
Extract to a separate folder; retain existing outputs and run names. With precomputed P1 and M1.1:

```bat
conda activate usf
cd /d E:\A0Render\Render\reconstruction\USF_V10
python selftest.py
python test_pnp.py
python test_reverse.py
python test_field_eval.py
python usf.py reconstruct --mode controlled --optimize fixed --run-name final --steps 5000
python usf.py evaluate --mode controlled --run-name final
python usf.py render --mode controlled --run-name final
python usf.py field-evaluate --mode controlled --run-name final
```

If `fixed` already exists, reuse it for the evaluation/export commands instead of retraining. `reconstruct` skips completed files, not a configuration hash check. For a new experiment use a distinct run name/work directory. Optional reuse of V0.9 P-only native field: `python usf.py build --reuse-native "E:\A0Render\Render\results\scene_chair_002_full\usf_v09"`. Never reuse V0.8 GT-aligned field for blind mode. Blind mode is explicitly supported but both chair candidates were rejected; it stops rather than falling back to GT.

## Regenerate external baselines if needed
In `reproduction/`, run `python track_p.py --mode raw --evaluate`. For M1.1 sensitive reconstruction, see `M1_sensitive.cmd` (edit paths if needed; run only with fresh destination). Standard M1 failed; M1.1 produced two disconnected models (19 and 22 registered images). N1: `python track_n.py --mode gt --steps 20000 --evaluate --export-density`; this is needed only for V0.8 comparisons, not V1.0. For new capture, open original chair .blend in Blender, select three chair meshes, set `QUICK=False` and appropriate `NAME` in `blender_capture_v11.py`, then run in Blender scripting workspace; keep existing dataset untouched. See original baseline notes in `reproduction/BASELINES.md`.

## Results and scope
On the six validation views, V0.8 equal-budget RGB-only vs guided depth RMSE was 131.586 vs 75.468 mm (42.65% reduction), PSNR 34.577 vs 30.371 dB. Both use known RGB poses and GT-assisted LiDAR alignment. V1.0 controlled/fixed uses 42 estimated training poses (GT-assisted Sim(3)), 5000 steps from scratch: 116.073 mm neural depth RMSE, 26.840 dB PSNR, 27.093 mm pose ATE, 0.850 deg mean rotation error. Reverse fusion changed 60,958 voxels, with mean-view common-ray TSDF RMSE 81.843 -> 81.695 mm (~0.18%). Guarded and Round 2 are research alternatives, not superior defaults. See the handoff report and recorded metrics for caveats. Validation only, single chair scene, no multiple seeds, no blind success, no full simultaneous LiDAR-pose optimization, no recovery of entirely unknown volume. M/N inference is correlated with P/RGB; no independent counts are claimed. No formal statistical significance or novelty claim.
