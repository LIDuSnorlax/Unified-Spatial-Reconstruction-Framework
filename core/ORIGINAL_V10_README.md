# USF V1.0 — integrated research prototype

This release extends the tested V0.9 P/M/N pipeline with ray-constrained similarity search, guarded block optimization, and bounded reverse TSDF updates. It is not a validated blind reconstruction system. Real chair data and Windows CUDA are not available to the development test environment.

## Windows quick start

Extract the zip into `E:\A0Render\Render\reconstruction\USF_V10`. Keep V0.8 and V0.9 unchanged. In the existing `usf` conda prompt:

```bat
conda activate usf
cd /d E:\A0Render\Render\reconstruction\USF_V10
python selftest.py
python test_pnp.py
python test_reverse.py
python test_field_eval.py
```

Use the existing NumPy/SciPy/PyTorch/OpenCV/Pillow/scikit-image environment. No new dependencies. On Windows the earlier Intel OpenMP duplicate-DLL conflict may still occur. No code disables its safety check. If it occurs, inspect `where /r "%CONDA_PREFIX%" libiomp5md.dll` and `conda list | findstr /i "mkl openmp torch numpy scipy"`. Results produced with a duplicate-runtime bypass are provisional, not final benchmark results.

## Chair test — staged path

Reuse only the native, P-only V0.9 field (metadata must say `gt_used: false` and native P1 frame). This assumes the same dataset and P1 pose revision. Or run `python usf.py build` to rebuild independently. Do not copy V0.8's GT-aligned field or neural checkpoint.

```bat
python usf.py build --reuse-native "E:\A0Render\Render\results\scene_chair_002_full\usf_v09"
python usf.py align --mode blind
python usf.py refine --mode blind
```

Inspect `usf_v10/blind/alignment_summary.json` and `refine_status.json`. No automatic GT fallback. If a valid pose file exists, proceed in blind mode. If no candidates pass, retain the failure and explicitly run:

```bat
python usf.py align --mode controlled
python usf.py refine --mode controlled
python usf.py evaluate --mode controlled --run-name initial
```

Controlled uses GT camera centers and GT LiDAR trajectory to initialize global Sim(3). It does not replace each camera with its GT pose. All outputs are tagged and isolated. For a successful blind alignment, substitute `blind` for `controlled` in the following commands.

```bat
python usf.py train --mode controlled --run-name smoke --steps 100 --warmup 20 --resolution 200 --batch 256 --geo-batch 128 --samples 48 --camera-rays 32
python usf.py update --mode controlled --run-name smoke --update-rays 64
python usf.py color --mode controlled --run-name smoke --resolution 200
python usf.py evaluate --mode controlled --run-name smoke
```

Then the formal first integrated run (default guarded alternating, from scratch):

```bat
python usf.py train --mode controlled --run-name guarded --steps 5000
python usf.py export --mode controlled --run-name guarded
python usf.py evaluate --mode controlled --run-name guarded
python usf.py render --mode controlled --run-name guarded
python usf.py field-evaluate --mode controlled --run-name guarded
```

`export` performs reverse TSDF update if needed and colors the resulting zero crossings. `field-evaluate` compares original and fused TSDF depth on identical validation target rays (default 200 resolution). Compare common-ray RMSE and coverage. `render` separately evaluates neural RGB/range at the training resolution (400 by default), using GT poses only for evaluation. Neither measures independent localization of held-out cameras. Do not compare field evaluation at 200 directly to neural depth at 400.

Optional second outer iteration, with parent checkpoint, estimated poses, and updated field reused:

```bat
python usf.py train --mode controlled --run-name round2 --field-run guarded --steps 2000 --warmup 200
python usf.py export --mode controlled --run-name round2
python usf.py evaluate --mode controlled --run-name round2
python usf.py field-evaluate --mode controlled --run-name round2
```

P ray supervision and confidence always use original LiDAR evidence. New reverse updates are rebuilt from the original field rather than cumulatively re-counting inferred evidence. The parent's field is used for camera depth supervision. The pose gate baseline is reset at the start of each training round; it is not a global guarantee of no drift across rounds.

## Unified entry point

`python usf.py reconstruct --mode controlled --run-name guarded --steps 5000` runs build, align, refine, train, update, and color, skipping completed outputs. `--reuse-native` is optional for this command too. On blind alignment failure it exits with code 2 instead of silently using GT. Existing alignment and training files are protected by stage-specific commands. Use new run names or a new `--work` directory when changing parameters; reconstruct's stage skipping is not a configuration compatibility checker. Do not modify a saved alignment summary to force acceptance.

`python usf.py benchmark` evaluates completed runs in both modes; it does not train the entire benchmark matrix. Validation by default; `--test` explicitly opts into the final held-out test. Keep test sealed until selecting the configuration.

## Outputs

`results/scene_chair_002_full/usf_v10/`:

- P-only root: `field.npz`, `field.json`, `lidar_rays.npz`, `surface.ply`, `surface_confidence.ply`.
- Per mode: `alignment_summary.json`, `component_*/alignment.json`, `component_*/model.json`, `component_*/refined.json`, `refine_status.json`, `poses.json`.
- Per run: `checkpoint.pt`, `poses.json`, `history.json`, `configuration.json`, `pose_guard.json`, `pose_metrics.json`.
- Reverse fusion: `fused_field.npz`, `reverse_evidence.npz` (flat voxel indices, per-source signed distances and raw/effective weights), `field_update.json`, `fused_zero_crossings.ply`, `fused_zero_crossings.npy`.
- Appearance: `surface_rgb.ply`, `surface_nerf.ply`, `surface_fused.ply`, `appearance.npz`, `appearance.json`. These are visible subsets of the fused zero crossings when the fused field exists; otherwise the original hit centers.
- `field_evaluation_validation.json`, `evaluation_only_validation/metrics.json` and RGB/range/opacity outputs. Test uses separate files.

## Algorithm and limitations

1. Sim(3): original multi-start ICP plus PCA noncollapsed hypotheses at two scales. Preliminary first-hit ray ranking, up to 12 distinct candidates, up to six outer updates with frozen ray-hit correspondences and local bounded least squares; accept each update only when reraycasted fit objective improves. Recheck separate ray sample, by camera group when sufficient rays exist. These are internal training-feature checks, not independent test data. Unobserved rays receive a capped penalty. Original surface, scale boundary, free-space, visibility, occlusion and candidate-gap gates remain. Search bounds are heuristic; success is not guaranteed, particularly on repeated/weak geometry. No blind candidate succeeded in the synthetic ambiguous scene; it was rejected.
2. Pose: default alternating updates, reprojection coefficient .001 (10 times V0.9). Fixed landmark guard limits per-camera reprojection degradation to max(10%, .15 native-image px), scaled for training resolution. Halve proposal up to four times, otherwise revert. Cameras without six anchors are frozen. Every refresh interval and final active step, verify selected original LiDAR first-hit rays; where at least six baseline rays are supported, rollback camera block if capped depth error grows more than 10 mm or support drops below 90%. Rollback is pose-only, not a full network rollback. `--no-guard` disables checks; `--optimize fixed/joint/alternating` and `--uniform` support ablations. `--uniform` disables BA/neural confidence weighting, not reverse evidence safety checks. These are heuristics, not calibrated probabilities.
3. Reverse TSDF: M tracks >=3, reprojection <=2 native px, LiDAR first-hit agreement <40 mm. N: opacity >=.9, termination std <=60 mm, another training view endpoint within 25 mm, and LiDAR first-hit agreement <40 mm. Both sources only update existing observed bands without conflicts; no inferred free-space carving or new unknown volume. Per-voxel M and N effective weights capped at 15% and 10% of original LiDAR band weight, respectively. Original scan/hit/free counts unchanged. Inferred M/N evidence is correlated with RGB and P; cannot treat as independent sensor counts. Zero crossings are point samples, not a watertight mesh. This cannot recover entirely unobserved geometry yet. N depth may all fail the gate.
4. Feedback: one optional outer round reuses updated field for camera depth training; no repeated counting. LiDAR poses are fixed, and no full differentiable TSDF or joint LiDAR/visual pose optimization is claimed.
5. Evaluation: GT only in explicit controlled initialization and evaluation commands. P1 native field is reused only with declared provenance, not content-hash verified. Geometry and pose targets are experimental; no results from the real chair are claimed.

## Tests performed

- `selftest.py`: synthetic no-GT scene, native field, ambiguous similarity rejection, independently initialized BA, four-step guarded CPU training, M reverse update, color, two-step parent feedback training, reverse update. 147 changed voxels, max shift about 2.92 mm; random N failed gate (expected). This is functional testing only.
- `test_pnp.py`: 40 synthetic correspondences, 40 inliers.
- `test_reverse.py`: injected reliable synthetic M and N rays, three voxels per source, checked caps and unchanged scan/free/hit/unknown evidence.
- `test_field_eval.py`: synthetic plane, identical input/fused fields, 64 common rays, matching metrics.
- Python syntax check. Windows/CUDA full chair run not tested here.
