# USF Showcase — frozen V4.2 compositor

The sofa pipeline is independent of the chair research core. Frozen source: capture-01, point-cloud V3, original SfM and known-pose triangulation, Hash Grid NeRF, dual/joint fusion, Showcase V4.2. Run commands from this directory so sibling-script imports resolve.

## Setup

Use the existing working `usf` Conda environment if available. Python 3.11 recommended; install PyTorch using its official [selector](https://pytorch.org/get-started/locally/) for your driver. `python -m pip install -r requirements.txt` in a fresh compatible environment. Optional Open3D and FFmpeg fallback: `python -m pip install -r requirements-optional.txt`. Blender 4.x with its bundled Python is needed only for capture; standalone COLMAP is needed for stage 04. Exact installed versions were not recorded. SQLite is in the Python standard library; on Windows check `python -c "import sqlite3; print(sqlite3.sqlite_version)"` if import fails. Avoid broad Conda upgrades in a functioning CUDA environment.

## 01 — Capture

Open your own Blender scene, select target meshes/parents (not the floor), edit `ROOT` to the desired datasets directory and `NAME` to the scene identifier in `01_capture.py`, then run from Blender Scripting. `QUICK=True` defaults to a pilot (30 RGB, 16 scans); set `QUICK=False`, `MODE="both"` for the full 180 RGB / 48 LiDAR configuration. The original source retains the developer's Windows path. `TARGET_HEIGHT_M=None` preserves scene units. A new capture requires a fresh destination.

Data schema: `observations/rgb/*.png`, `observations/lidar/*.ply` and ray IDs, `observations/intrinsics.json`, `metadata.json`, `splits.json`, `ground_truth/{camera_poses,lidar_poses}.json`, `range/`, `z/`, `normals/`, `masks/`, `target_masks/`, `lidar_target/`, `lidar_target_ids/`, `lidar_clean/`, and scene/target OBJ. OpenCV axes (x right, y down, z forward), meters, pixel centers +0.5. LiDAR XYZ is local sensor coordinates; neural range is along a unit ray, not optical-axis depth.

## 02–06 — Reconstruction (Windows CMD)

The commands below assume datasets and results are located inside this directory. Alternatively use absolute paths to your existing `E:\A0Render\USF_Showcase` data/results. Do not overwrite completed output directories. Run the commands in order and inspect each result.

```bat
conda activate usf
set D=datasets\scene_sofa_001
set R=results\scene_sofa_001
set COLMAP=E:\A0Render\COLMAP\COLMAP.bat
python 02_validate.py --data %D% --out %R%\validation
python 03_pointcloud.py --data %D% --out %R%\pointcloud --mode gt
python 03_pointcloud.py --data %D% --out %R%\pointcloud --mode assisted --perturb-mm 30 --perturb-deg 3
python 04_sfm.py --data %D% --out %R%\sfm\standard --colmap "%COLMAP%" --gpu
python 04_triangulate.py --data %D% --database %R%\sfm\standard\database.db --out %R%\sfm\known_pose
python 05_nerf.py train --data %D% --out %R%
erf\preview --steps 3000 --resolution 512 --batch 768 --samples 64 --evaluate --eval-resolution 400
python 05_nerf.py train --data %D% --out %R%
erf\full --resume %R%
erf\preview\checkpoint.pt --steps 20000 --resolution 1024 --batch 768 --samples 96 --evaluate --eval-resolution 512
python 06_fusion.py --data %D% --pointcloud %R%\pointcloud\assisted --checkpoint %R%
erf\full\checkpoint.pt --out %R%\fusion\assisted --steps 3000 --geometry-weight 0.01 --evaluate
python 06_fusion.py --data %D% --pointcloud %R%\pointcloud\assisted --checkpoint %R%
erf\full\checkpoint.pt --out %R%\fusion\assisted_strong --steps 3000 --geometry-weight 0.05 --evaluate
python 06_trifusion.py --data %D% --pointcloud %R%\pointcloud\assisted --sfm %R%\sfm\known_pose --checkpoint %R%
erf\full\checkpoint.pt --out %R%\fusion\trimodal --steps 3000 --geometry-weight 0.05 --sfm-weight 0.01 --evaluate
python 06_trifusion.py --data %D% --pointcloud %R%\pointcloud\assisted --checkpoint %R%
erf\full\checkpoint.pt --out %R%\fusion\rgb_control --steps 3000 --geometry-weight 0 --evaluate
```

Standard COLMAP may produce geometrically incorrect poses even with low reprojection error. Its database is reused for known-pose triangulation, not its reconstructed poses. Assisted registration uses noisy GT priors and an exact first anchor; blind mode is an experimental alternative, not a successful showcase path. Train `--steps` in stage 05 is cumulative; fusion `--steps` is additional. Use lower batches if GPU memory is insufficient. Resuming requires the original dataset path/config.

## Held-out evaluation

```bat
python 05_nerf.py evaluate --data %D% --checkpoint %R%
erf\full\checkpoint.pt --out %R%
erf\full\test --split test --resolution 512 --samples 128
for %M in (rgb_control assisted assisted_strong trimodal) do python 05_nerf.py evaluate --data %D% --checkpoint %R%\fusion\%M\checkpoint.pt --out %R%\fusion\%M\test --split test --resolution 512 --samples 128
```

In a `.cmd` file use `%%M` instead of `%M`. Recorded test results are under `results_reference/`; those transcribed JSON files document the experiments, not substitute for newly evaluated model outputs.

## 07 — Final teaser

Generate matched camera trajectories for Full NeRF and U2. If these already exist, skip generation.

```bat
python 05_nerf.py orbit --data %D% --checkpoint %R%
erf\full\checkpoint.pt --out %R%
erf\orbit_final --frames 180 --resolution 1024 --elevation 20 --samples 128
python 05_nerf.py orbit --data %D% --checkpoint %R%\fusion\assisted_strong\checkpoint.pt --out %R%\fusion\orbit_final --frames 180 --resolution 1024 --elevation 20 --samples 128
python 07_showcase.py --data %D% --pointcloud %R%\pointcloud\assisted --sfm %R%\sfm\known_pose --nerf-orbit %R%
erf\orbit_final --fusion-orbit %R%\fusion\orbit_final --out %R%\showcase\final_v42 --width 1920 --height 1080 --fps 30 --sfm-cameras 40 --scan-transition-sec 1.0 --mp4
```

For preview use a new output directory, 1280×720 and 12 fps. The compositor reads synchronized PNG/Range/Opacity arrays and pose JSON, `merged_target.ply`, `sparse.ply`, feature tracks, original captures and test metrics. It writes `showcase.mp4`, `frames/`, `colored_lidar.ply`, `color_observation_counts.npy` and `manifest.json`. System FFmpeg or imageio-ffmpeg is needed for MP4. Without it, retain the PNG sequence. Default comparison metric paths are `fusion/rgb_control/test/metrics.json` and `fusion/assisted_strong/test/metrics.json`; override with `--control-metrics` / `--fusion-metrics` only for equivalent test runs.

The 26-second sequence consists of P (4s), M (6s), N (4s), neural-colored P (3s), U2 (3s), and 2×2 comparison (6s). M zooms out to show acquisition camera poses and genuine image captures, then returns to the shared object view. The scan is an approximate world-space transition using point positions and predicted neural range. No additional training occurs during compositing. Color assignment preserves sampled LiDAR XYZ; unmatched points remain cyan.

## Recorded limitations

See [results_reference](results_reference/README.md) and the root README. Model selection uses validation; held-out test is only for final reporting. The final local video was visually accepted by the user; it is not available in this source archive.
