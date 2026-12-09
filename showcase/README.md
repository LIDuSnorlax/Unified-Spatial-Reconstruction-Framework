# USF Showcase — 0.1.0

An independent reconstruction pipeline for the sofa demonstration, from Blender capture to a cinematic comparison of LiDAR, multi-view geometry and neural fields.

## Pipeline

| Script | Stage |
|---|---|
| `01_capture.py` | Virtual RGB and LiDAR acquisition |
| `02_validate.py` | Dataset validation |
| `03_pointcloud.py` | Guarded registration and submap refinement |
| `04_sfm.py` / `04_triangulate.py` | Feature matching and known-pose triangulation |
| `05_nerf.py` | Hash Grid NeRF |
| `06_fusion.py` / `06_trifusion.py` | Geometry-guided field optimization and ablations |
| `07_showcase.py` | Spatial transitions, colored LiDAR and video composition |

## Setup and capture

Use Python 3.11, [PyTorch](https://pytorch.org/get-started/locally/), Blender and COLMAP. Install `requirements.txt` and, for visualization or MP4 export, `requirements-optional.txt` as needed.

Open a Blender scene, select target meshes (excluding the floor), configure `ROOT` and `NAME` in `01_capture.py`, and run it in Blender. Set `QUICK=False` and `MODE="both"` for 180 RGB images and 48 LiDAR scans. Use a fresh dataset directory.

## Reconstruction (Windows CMD)

Run from `showcase/`. Adjust the dataset, result and COLMAP paths to your environment. Use fresh output directories.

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
python 05_nerf.py train --data %D% --out %R%\nerf\preview --steps 3000 --resolution 512 --batch 768 --samples 64 --evaluate --eval-resolution 400
python 05_nerf.py train --data %D% --out %R%\nerf\full --resume %R%\nerf\preview\checkpoint.pt --steps 20000 --resolution 1024 --batch 768 --samples 96 --evaluate --eval-resolution 512
python 06_fusion.py --data %D% --pointcloud %R%\pointcloud\assisted --checkpoint %R%\nerf\full\checkpoint.pt --out %R%\fusion\assisted --steps 3000 --geometry-weight 0.01 --evaluate
python 06_fusion.py --data %D% --pointcloud %R%\pointcloud\assisted --checkpoint %R%\nerf\full\checkpoint.pt --out %R%\fusion\assisted_strong --steps 3000 --geometry-weight 0.05 --evaluate
python 06_trifusion.py --data %D% --pointcloud %R%\pointcloud\assisted --sfm %R%\sfm\known_pose --checkpoint %R%\nerf\full\checkpoint.pt --out %R%\fusion\trimodal --steps 3000 --geometry-weight 0.05 --sfm-weight 0.01 --evaluate
python 06_trifusion.py --data %D% --pointcloud %R%\pointcloud\assisted --checkpoint %R%\nerf\full\checkpoint.pt --out %R%\fusion\rgb_control --steps 3000 --geometry-weight 0 --evaluate
```

Stage 05 uses cumulative training steps; stage 06 uses additional steps. The COLMAP database is reused for known-pose triangulation rather than relying on its blind pose estimates.

## Held-out evaluation

```bat
python 05_nerf.py evaluate --data %D% --checkpoint %R%\nerf\full\checkpoint.pt --out %R%\nerf\full\test --split test --resolution 512 --samples 128
for %M in (rgb_control assisted assisted_strong trimodal) do python 05_nerf.py evaluate --data %D% --checkpoint %R%\fusion\%M\checkpoint.pt --out %R%\fusion\%M\test --split test --resolution 512 --samples 128
```

Use `%%M` instead of `%M` inside a `.cmd` file.

## Teaser rendering

Generate matched orbit sequences, or reuse existing ones:

```bat
python 05_nerf.py orbit --data %D% --checkpoint %R%\nerf\full\checkpoint.pt --out %R%\nerf\orbit_final --frames 180 --resolution 1024 --elevation 20 --samples 128
python 05_nerf.py orbit --data %D% --checkpoint %R%\fusion\assisted_strong\checkpoint.pt --out %R%\fusion\orbit_final --frames 180 --resolution 1024 --elevation 20 --samples 128
python 07_showcase.py --data %D% --pointcloud %R%\pointcloud\assisted --sfm %R%\sfm\known_pose --nerf-orbit %R%\nerf\orbit_final --fusion-orbit %R%\fusion\orbit_final --out %R%\showcase\final_v42 --width 1920 --height 1080 --fps 30 --sfm-cameras 40 --scan-transition-sec 1.0 --mp4
```

For preview, use 1280×720 at 12 FPS and a different output directory. MP4 encoding requires FFmpeg or `imageio-ffmpeg`. Outputs include `showcase.mp4`, `colored_lidar.ply`, PNG frames and a manifest.

## Results

See [comparison.csv](results_reference/comparison.csv) for validation and independent test results. U2 is the selected display model. Capture poses, masks and target labels are GT-assisted; no GT depth is used for neural training. Datasets and trained checkpoints are external.
