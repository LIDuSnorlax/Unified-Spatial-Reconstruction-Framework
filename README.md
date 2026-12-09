# Unified Spatial Reconstruction Framework (USF)

**Geometry, multi-view structure and neural appearance in a shared 3D space.**

USF is an experimental framework for combining LiDAR point clouds, multi-view geometry and neural radiance fields (NeRF). It explores bidirectional information sharing between geometry and appearance through controlled virtual-scene experiments.

**Version: 0.1.0**

## Teaser demo

![USF Teaser](media/usf_teaser.gif)

## Key features

- **Spatial reconstruction:** LiDAR registration, TSDF integration and multi-view triangulation.
- **Geometry-guided NeRF:** LiDAR and visual feature constraints for neural field optimization.
- **Neural-colored LiDAR:** transfer neural appearance to registered 3D points.
- **Unified visualization:** rotating spatial representations, camera poses and reconstruction comparisons.

## Project structure

| Module | Description |
|---|---|
| [Core](core/README.md) | Research pipeline: spatial fields, pose estimation and geometry–appearance fusion. |
| [Showcase](showcase/README.md) | Independent end-to-end sofa reconstruction and cinematic demonstration. |

## Results

The showcase uses 180 RGB images, 48 simulated LiDAR scans and 1,765 triangulated feature tracks (0.742 px mean reprojection error).

**Held-out test results (10 views)**

| Method | Target PSNR (dB) ↑ | SSIM ↑ | Range RMSE (mm) ↓ |
|---|---:|---:|---:|
| Full NeRF | 30.39 | 0.9508 | 74.77 |
| RGB-only control | 30.43 | 0.9507 | 76.18 |
| RGB + LiDAR (U2) | 29.90 | 0.9484 | 63.48 |
| RGB + LiDAR + visual tracks (U3) | 29.88 | 0.9484 | 63.46 |

LiDAR guidance reduces mean per-view range RMSE by **16.7% on test** and **24.5% on validation** compared with the equal-step RGB-only control. Visual track supervision did not produce a clear additional improvement.

[Full experimental results](showcase/results_reference/comparison.csv)

## Getting started

See [Core](core/README.md) and [Showcase](showcase/README.md) for dependencies and commands. The pipelines use separate data formats. Datasets, scene assets and trained checkpoints are not included.

## Scope

This is a controlled simulation prototype using known or GT-assisted poses and target segmentation, not autonomous real-world reconstruction. Ground-truth depth is reserved for neural evaluation in the reported experiments. Blind reconstruction remains an open problem.
