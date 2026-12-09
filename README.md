# Unified Spatial Reconstruction Framework (USF)

**Geometry, multi-view structure and neural appearance in a shared 3D space.**

USF is a controlled virtual-scene prototype exploring how LiDAR observations, multi-view geometry and neural radiance fields can complement each other. This release combines a research-oriented reconstruction pipeline and a separate, presentation-oriented sofa pipeline.

## Teaser demo

The final Showcase V4.2 compositor produces a 26-second rotating demonstration: LiDAR geometry → multi-view feature geometry (camera overview and real RGB captures) → NeRF → neural-colored LiDAR → geometry-guided radiance field → synchronized 2×2 comparison. The transitions use a moving object-space plane rather than a whole-screen wipe. See [Showcase instructions](showcase/README.md). The video is a separate release asset to be added by the repository owner.

## Two independent pipelines

| Component | Focus | Scene | Entry point |
|---|---|---|---|
| [Core V1.0](core/README.md) | TSDF, Sim(3), constrained camera pose estimation, neural and reverse field fusion | Chair | `core/usf.py` |
| [Showcase V4.2](showcase/README.md) | Guarded registration, known-pose triangulation, Hash Grid NeRF, LiDAR/visual supervision and cinematic rendering | Sofa | `showcase/01_capture.py` through `07_showcase.py` |

The showcase is a separate implementation, not a front end of the research core. Both have their own data formats and dependencies. Do not combine their intermediate results without explicit conversion.

## Selected results

**Sofa:** 180 RGB captures (160 train / 10 validation / 10 test), 48 simulated LiDAR scans, 1,765 known-pose feature tracks, mean reprojection error 0.742 px. The following results are on ten independent held-out test views.

| Model | Target PSNR (dB) | SSIM | Mean-view range RMSE (mm) |
|---|---:|---:|---:|
| Full NeRF | 30.387 | 0.9508 | 74.769 |
| RGB-only equal-step control | 30.428 | 0.9507 | 76.178 |
| U1: RGB + LiDAR | 30.182 | 0.9495 | 64.897 |
| U2: stronger LiDAR guidance | 29.905 | 0.9484 | 63.485 |
| U3: RGB + LiDAR + visual tracks | 29.881 | 0.9484 | 63.457 |

U2 reduces range RMSE by **16.7% on test** and **24.5% on validation** relative to the equal-step RGB control, with a modest appearance penalty. U3 did not improve validation RMSE relative to U2; its test difference is negligible. U2 was selected on validation before test evaluation.

**Chair (research core):** V0.8 equal-budget known-pose comparison reduced validation range RMSE from 131.586 to 75.468 mm (42.65%) while PSNR decreased from 34.577 to 30.371 dB. This is a different scene/configuration, not the V1.0 integrated core or sofa result. See [core results and caveats](core/README.md).

## What the prototype demonstrates

- Geometry-to-appearance: LiDAR free-space, surface and range supervision constrains radiance-field density.
- Appearance-to-geometry: multi-view neural color projection adds RGB to registered LiDAR XYZ samples, using range and opacity consistency checks.
- Visual geometry: calibrated image matches are triangulated with known camera poses; feature rays can also supervise the neural field.
- Shared-space visualization: world-coordinate projection, camera frustums, feature tracks, object-local scan transitions and synchronized comparisons.

## Scope and limitations

This is a controlled simulation, not autonomous real-world reconstruction. Showcase RGB poses, masks and bounds use Blender ground truth; LiDAR registration is assisted by perturbed GT initial poses and an exact anchor, with GT target labels used for fusion/display. The showcase uses zero simulated LiDAR noise/dropout. GT depth is used for evaluation, not neural training. Blind SfM and blind registration did not establish reliable geometry in these experiments. SfM and NeRF share RGB input, not independent sensor modalities. U2 is dual-source fusion; U3 adds derived visual geometry. No claim of statistical significance, arbitrary modality conversion, or generalization to real sensors is made.

## Getting started

Use the branch-specific README for setup and reproducibility. Python, Blender, COLMAP and PyTorch are external dependencies. No pretrained network download is required; training produces local checkpoints. Scene assets, datasets, checkpoints, rendered orbit sequences and final video are intentionally external. The provided requirements are compatibility suggestions, not a verified environment lock.

- [Research core](core/README.md)
- [Showcase pipeline and commands](showcase/README.md)
- [Showcase numerical results](showcase/results_reference/comparison.csv)
- [Release notes](RELEASE_NOTES.md)

## License and assets

A source-code license has not been selected by the owner. Third-party scene assets are not bundled. Verify redistribution permissions before publishing rendered media or datasets.
