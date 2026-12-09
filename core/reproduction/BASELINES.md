# P1 / M1 / N1 independent reconstruction baseline
Python 3.11, NumPy 1.26.4, SciPy 1.13.1 recommended (existing usf environment). Install Open3D 0.19.0, Pillow, scikit-image. Install PyTorch matching your GPU/driver using official installation instructions. COLMAP standalone executable (3.11 CLI supported; newer feature GPU flags detected). Use separate output roots for repeated runs to avoid mixing outputs.

All scripts default to E:\A0Render\Render\datasets\scene_chair_002_full and E:\A0Render\Render\results\scene_chair_002_full. Override --data and --out. Raw data never overwritten. Run from this directory.

P1: python track_p.py --mode target --evaluate
     python track_p.py --mode raw --evaluate
     python track_p.py --mode auto --gicp --evaluate
     python track_p.py --mode target --no-graph --evaluate
     python track_p.py --mode gt --evaluate
Target uses GT labels, not pose. Auto removes largest plane only if >40% points. Pairwise initialization FPFH/RANSAC, ICP/GICP, best of up to 3 preceding scans; graph includes nearby/loop edges passing consistency gates. Scan ordering assumed. No genuine fused-submap registration yet. Failed connections raise, do not force a merge. Symmetry may still create wrong high-fitness registrations. GT pose assembly is a reference, not an upper bound for every metric. Geometry evaluation uses GT target labels only after registration, and compares retained target points against sampled target mesh; retained target fraction reports background contamination. Full surface completeness includes unseen areas. Evaluation-only alignment must not be used for blind fusion.

M1: python track_m.py --colmap "C:\path\to\COLMAP.bat" --mode raw --evaluate
    python track_m.py --colmap "C:\path\to\COLMAP.bat" --mode target --evaluate
Add --gpu for SIFT GPU and --dense for optional CUDA MVS. If a .bat cannot launch directly, use actual colmap.exe and ensure runtime DLL path is set. No held-out images copied into input. Largest registered component is exported; other component sizes logged. SfM scale arbitrary; evaluation only Sim3. No held-out localization or GT-pose MVS yet. Dense output not automatically evaluated.

N1: python track_n.py --mode gt --steps 100 --resolution 200 --batch 256 --samples 48
    python track_n.py --mode gt --steps 20000 --evaluate
    python track_n.py --mode target --steps 20000 --evaluate
    python track_n.py --mode sfm --sfm-poses <track_m/raw/poses.json> --steps 20000
GT mode uses calibrated poses, target additionally uses GT masks, black background and opacity supervision. SfM mode uses only registered training views and normalizes camera spread; held-out evaluation not yet implemented. Fixed near/far, uniform stratified samples, positional encoding, direction-conditioned color and background. Not instant-NGP; CUDA recommended. No LiDAR constraints yet. Default evaluation uses 400px RGB and nearest sampled GT depth, so depth near discontinuities is approximate. Expected range conditional on opacity; no surface claim. No LPIPS or surface extraction yet. Use --export-density to export a density grid (all modes). Use --test with --evaluate only for final held-out test evaluation; default evaluates validation only. Density grid is sampled in a fixed 3-unit cube centered at training camera mean, not guaranteed full scene. No checkpoint resume yet. Use validation metrics for tuning, reserve test for final configuration.
