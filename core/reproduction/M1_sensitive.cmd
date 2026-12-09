@echo off
setlocal
set "COLMAP=E:\A0Render\COLMAP\COLMAP.bat"
set "BASE=E:\A0Render\Render\results\scene_chair_002_full\track_m\raw"
set "OUT=E:\A0Render\Render\results\scene_chair_002_full\track_m\raw_sensitive"
rem BASE\images must contain only the 78 training RGB images (created by standard track_m run).
if exist "%OUT%\database.db" (echo Existing database; choose a fresh OUT. & exit /b 1)
if not exist "%BASE%\images" (echo Missing training images. & exit /b 1)
mkdir "%OUT%\sparse"
call "%COLMAP%" feature_extractor --database_path "%OUT%\database.db" --image_path "%BASE%\images" --ImageReader.single_camera 1 --ImageReader.camera_model PINHOLE --ImageReader.camera_params 777.7777777777777,777.7777777777777,400,400 --FeatureExtraction.use_gpu 1 --SiftExtraction.peak_threshold 0.001 --SiftExtraction.max_num_features 16384
if errorlevel 1 exit /b 1
call "%COLMAP%" exhaustive_matcher --database_path "%OUT%\database.db" --FeatureMatching.use_gpu 1
if errorlevel 1 exit /b 1
call "%COLMAP%" mapper --database_path "%OUT%\database.db" --image_path "%BASE%\images" --output_path "%OUT%\sparse" --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0 --Mapper.ba_refine_extra_params 0 --Mapper.init_min_num_inliers 30 --Mapper.init_min_tri_angle 8 --Mapper.abs_pose_min_num_inliers 15
exit /b %errorlevel%
