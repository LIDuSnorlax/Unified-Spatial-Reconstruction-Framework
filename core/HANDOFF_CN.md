# USF V1.0 项目交接报告（新会话上下文）

日期：2026-12-08。项目：Unified Spatial Reconstruction Framework (USF) / 3D Spatial Reconstruction Framework。当前状态：V1.0 研究原型已在 Windows CUDA 环境完成受控椅子场景实验，开发阶段封存，进入展示、技术报告及必要的验证阶段。

## 0. 新会话任务定位

本文件是交接上下文，而非正式论文。请将已完成实验视为历史结果，勿自动重跑或继续开发 V1.1。用户希望整理 GitHub 代码、英文技术报告、README、16:9 原理图、项目封面、演示素材并加入个人主页 3D Reconstruction 详情页。优先根据用户新会话的具体要求推进。用户偏好中文讨论、英文工程报告，Windows CMD 可复制命令和可下载工程包。个人主页 https://lidusnorlax.github.io/ 。前一个实时虚拟化妆项目独立于 USF，无需混入本项目。

## 1. 研究问题和数学框架

最初设想：点云 P、多视图几何 M（SfM）、辐射场 N（NeRF）是对同一空间的不同表达；避免仅做三者两两转换，定义一个中间空间表示，通过观测算子、空间一致性、局部权重和姿态估计共享信息。远期目标是在仅有部分模态时推断其他模态；此目标没有在通用真实场景完全实现。XYZ 点云不能唯一决定外观，RGB 不提供独立公制尺度，NeRF 和 SfM 来自相同 RGB，且引导 NeRF 又依赖 P，不是三个独立传感器。

USF 为混合表示：公制 TSDF phi(x)、神经密度 sigma(x)、方向相关颜色 c(x,d)、free/hit/unknown 空间证据、局部可靠性、传感器姿态、Sim(3) 及证据来源。原始 LiDAR 保留为度量几何锚点，NeRF 保留为外观与连续体密度表达，不强制用单一网络替代几何。统一查询和导出通过多个算子实现，并非一个完全可微的单一张量。

主要数学关系：X_world = R_cw X_camera + C；单位射线 X=C+r d，r 为 range，不等于光轴 Z。SfM 到 P 坐标使用 X_P=s R X_M+t，连同相机中心一起变换。NeRF alpha_i=1-exp(-sigma_i delta_i)，w_i=alpha_i prod_{j<i}(1-alpha_j)，RGB=sum(w_i c_i)+(1-sum(w_i))*背景；range=sum(w_i t_i)/sum(w_i)。几何监督包括空闲空间光学厚度、表面终止质量、LiDAR range 和 TSDF 射线 range；视觉约束为重投影误差。融合采用有界源权重：phi_f=(wP phiP + wM' phiM + wN' phiN)/(wP+wM'+wN')，wM'<=0.15wP，wN'<=0.10wP。每次从原始 P 场重新融合，避免循环重复计数。

## 2. Phase I — 解析球体数学可行性（V0.1–V0.7）

以下历史数字来自此前实验记录，正式报告可再读取原始脚本/CSV 核对。解析单位球，空间仿射颜色 c(x)=clip((x+1)/2,0,1)，不模拟真实光照。Blender 球体网格作为离散几何参考；五个相机、96×96，训练与保留视角分离。V0.1 解析与网格 range RMSE 约0.845mm。V0.1.1 比较14种密度构造，NeuS beta=.002、512 samples，range RMSE 约0.775mm（网格参考）。这不是首创 SDF-to-density 方法。

V0.2 P-only 拟合球心半径及颜色；V0.3 已知姿态 RGB 逆推（不是 SfM）；V0.4 解析体渲染 RGBD 逆推（不是实际训练 NeRF）；V0.5 七种模态组合 P/M/N/PM/PN/MN/PMN 与噪声条件，联合融合在干净/平衡噪声下表现较好，但严重偏置会拖累全模态；V0.5.1 leave-one-modality-out 自适应置信度/硬门控，26条件中平均误差5.470→1.671mm，非通用统计结论。

V0.6 固定球场恢复未知姿态，130次实验；纯几何球体姿态 Jacobian rank 3，RGB 仿射纹理 rank 6（空间编码打破对称性）。在300mm/30°初始扰动条件下 P-RGB/N-RGBD 约0.803/0.903mm，M-RGB 约2.49mm。V0.7 联合场参数与3个未知相机姿态，155次实验，联合 rank34，纯几何 rank13；联合扰动 D 条件 mean pose error 约0.766mm vs sequential451.801、alternating285.146mm。严重 N 偏置与遮挡仍不稳定。Phase I 已封存，不再调球体算法；上述解析纹理和理想数据结果不能外推至自然场景。

## 3. Phase II — Blender 仿真与 P/M/N 基准

本地工程根 `E:\A0Render\Render`；Conda `usf` Python3.11，numpy1.26.4、scipy1.13.1、Open3D0.19、PyTorch CUDA；OpenCV4.10.0.84 推荐。COLMAP `E:\A0Render\COLMAP\COLMAP.bat`；确切二进制/PyTorch版本未记录。Blender4.5.3 LTS；源文件 `model\17-chair-blend\Modern Chair of mine1.blend`，选择 Cube.003/Cube.002/Cube，地板不属于目标但保留在场景。模型许可未核实，不直接发布。

Blender V1.1 Full 数据 `datasets\scene_chair_002_full`：90张800×800 RGB，24帧 LiDAR（360×192 射线，XYZ 无 RGB），RGB 78 train /6 validation /6 test，目标假定高度1m，scale .266450761m/Blender unit，5mm 高斯测距噪声、1% dropout，三个相机仰角15/35/55°，LiDAR 18/32°交替。K fx=fy777.7778 cx=cy400。采集包含真实 RGB 渲染、range、optical Z、normal、target mask、camera/LiDAR pose、scene/target mesh。验证数据无目标边界裁切，部分高角度目标占画面较小。坐标 OpenCV x右 y下 z前；像素中心+.5；世界单位米。GT 文件仅用于明确受控初始化和评价，不作为盲重建输入。Full 数据无需重采集。

P1（Open3D）：voxel .012m，FPFH/RANSAC + ICP/GICP + pose graph；不是真正 fused-submap。Raw 模式选为主基准：24帧，ATE8.456mm，旋转0.3653°，Chamfer L1 双向均值之和16.993mm；Target（GT目标mask）ATE15.316mm、旋转1.009°，Auto GICP ATE15.819mm、旋转.770°。保留地板可能有利于配准，但未做因果消融。P1 评价用 SE3 对齐，非算法输入。

M1（COLMAP）：已知 K，78 train，固定内参 BA。Standard SIFT 平均94.41特征/图，mapper 无稀疏模型；敏感 M1.1 peak threshold .001，max features16384，平均586.60，产生两个不连通模型（19相机/285点/0.706px；22相机/265点/0.941px），不同 Sim(3) 坐标，不能直接叠加。M1.2 affine/domain-size pooling + guided matching 尚未执行。可用 `reproduction/M1_sensitive.cmd` 重现敏感配置；原 raw 失败记录保留。

N1：实际 PyTorch NeRF 4×128 MLP，位置编码10、方向4、96 samples、400×400、20k steps、RGB-only、已知 GT 相机姿态；不是 Instant-NGP 或下载的预训练模型。深度使用条件期望 range。Opacity>=.8 的六视角平均 RMSE129.463mm、MAE67.264mm、Bias−23.480mm、coverage99.6435%。原 N1 RGB validation PSNR/SSIM 未取得（训练 batch PSNR 不可替代）。N1 外观较好但深度误差大；点云含噪声。原始 checkpoint `results\scene_chair_002_full\track_n\gt\checkpoint.pt`。

## 4. Phase III — V0.8 最重要的正向融合实验

P1 Raw map 通过 GT LiDAR SE3 对齐到已知 RGB 世界坐标，建立 voxel=.01m、trunc=.04m 的 TSDF、free space、hit/views；点到空间场、空间场到相机深度、几何约束 NeRF、RGB/NeRF 颜色投影融合。固定空间场和 GT RGB 姿态，加载 N1 checkpoint 再训练5000步。RGB-only 等预算消融已完成（`--geometry-weight 0`）。

六个 validation view 等权平均（400px，GT target mask，仅 opacity>=.8 有效 range；各配置有效射线集合可能略不同）：

| 配置 | PSNR dB | Target PSNR | SSIM | RMSE mm | MAE mm | Bias mm | coverage % |
|---|---:|---:|---:|---:|---:|---:|---:|
| N1 20k | 未取得 | 未取得 | 未取得 | 129.463 | 67.264 | -23.480 | 99.6435 |
| RGB-only 25k | 34.577 | 28.408 | .965644 | 131.586 | 68.527 | -20.540 | 99.7148 |
| Guided 25k | 30.371 | 26.290 | .940006 | 75.468 | 40.067 | -2.769 | 99.8647 |

核心结果：相同初始 checkpoint/训练图像/额外5000步，Guided 比 RGB-only RMSE下降42.65%、MAE下降41.53%，PSNR下降4.21dB；六视角均改善。比 N1 下降41.71%。证明该受控场景的初步几何监督收益，不能声称普遍提升或统计显著。外观-几何权衡是本次配置的观察，不是不可避免的理论定律。正式文章应注明 mask/coverage、GT assisted、单次训练、随机采样可能差异及额外几何计算预算。

## 5. Phase IV — V0.9 跨模态坐标、姿态

在 P1 第一帧 LiDAR native metric frame 构建 TSDF，不使用 V0.8 对齐后的场/网络。每个 SfM 子模型多初值 Sim(3) ICP、free space 与首个表面可见性门控；盲模式两个模型均拒绝。Controlled 模式用 GT RGB camera centers 与 GT LiDAR trajectory 提供初始 Sim(3)，不替换个别相机 GT 姿态。Geometry-constrained sparse BA + PnP 组合得到42/78训练相机（原始两个模型最多41个注册记录，不能把多出的20个说成 PnP 新增；准确新增数量需 refine_status）。BA reprojection 0.425→0.410、0.615→0.594px。初始 ATE27.0933mm，rotation.849548°。评价只用 LiDAR centers 的 SE3，不重新拟合 RGB camera centers。V0.9 joint 5000 steps scratch 结果 ATE26.9533mm、rotation.798653°，收益很小；reprojection loss .0313→.5273。训练损失不是 px RMSE。

## 6. Phase V — V1.0 实现与最终结果

V1.0 保留同一 native P 场和 controlled 初始化；新增 ray-constrained Sim(3) 多尺度候选、固定射线对应的局部优化及重新 raycast 检查；可见性改善却未解决尺度退化。Model0/1 controlled scale .230701/.190473，V0.9 blind .113783/.065515，V1.0 blind .066292/.050956，均触及下限。V1.0 候选尺度相对 controlled 缩小71.27%/73.25%。不能放宽 gate 强行通过。潜在原因：缩短相机轨迹与稀疏点云局部贴合，缺少独立跨模态尺度约束。未证明数学不可辨识性是唯一原因。

Guarded alternating：重投影权重 .001（V0.9 .0001），500步 warmup，周期250步原始 LiDAR 射线检查，固定视觉锚点检查及回退。Guarded 日志76,871接受更新，15,379拒绝或零更新，41/42相机有锚点，18轮射线 gate、4次 rollback。最终重投影 loss .04905（比 V0.9 .52729 低90.70%），但真实姿态和渲染精度变差；三种变化未独立消融。

V1.0 Fixed / Guarded / Round2 都实际运行。推荐 Fixed（显式 `--optimize fixed`，源码默认仍 alternating）；V0.8 Guided 保留为 known-pose 高精度实验。统一 CLI 输出、分源证据、保守反向融合、闭环反馈均已通过实际运行。V1.0 使用42 estimated cameras、controlled GT-assisted initialization，5000步 scratch，Round2 复用 Guarded checkpoint/poses/fused TSDF 再2000步。

| 配置 | ATE mm | Rotation deg | PSNR dB | Target PSNR | SSIM | Neural RMSE mm | MAE mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0.9 Joint | 26.953 | .798653 | 26.205 | 23.469 | .860673 | 128.774 | 56.705 |
| V1.0 Guarded | 27.725 | .869835 | 26.003 | 22.170 | .824598 | 143.207 | 70.810 |
| V1.0 Round2 | 27.041 | .853064 | 25.904 | 21.949 | .841899 | 128.055 | 60.308 |
| V1.0 Fixed | 27.093 | .849548 | 26.840 | 23.505 | .861649 | 116.073 | 50.871 |

Fixed 比 Guarded RMSE低18.95%，六视角都改善；与 V0.9 Joint 低9.86%。交替训练与固定训练神经网络更新次数可能不同，不是纯姿态自由度消融。Round2 比 Guarded RMSE低10.58%，但额外训练2000步的贡献未排除；目前缺少相同 checkpoint/poses + 原始 TSDF + 2000步的对照。不要把 Round2 改善全部归因于反馈。

反向融合：M track>=3、重投影<=2px、LiDAR first-hit 差<40mm；N opacity>=.9、termination std<=60mm、其他训练视角25mm内支持、LiDAR first-hit 差<40mm。仅更新已观测 TSDF band；free/hit/view counts 和 unknown space 保持；M/N 权重上限15%/10% P band weight。zero crossings 是点采样，不是 watertight mesh。三个配置实测：

| 配置 | M accepted/input | N accepted/input | Changed voxels | max TSDF shift mm | Original common-ray RMSE mm | Fused RMSE mm |
|---|---:|---:|---:|---:|---:|---:|
| Guarded | 948/1326 | 8841/9165 | 58393 | 5.059 | 81.843 | 81.560 |
| Round2 | 926/1300 | 9022/9429 | 59261 | 5.060 | 81.842 | 81.634 |
| Fixed | 960/1345 | 9291/9662 | 60958 | 5.061 | 81.843 | 81.695 |

TSDF mean-view RMSE 改善0.345%、0.254%、0.180%；各 run 共同射线数28326，但跨 run 射线集合未必相同。Guarded 六视角均轻微改善，Round2 0070、Fixed 0080 局部退化。TSDF evaluation 200px，NeRF400px，不能直接作为严格同射线对比。反向融合实际运行证明功能可行，不证明显著精度增益；源计数不变是日志记录，不代表独立性。最大体素变化不是实际表面位移。

## 7. 工程文件、运行及演示路径

核心发布包 `USF_V1.0_core.zip`，保持原 V1.0 算法代码不变。`usf.py` 统一入口；`usf10_core.py` Sim3/反向更新；`usf09.py` 原生场/BA/PnP/NeRF 姿态优化；`usf08.py` TSDF/geometry supervision/color/eval；`track_n.py` NeRF，`common.py` 读写/姿态/评价。附 synthetic tests、requirements、可选 reproduction 工具及小型结果记录。数据集、权重、外部软件、COLMAP DB、完整空间场/点云不包含。依赖及准确路径看包内 README。

原工程 `E:\A0Render\Render\reconstruction\USF_V10`；输出 `E:\A0Render\Render\results\scene_chair_002_full\usf_v10\controlled\fixed`（推荐）、guarded、round2。V0.8 `usf_v08\raw\guided` / rgb_only；V0.9 `usf_v09\controlled\joint`；P1 `track_p\raw\merged.ply`；M1 `track_m\raw_sensitive\model_0.ply` / model_1.ply（不同坐标，需先变换）；N1 `track_n\gt`。

推荐命令（已有 fixed 无需重训）：

```bat
conda activate usf
cd /d E:\A0Render\Render\reconstruction\USF_V10
python usf.py reconstruct --mode controlled --optimize fixed --run-name final --steps 5000
python usf.py evaluate --mode controlled --run-name final
python usf.py render --mode controlled --run-name final
python usf.py field-evaluate --mode controlled --run-name final
```

新会话展示可从 `controlled\fixed\surface_fused.ply`（彩色零交叉可见子集）、`fused_zero_crossings.ply`、`appearance.npz`、`evaluation_only_validation\*_rgb.png`、`*_range.npy` 等开始；`surface_confidence.ply` 在 V1.0 root。用 Open3D 查看，注意坐标系对齐；不能将 M 原始模型与 P 直接叠加。原始点云和融合点云需统一视角展示。优先制作 RGB-only/Guided 同视角 RGB+depth 对比（0010/0020/0050/0080），不只展示漂亮的彩色点云。若要新建可视化脚本，先检查实际文件、像素分辨率和 range mask。

## 8. 后续任务、限制与发布口径

建议冻结 V1.0，不再调参追求盲对齐通过。正式报告用英文，标题建议：**Unified Spatial Reconstruction Framework (USF): A Research Prototype for Cross-modal Geometry, Radiance and Sensor Pose Fusion**。重点是可控仿真、数学推导、等预算 P→N 42.65% RMSE 改善、双向证据更新、定量失败分析；不要宣称 SDF/NeRF 融合首创、完全自主通用重建或所有模态独立。先完成报告、README、原理图和演示；必要时整理后续验证路线。

未完成/必须注明：Windows Intel OpenMP duplicate DLL 冲突未根治，早期用不受支持的 KMP_DUPLICATE_LIB_OK=TRUE 绕过，实际正式运行是否仍启用未确认；严格 benchmark 前修复并重跑。仅单椅子场景、单次训练、validation 选择策略，独立 test 尚未评价；M1.2 未执行；Round2 等预算对照缺失；M-only/N-only reverse、uniform confidence、guard/weight 独立消融、噪声/缺模态/多场景未完成；LiDAR pose 固定、unknown 不扩张，盲尺度退化，未实现任意模态推断及全部传感器同时优化。V1.0 固定姿态推荐只适用于当前实测条件，不是全局最优结论。

数据来源：本会话上传的 `metrics(7).json`、`depth_metrics.json`、P1 metrics(3–6)、V0.9 joint log、V1.0 guarded/fixed/round2 logs、pose_guard/pose_metrics/field_update/field_evaluation_validation/history JSON；RGB-only 六视角来自用户最后粘贴的终端结果，发布包内转录为 JSON。CSV 是据上述数据计算的六视角等权平均，不是新实验。Phase I 历史结果需从原始实验文件再核查以用于正式论文。代码/依赖安装包不是完整复现实验数据。请在新会话开始时读取本文件与核心 ZIP README，按用户具体要求执行。
