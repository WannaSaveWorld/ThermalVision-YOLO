# ThermalVision-YOLO

**项目文档：** [复现指南](docs/reproduction.md) · [评测结果](docs/results.md) · [环境配置](docs/environment_setup.md)。

[English](README.md) | **简体中文**

基于官方 Ultralytics YOLO11 的红外与可见光–热红外双模态检测工程。包括数据转换、双分支特征融合、训练、模型导出、后端推理、误检漏检分析和视频跟踪。

优化版已完成全量训练、官方测试集完整评测、ONNX/TensorRT部署和跟踪演示。[实测结果与复现说明](docs/results.md)。

![固定LLVIP测试样例](docs/assets/optimized_detections.jpg)

- LLVIP全部3,463对测试图像：PyTorch/ONNX mAP50 **89.65%**、mAP50-95 **50.38%**；TensorRT FP16 mAP50 **89.61%**。
- FLIR全部3,749帧热红外视频测试图像：行人/汽车mAP50 **56.19%**、mAP50-95 **30.46%**。
- RTX5060、416输入、batch1：TensorRT端到端平均 **23.54ms /42.48FPS**，包含预处理、传输和NMS；20次预热、100次重复单图测量。

双模态模型使用9,123对训练、2,902对验证，训练15轮；FLIR使用10,742张训练、1,144张验证，训练20轮。权重按验证集选取，测试集用于最终评测。旧版96张测试子集结果保留在[历史记录](docs/results_v1.md)，不能直接当作同条件提升对照。

TensorRT完整测试集mAP50-95下降约0.003个百分点。[数值检查记录](docs/results.md#deployment)保留低置信候选框的原始偏差，不冒充严格逐元素一致。

[FLIR采样序列跟踪演示](docs/assets/optimized_tracking.gif)：60帧按顺序播放，5FPS只是演示速度，不报告跟踪准确率。当前不宣称全天候鲁棒性或生产落地。

## 本机运行

项目和独立 Conda 环境均位于 D 盘。不修改其他科研环境或系统 CUDA。PowerShell 中运行：

```powershell
. .\activate.ps1
python -m thermalvision environment
python -m pytest
python -m thermalvision --help
```

本机使用 Python 3.12 与 RTX 5060 约 8GB 显存，实际通过 GPU 检查后保存完整环境版本。TensorRT 10.x 单独安装，首版固定输入尺寸和 batch=1。

## 数据和训练

FLIR 从[官网](https://oem.flir.com/solutions/automotive/adas-dataset-form/)申请获取，LLVIP 从[官方仓库](https://github.com/bupt-ai-cz/LLVIP)获取。原始数据、环境、权重、视频和实验输出不提交 GitHub。

```powershell
python -m thermalvision prepare-llvip --source data/raw/LLVIP --output data/prepared/LLVIP
python -m thermalvision train --config configs/llvip_smoke.yaml
```

FLIR 转换显式指定实际类别 ID，不假定类别数量；LLVIP 保留官方测试集，在训练数据内按文件名前两位分组留验证集。该分组只是文件名启发式，不作为独立场景验证的证明。统一六通道顺序为 `[RGB | IR,IR,IR]`，几何增强共享变换。

默认只进行不超过 3 轮、64 张的小规模测试。完整训练需显式 `--allow-long-training`。保存优化器、混合精度及随机状态，可通过配置 `resume` 续训；设置 `val_images` 后按验证集 mAP50-95 保存最佳模型。小样本指标不代表实际业务效果。

## 推理和评测

完整命令见[英文主文档](README.md)。PyTorch、ONNX Runtime 和 TensorRT 共用预处理与 NMS。自定义双模态模型必须独立检查导出和输出一致性，不能只验证标准模型。

测速区分包含传输的后端往返耗时与端到端耗时，不标为纯 GPU FPS。AP 使用官方 Ultralytics 计算函数，YOLO 标注评测不包含 COCO crowd/ignore 规则。跟踪接口接受连续单模态视频；附带演示使用FLIR同序列有序采样帧，不冒充原生帧率连续视频，也不使用LLVIP静态图拼接冒充跟踪；无轨迹标注不计算HOTA/IDF1。

代码采用 AGPL-3.0-only，保留上游来源；未明确授权的参考代码不复制到本仓库。GUI、多天气完整评测和扩展数据集后置。
