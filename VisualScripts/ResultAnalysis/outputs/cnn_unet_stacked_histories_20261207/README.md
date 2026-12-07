# 普通 UNet 与 CNN：分别纵向合并四折 SFR history

`unet_sfr_history_symlog.png/pdf/svg` 和 `cnn_sfr_history_symlog.png/pdf/svg` 分别为两个模型的主图；对应 `linear` 文件为线性轴补充图。每张图自上而下为 Fiducial、Fiducial4、Fiducial7、Model0.75，每行展示黑色真值、红色模型及绿色 MACER-LR baseline。

全部图共用时间范围 0.5–12.5 Gyr、SFR 范围 0–100 M☉/yr、同一套刻度，与相邻 Hurdle A 历史图范围一致。symlog 线性核心为 1e-4 M☉/yr。图幅 13×13.6 inch，四行，PNG 为 300 dpi，PDF/SVG 为矢量。该纵向 quantitative grid 用于比较固定模型对各留出轨迹的恢复情况。

## 模型与数据

沿用既有 `cnn_unet_histories_baseline_20261111/sources.json` 的四折主对照。Fiducial 的 UNet 为用户指定 seed43，CNN 为 Trial43；其余 UNet 使用 seed42。全部训练目录与实际读取文件 SHA-256 保存在 `sources.json`。`history.csv` 保存绘图实际使用的配对数据。

复用现有预测与原历史图的配对实现，未运行训练或推理。普通 UNet 导出经过正式训练完成状态、manifest、目标契约和留出身份核验。CNN 与 UNet 按 UID 配对并核对 parent、时间与真实总量；Fiducial4 历史 CNN 使用已核验重启段时间映射与绝对时间配对。各星系共同帧数为 8429、8770、7025、954。Fiducial4 的 CNN 多出 46 帧，沿用原对齐规则仅使用 UNet 完整覆盖的 8770 帧，未作新的样本筛选。

三条曲线的物理单位均为 M☉/yr。baseline 采用正式 UNet 同一份 MACER-LR 物理基线；每格 SFR 已积分，总量直接求和。原始导出换算仅乘一次 0.025，不额外乘体积。历史 CNN 的输入、缓存或监督设置存在差异，曲线描述对应实验效果，不推断纯架构因果效应。

与 Hurdle A 图保持相同的缺失段规则：相邻 dt>5×median(dt) 时断线并标灰。没有平滑、抽稀、跨缺失段插值或截峰；脚本在任一值超出统一纵轴上限时阻止导出。固定训练轨迹不表示多种子平均或不确定度。

## 验证与复现

脚本实际运行成功。四折帧数、有限非负、时间严格单调、预测配对均核验通过；四折×三种输出的 MAE 与原统计在 1e-12 容差内一致。四个图的渲染面板对齐通过，PDF 碰撞均为 0 fail、0 warn，PDF 最小字号 7.7 pt。静态预检无失败项；组会大图尺寸、300 dpi PNG 等提示与展示用途一致。两张 symlog 主图全部面板已目视检查。未修改训练代码，未运行训练单元测试。

```powershell
& D:/conda_envs/physics_ai/python.exe VisualScripts/ResultAnalysis/plot_cnn_unet_stacked_histories.py --output-dir VisualScripts/ResultAnalysis/outputs/新的目录 --qa-scripts C:/Users/augus/.agents/skills/nature-figure/scripts
```

脚本默认拒绝覆盖已有目录。历史图和 Hurdle A 图保持原样。
