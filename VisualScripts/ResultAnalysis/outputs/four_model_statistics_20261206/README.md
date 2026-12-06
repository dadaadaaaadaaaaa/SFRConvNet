# 四类模型的 Exp2 留出统计

**口径修订：** 本目录保留 mean>0 支持集 F1 的历史版本。发生概率头的分类能力请使用相邻 `four_model_statistics_20261207` 目录的修订图，该图直接读取已存 gate F1；其余四项指标沿用本图。

图中比较四个留出星系的总 SFR 精度、成星格识别及空间份额分布。沿用此前主对照的训练批次；Hurdle 统一使用 B 组 mean 图。Fiducial4 尚未训练 Hurdle，保留空位并明确标记。PNG 为 300 dpi；PDF/SVG 保留矢量和可编辑文字。

## 数据与指标

- `metrics.csv` 保存主图的 15 行结果。CNN、普通 UNet、Baseline 的总量指标直接读取此前已对齐四折表，未更换 CNN Trial43 等既定对照。
- `hurdle_B_all_seeds.csv` 保存三个已训练留出星系全部 B mean 种子（42、43、44，共 9 行）。主图使用 Fiducial seed43、其余 seed42，沿用既有普通 UNet 种子，选择未依据本次测试表现。
- Hurdle 的 MAE、RMSE 读取各正式训练 `summary.json` 中 out/model/all_samples，总量从 code SFR 乘 0.025 转为 M☉/yr。MAE 与此前比较报告复核。R² 使用同一留出真值总体方差，由已保存 baseline 的 RMSE²/(1−R²) 恢复，按 1−MSE/Var(Y) 换算。
- F1 为汇总全部时间、全部网格后的 micro 二分类指标：2TP/(2TP+FP+FN)。真值及预测分别严格使用 SFR>0 判正，不设额外 epsilon 或概率阈值。Fiducial 普通 UNet 使用已存 precision/recall 换算；Fiducial7、Model0.75 使用已有逐帧 tp、fp、npos 求和。Fiducial Hurdle mean 的原汇总没有分类统计，读取已有预测补计；Fiducial4 普通 UNet 同样补计。没有运行模型推理。
- 平均 D_shape 为逐帧 1−Σ min(Y_i/ΣY, Ŷ_i/ΣŶ)，仅纳入真实总 SFR>0 的帧；预测全零时为 1。Fiducial 共 8396 帧，其余三折分别 8770、7025、954 帧。已有形态表直接复用；Fiducial4 的普通 UNet 从已有地图补齐。Fiducial Hurdle 读取地图时顺带复核已存形态均值至 1e−12。
- Baseline 与 CNN 按用户要求仅展示总量指标，F1 和形态字段留空。Baseline 的 seed=0 表示固定基线。

## 解释边界

Hurdle mean=pμ 通常有大量微小正值，严格 >0 的二分类判据会将它们计为预测成星格。因此本图 Hurdle mean 的 F1 较低；该结果对应连续 mean 图的零/正支持集。发生概率头经阈值分类及 hard 图可产生不同结果，未混入本图。

本次选定模型中，Hurdle 的形态均值在三个已训练留出星系上均低于普通 UNet。Fiducial7 总量 MAE/RMSE/R² 同时改善；Fiducial 的总量指标略差，Model0.75 的 MAE 近似持平、RMSE/R² 改善。结果只描述指定训练运行；未计算种子均值、置信区间或显著性，连续帧也不构成独立重复。历史 CNN 的训练输入、缓存或监督设置存在差异，不能将全部差异归于架构。

## 来源与复现

主要复用此前四折统计、Fiducial Hurdle 比较的 metrics/morphology_scores，以及 Model0.75/Fiducial7 比较的 metrics/frames/sources。`sources.json` 记录每个实际读取文件的 SHA-256；`metrics.csv` 和补充表记录各训练目录。未改动历史结果。

```powershell
& D:/conda_envs/physics_ai/python.exe VisualScripts/ResultAnalysis/plot_four_model_statistics.py --output-dir VisualScripts/ResultAnalysis/outputs/新的目录 --f1-mode mean-support --qa-scripts C:/Users/augus/.agents/skills/nature-figure/scripts
```

图的类型为 quantitative grid，证据顺序为总量误差→发生位置→空间份额。图幅 19×10.4 inch，供组会屏幕展示。复用原柱状图的配色和类别布局，新指标依据上述定义映射。代码包含指标范围、有限性、帧数、正式训练完成状态、重复行、已存 MAE 与形态均值核验。

验证包括绘图脚本实际运行、源码静态检查、PDF 字号检查、渲染后面板对齐及碰撞检查，并目视检查全部面板。未运行训练或训练单元测试。本地 QA JSON 为审计产物，最终图使用 `statistics_overview` 文件；PNG/矢量图提供相同内容。静态检查的组会大图尺寸、300 dpi PNG 和无种子误差棒提示与本图用途一致。
