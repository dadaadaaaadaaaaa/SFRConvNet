# 四类模型的 Exp2 留出统计：发生分类 F1 修订

本图比较总量精度、发生分类和空间份额分布，修订上一版 F1 的统计对象。总量 MAE、RMSE、R² 和平均 D_shape 继续采用 Hurdle B mean=pμ，沿用上一版的模型、种子和帧。Fiducial4 的 Hurdle 未训练，留空。

## F1 的来源与定义

误差预算脚本 `Results/Exp2_SFR_error_budget_20261206/analyze.py` 引用的索引为 `Results/Exp2_occurrence_F1_TSS_20261205.csv`。该索引同时包含 native、val_cut、gate、mean>0 四种口径。本次直接读取该文件，按训练运行、种子、输出类型唯一匹配，核对帧数，并用保存的 TP/FP/FN 复核 F1=2TP/(2TP+FP+FN)。未重新推理。

- Hurdle F1 使用 `gate`：真类 Y>0，预测类 p≥τ，τ 为已有验证集校准阈值，未使用 out 标签调阈值。
- 普通 UNet 使用 `native`：真类 Y>0，预测类 Ŷ>0。没有对 UNet 额外施加 val_cut。
- mean 图的 Ŷ>0 支持集 F1 为另一统计对象。pμ 通常保留大量极小正值，其支持集几乎覆盖全图，因此假阳性很多，F1 约为 0.15–0.18。该数值不能充分表达发生概率头的分类能力。
- 本次 Hurdle F1 与总量/形态指标有不同输出判据，已在图副标题与口径说明明确标注。F1 的两个模型采用各自原生分类规则，阈值处理存在差异，图中不作纯架构因果解释。

| 留出星系 | UNet F1（native） | Hurdle B F1（gate） | Hurdle 种子 |
|---|---:|---:|---:|
| Fiducial | 0.450935 | 0.890837 | 43 |
| Fiducial4 | 0.520631 | 未训练 | — |
| Fiducial7 | 0.420655 | 0.678125 | 42 |
| Model0.75 | 0.438254 | 0.862530 | 42 |

`metrics.csv` 保留 F1_output、F1_threshold、TP、FP、FN，`hurdle_B_all_seeds.csv` 保存三个可用种子；F1_mean_support 保留前版物理单位转换后计算的支持集诊断值。严格零/正判据对下溢舍入敏感，该诊断列可与直接对原始导出计算的 mean>0 略有差异。主图 gate F1 完全使用已存索引值。

## 其余数据与复现

其余统计读取、单位、D_shape 正帧平均定义、缺失项补计方式与相邻 `four_model_statistics_20261206` 的说明相同。未改历史预测及结果。`sources.json` 保存实际读取文件的 SHA-256。固定模型点估计不包含种子不确定度或显著性推断；历史 CNN 与网格模型存在训练设置差异。

```powershell
& D:/conda_envs/physics_ai/python.exe VisualScripts/ResultAnalysis/plot_four_model_statistics.py --output-dir VisualScripts/ResultAnalysis/outputs/新的目录 --f1-mode gate --qa-scripts C:/Users/augus/.agents/skills/nature-figure/scripts
```

实际运行绘图脚本通过。渲染面板对齐 PASS；PDF 碰撞 0 fail、0 warn；最小字形 7.5 pt，通过 5 pt 下限。静态检查无失败项，组会大图尺寸、300 dpi PNG、无种子误差棒等提示已按展示用途复核。逐项目视检查五个面板；本次无训练代码修改，未运行训练单元测试。
