# Hurdle A：三个留出星系的 SFR history

`sfr_history_symlog.png/pdf/svg` 为主图，Fiducial、Fiducial7、Model0.75 自上而下排列。每行展示真实总 SFR、Hurdle A mean 总 SFR、MACER-LR baseline。三折统一使用 seed42，Model0.75 A 当前仅该种子有完整导出。Fiducial4 尚未训练 Hurdle。

`sfr_history_linear.png/pdf/svg` 为相同数据的线性轴补充图。两种版本全部共享 xlim=(0.5,12.5) Gyr、ylim=(0,100) M☉/yr，刻度在各行一致。主图采用 symlog，linthresh=1e-4 M☉/yr，可展示严格零值。PNG 为 300 dpi；SVG/PDF 为矢量格式。

## 来源与语义

沿用项目 Python 绘图流程及此前历史图的真值黑色、预测红色、baseline 绿色。图的目的为在统一坐标下比较 Hurdle A 对各整星系留出轨迹的恢复情况，类型为纵向 quantitative grid；三行对应不同留出物理历史，不合并为平均轨迹。

Fiducial 使用已有 `Fiducial_Hurdle_Comparison_20261121/out_series.csv` 的 A42_mean；另两折使用已有 `Hurdle_Model075_Fiducial7_Comparison_20261124/frames.csv.gz` 中 A mean、seed42。全部输入序列已是物理单位 M☉/yr；未再次乘单位或体积。没有重跑模型推理。baseline 与模型按 UID 一对一配对，核对时间和真值；所有帧保留，没有平滑或抽稀。`history.csv` 保存实际绘图数据，`sources.json` 保存来源文件哈希、训练目录、帧数、时间范围、缺失段及 MAE 核对结果。

相邻时间间隔超过该星系 median(dt) 的 5 倍时断线，并用灰色标出缺失区间，不跨缺失段插值。该规则得到 Fiducial 三段、Fiducial7 两段、Model0.75 零段。样本数分别为 8429、7025、954。轨迹描述固定模型的单次训练结果，不代表多种子均值或不确定度；相邻帧高度相关。

## 验证与复现

实际运行绘图脚本通过：逐 UID 配对、时间单调无重复、有限非负、样本数与既有统计一致；三个模型总量 MAE 与已保存值在 1e-12 容差内一致。两版渲染面板对齐通过；PDF 碰撞均为 0 fail、0 warn；最小字号 7.7 pt，通过 5 pt 下限。静态预检和两版逐面板目视检查完成。静态预检的组会大图尺寸、300 dpi PNG 或单种子轨迹无误差带提示按用途复核。未改动训练代码，未运行训练测试。

```powershell
& D:/conda_envs/physics_ai/python.exe VisualScripts/ResultAnalysis/plot_hurdle_a_histories.py --output-dir VisualScripts/ResultAnalysis/outputs/新的目录 --qa-scripts C:/Users/augus/.agents/skills/nature-figure/scripts
```

脚本默认拒绝覆盖已有目录；更新本脚本的产物时可显式添加 `--overwrite`。
