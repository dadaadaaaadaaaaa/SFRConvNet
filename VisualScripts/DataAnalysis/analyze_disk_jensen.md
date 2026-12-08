# 固定空间粗化中密度矩与成星阈值的分账

`analyze_disk_jensen.py` 读取五组二维盘星系的原生 fine 气体及配对的 12×20 逐块监督产品。输入清单沿用时标研究的 fine 版本。每个粗块含 6×14 个 fine 单元，以 Data-Set-15 体积加权。每帧检查 parent HR UID、时间、守恒体积、粗密度和内能密度、逐块 Y/B/C 与 fine 总真值。每组独立以真实物理时间做梯形积分，超过 1.5 倍名义帧间隔的区间留空。

记体积权重为 $w_i=V_i/V$，以尖括号表示块内加权平均。$h_i$、$g$ 分别为真实气体场在细格和粗格是否通过密度和温度阈值的指示量。$f(\rho)=\rho^{3/2}$，$K=c_\star\sqrt{32G/(3\pi)}$。以下公式为代码单位。逐块真实 SFR 为 $Y$，已保存的完整数据兼容 baseline 为 $L$。原始逐格标签已经乘过体积，真实粗块取和。

$$
F_H=KV\langle h f(\rho)\rangle,\quad F_L=KVg f(\bar\rho).
$$

固定粗格门控的分账为

$$
A=KVg[\langle f(\rho)\rangle-f(\bar\rho)],\quad
B=KV\langle(h-g)f(\rho)\rangle,\quad R=(Y-F_H)+(F_L-L).
$$

$Y-L=A+B+R$ 逐粗格成立。A 非负。B 的正项来自粗格关闭时遗漏的细格，负项来自粗格打开后纳入的阈值外细格。R 保留真实标签与细格自由落体近似的差异，以及完整粗算子与自由落体近似的差异，其中可含时间层、其他时标分支和有限时间步。此分解不要求 LR 仍处于自由落体分支。

另一口径先按细格阈值选定气体。在其非空体积 $V_e$ 中，以条件体积均值定义 $A_e=KV_e[\langle\rho^{3/2}\rangle_e-\langle\rho\rangle_e^{3/2}]$，空集记零。此时余下的阈值/气体选择项是 $KV_e\langle\rho\rangle_e^{3/2}-F_L$。两种 A 各有不同的配对项，不能相加。

净偏差占比使用 $\int \sum_j A_j(t)\,dt / \int \sum_j (Y_j(t)-L_j(t))\,dt$。同时计算已知 HR 的诊断修正 $L+A$ 对逐块和逐帧全星系绝对误差的减少比例，分别先取格点绝对值与先在帧内求和。这些量均为数据描述，不是 UNet 性能估计或可部署输入。输出的 snapshot 物理量和各运行时间加权均值以太阳质量/年表示。

对全部通过阈值的块，定义 $J=\langle\rho^{3/2}\rangle/\bar\rho^{3/2}$，则相对于均匀密度预测的缺额为 $J-1$，相对于细格自由落体结果的缺额为 $1-1/J$。相对起伏较小且高阶矩可忽略时，$J-1\simeq 3\operatorname{Var}_V(\rho)/(8\bar\rho^2)$。计算使用直接的 3/2 阶矩，没有假设对数正态分布或使用低阶展开。在整个块上，阈值切换允许总差额为负。

另以每个 snapshot 的粗分辨率总 baseline 为唯一预测量，拟合 $\hat A=sL$（无截距，物理空间最小二乘）。轮流留出一个运行，其余四个运行等权，运行内部使用上文的时间权重。对照为四个训练运行的加权平均 A，以及始终预测零。该检验只探测全星系总 A 的可预测性，未将 baseline 或 HR 量添加到项目模型输入。模型可通过条件分布学习均值，给定全部粗输入后的条件方差仍须独立估计。

复现命令（请使用新的输出目录）

```powershell
python -m unittest discover -s tests -p test_disk_jensen.py -v
python VisualScripts/DataAnalysis/analyze_disk_jensen.py --smoke --output tmp/jensen_smoke
python VisualScripts/DataAnalysis/analyze_disk_jensen.py --output VisualScripts/DataAnalysis/outputs/jensen_full
```

## 2026-12-08 五组盘星系结果

[全量汇总](outputs/jensen_20261208/summary.csv) 包含 26,132 帧。时间覆盖和真实 SFR 积分已独立与此前时标分析核对一致。下表前四列百分比的分母均为该运行在覆盖区间的累计净低估。末列分母为逐格原始绝对误差的时间积分。

| 运行 | 固定粗阈值 A | 阈值项 B | 其他项 R | 成星气体内部 A（另一种约定） | 已知 A 后逐格绝对误差降幅 |
|---|---:|---:|---:|---:|---:|
| Fiducial | 33.91% | 66.53% | −0.44% | 24.58% | 32.48% |
| Fiducial4 | 39.45% | 60.78% | −0.23% | 21.38% | 36.13% |
| Fiducial7 | 39.34% | 60.66% | −0.003% | 21.75% | 38.19% |
| Model0.75 | 30.60% | 69.40% | +0.001% | 23.78% | 29.48% |
| Model1.1 | 13.35% | 86.65% | +0.002% | 11.89% | 12.81% |

先在各运行独立积分，再将五组的分子、分母分别加总，得到 A 占净低估 35.90%，换用成星气体内部 A 得 21.91%。该汇总给予累计缺额较大的运行更高权重。三组 Fiducial 的帧间缺口未插值。逐帧及逐格计算均使用完整三时标 baseline，R 很小只指时间积分后的净值。

[留一运行预测](outputs/jensen_20261208/heldout_A.csv) 中，粗 baseline 的单参数线性预测在五组上的总 A 均方根误差均低于始终预测零，其中四组优于训练均值。Fiducial4 的 RMSE 为 2.43，略高于均值对照的 2.26 太阳质量/年。这是总 A 部分可预测的直接证据。它没有估计逐格条件方差，也没有实测 UNet 对 A 的单独恢复率。

本轮运行了四项单元测试、五组各三帧 smoke 以及逐块分解的一致性检查。此前近邻分析中的密度矩比例比较的是不同 snapshot 间的差异，不能替代这里的同帧 HR–LR 分解。
