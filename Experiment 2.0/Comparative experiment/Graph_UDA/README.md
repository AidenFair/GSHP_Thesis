# Graph-UDA（GSHP 数据适配复现）

论文：Ghalamsiah et al., *Graph-based unsupervised domain adaptation for fault diagnosis of HVAC systems*, Building and Environment 289 (2026), 114055. [原文](https://www.sciencedirect.com/science/article/abs/pii/S0360132325015215)，[DOI](https://doi.org/10.1016/j.buildenv.2025.114055)。

`Graph_UDA` 是本项目文件夹简称。实现依据已核实的原文第2.4—2.7节和第3.2节；它是使用303/304数据的独立实现，不是作者程序或原文数值的保证。

| 原方法机制 | 本地对应 |
|---|---|
| 两域正常数据经 TCDF 构造父图 | 共用 `TCDF_CAN/causal.py`，分别拟合源/目标正常窗口 |
| 基准样本按扰动聚类为运行模式 | `source_feature_masks`：K-means |
| 每种故障在各模式下对正常进行二分类，RF重要性>0.01保留变量 | `source_feature_masks` |
| 删除非关键节点，并补通经被删节点的原路径 | `collapse_graph` |
| 节点值为故障减基准，再正负分别归一化，保留符号 | `NormalReference`、`signed_scale`；对应原文式(4) |
| 目标窗口超过半数点位于基准均值±2倍标准差外，才保留该异常节点 | `NormalReference.residuals_and_mask` |
| GCN源分类CE + 最后卷积嵌入均值距离 | `GraphEncoder`、`fit_predict`；对应原文式(5)的线性MMD |

## 使用我们数据时的适配

1. 原 AHU 数据有同扰动条件下的成对正常基准；303/304没有这种配对实验。这里在各自训练正常窗口中，按冷冻水/冷凝水进水温度均值寻找最近基准。它是可审计的匹配近似，不能声称获得真实反事实基准。源与目标各自独立匹配。
2. 原扰动为室外温湿度和时间；新数据缺少同类测点。默认使用上述两个进水温度作为运行条件代理，通过 `--disturbance-indices` 可修改。代理变量本身可能受故障影响，这是本数据适配的限制。
3. 原文按日运行TCDF并聚合父图；这里在独立连续30步窗口上联合训练。其预测、注意力和PIVM机制保留，日级聚合步骤不同，不能将学到的边直接解释为已证明的物理因果。
4. 现有任务含正常类0；源正常样本用与目标相同的统计异常规则构图。没有异常节点时允许空图，由零嵌入进入分类头，不强行捏造异常节点。
5. 父图保留有向边用于路径补通；卷积时使用对称归一化邻接矩阵和自环。采用3层64维GCN。层宽、学习率、MMD权重、3个运行模式为公开默认配置，未宣称这些是原文完整参数表；尚未做源验证集调参。
6. RF 默认每个故障/运行模式最多20000条窗口，基准近邻库最多2048条，TCDF最多4096条正常窗口。这些上限及随机种子是为本地数据规模设置的显式近似；GCN正常训练仍使用共用协议提供的全部训练窗口。
7. 目标故障标签始终不给训练函数；只提供训练段中已确认正常的基准。所有匹配库、缩放、父图和RF均不使用最终测试数据。最终测试仅逐条生成图并推理。

## 运行与输出

在 `GSHP Thesis` 目录中：

```powershell
& 'D:\Anaconda3\envs\llm\python.exe' -s -u '.\Experiment 2.0\Comparative experiment\Graph_UDA\run.py' --direction both --device cuda --run-name formal_01
```

`run.py` 是入口，`method.py` 是图生成与GCN训练；两篇方法复用 `../TCDF_CAN/causal.py`，避免两份TCDF代码出现差异。

`Output/<run-name>/<方向>/` 除通用指标和逐条预测外，还保存两域因果图、源RF选出的变量、空图数量、正负缩放参数和正常基准库。`--smoke` 的小样本、少训练步输出只用于检查运行，不作为实验结果。

机制测试：`TCDF_CAN/test_method.py` 已包含本方法的路径补通、删除节点不影响预测、严格半数判据及正负缩放检查。
