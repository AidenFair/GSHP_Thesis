# TCDF-CAN（GSHP 数据适配复现）

论文：Ghalamsiah et al., *Unsupervised domain adaptation for HVAC fault diagnosis using contrastive adaptation network*, Energy and Buildings 337 (2025), 115659. [DOI](https://doi.org/10.1016/j.enbuild.2025.115659)。

这里是按公开方法独立撰写、用于303/304数据的实现，不是作者发布的程序，也不保证复得原 AHU 数据集的数值。

## 实现依据与对应位置

- [作者同题硕士论文完整公开版](https://researchdiscovery.drexel.edu/view/pdfCoverPage?download=true&filePid=13595093910004721&instCode=01DRXU_INST)：第2.1节 TCDF；第2.2节 CAN；第3.2节数据处理与 ResNet-18；第3.3节训练。
- [CAN 原始论文](https://arxiv.org/html/1901.00976v2)：条件 MMD 的类内项减类间项、球面 K-means、类感知采样。
- [TCDF 作者实现](https://github.com/M-Nauta/TCDF)：注意力候选筛选和 PIVM 验证的算法依据；本项目未复制其源码。

| 原方法步骤 | 本地代码 |
|---|---|
| 每个被预测变量有独立的注意力深度可分离时序网络 | `causal.py / CausalPredictor` |
| 自身输入滞后一拍、注意力大间隙筛选、置乱干预验证 | `causal.py / discover_graph` |
| 因果关联变量相邻排列 | `causal.py / feature_order` |
| 两域训练数据共用 Min-Max，30步窗口居中填充224×224，复制三通道 | `method.py / CAN.forward` |
| ResNet-18，源/目标独立 BN | `method.py / CAN` |
| 源类别中心初始化球面 K-means，过滤远离中心及样本不足的类别 | `method.py / spherical_cluster` |
| 类感知源/目标采样，源 CE + 多层 CDD | `method.py / fit_predict` |

## 必须说明的适配与边界

1. 原文为24个 AHU 变量和10个类别；这里是现有18变量、303/304共同6类。窗口长度保持30；训练端点沿用共用数据协议，未强制原文的步长5。
2. 原文人工依据因果图排列 AHU 变量；这里对新变量采用确定性的加权图遍历，结果保存在 `feature_order.json`，不是宣称原文给出了自动排序算法。
3. TCDF 在独立连续窗口上联合训练，不把断开的时段拼成时间序列；它与原版整段序列训练不同。默认至多4096个源正常窗口、30轮。3层、核宽3、PIVM阈值0.9均公开记录；除0.9外未声称为原文最优参数。
4. 使用源域正常数据学习因果顺序，CAN 不获得目标故障标签或目标正常标签。Min-Max 只拟合源训练及目标适配数据，不含最终100条测试窗口。
5. 原文未提供本 GSHP 任务的超参数。当前为固定配置、固定轮数，尚未做仅基于源验证集的系统调参。默认 ResNet 从随机权重开始；若需要预训练骨干，可用 `--backbone-weights` 指定本地 torchvision ResNet18 权重，程序不会隐式下载。
6. 默认对全部训练窗口进行每轮聚类。`--cluster-max-windows` 为显式加速近似，默认0关闭。网络批大小最多32，避免224像素画布撑满本机显存；未缩减正常运行的网络层数。
7. `--smoke` 仅检查端到端可运行：2轮、每轮2步、64像素画布、小样本。这种输出不能当作诊断准确率结论，也不代表正常配置的224像素训练。

## 运行

在 `GSHP Thesis` 目录中：

```powershell
& 'D:\Anaconda3\envs\llm\python.exe' -s -u '.\Experiment 2.0\Comparative experiment\TCDF_CAN\run.py' --direction both --device cuda --run-name formal_01
```

单方向改为 `--direction 303to304` 或 `--direction 304to303`。每次正式重跑使用新 `--run-name`。

`run.py` 是入口；`method.py` 是 CAN；`causal.py` 是两篇因果方法共用的 TCDF 实现；`test_method.py` 验证 CDD、聚类、时序因果方向和图处理机制。`Output/<run-name>/<方向>/` 保存独立的数据协议、参数、训练过程、权重、逐条预测和指标。
