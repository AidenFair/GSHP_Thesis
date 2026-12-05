# 303/304跨机组文献方法复现

这里实现上一轮选出的5篇文献，使用本项目新的噪声版303/304数据，标签列为`label_id_clean`。每篇论文一个子文件夹，算法在该文件夹的`method.py`，入口是`run.py`。文件夹名称是本项目的论文方法简称，不一定是作者的正式模型名称。

**这是迁移到我们数据上的独立实现，不是作者代码，也不保证重现原论文数据集上的数值成绩。两篇尚缺完整方法公式，已单独标为框架适配版。** 每篇的`README.md`说明已核实的原文机制、来源和本地调整。

| 文件夹 | 对应论文 | 核心实现 | 全文核实状态 |
|---|---|---|---|
| `TCDF_CAN` | Unsupervised domain adaptation for HVAC fault diagnosis using contrastive adaptation network，Energy and Buildings，2025，[DOI](https://doi.org/10.1016/j.enbuild.2025.115659) | 时间因果发现、特征排序、图像特征提取、类别条件对比域适配 | 按可获取的作者论文材料和CAN/TCDF原始方法实现；架构与排序的本地替代见子目录 |
| `AWA_Ensemble` | Cross-condition fault diagnosis of chillers based on an ensemble approach with adaptive weight allocation，Energy and Buildings，2024，[DOI](https://doi.org/10.1016/j.enbuild.2024.115007) | 微调模型、带目标监督的DANN、逐样本加权融合 | **框架适配版**；未取得接受稿中的精确权重公式，当前门控网络是本地实现，不能作为原公式引用 |
| `Graph_UDA` | Graph-based unsupervised domain adaptation for fault diagnosis of HVAC systems，Building and Environment，2026，[DOI](https://doi.org/10.1016/j.buildenv.2025.114055) | 正常因果父图、故障子图、GCN和MMD | 已核对方法正文；用现有传感器构造图，缺失AHU扰动与配对基准的替代见子目录 |
| `TCA_SVM_AD` | Data-driven fault diagnosis for heterogeneous chillers using domain adaptation techniques，Control Engineering Practice，2021，[DOI](https://doi.org/10.1016/j.conengprac.2021.104815) | 核TCA、SVM自适应边界、反向循环验证 | 已核对共同作者公开预印本中的关键公式；输入与模型筛选调整见子目录 |
| `HDS_DANN` | Transfer learning based methodology for migration and application of fault detection and diagnosis between building chillers for improving energy efficiency，Building and Environment，2021，[DOI](https://doi.org/10.1016/j.buildenv.2021.107957) | 异构数据处理、正常数据基准、域对抗训练 | **部分复现/框架适配版**；标准化完整公式及测点单位未核实，不能声称完整复现物理标准化流程 |

## 数据与比较口径

- 直接读取`Experiment 2.0/Data`下现有两份新CSV，不复制或改写数据。
- 两个方向：303→304、304→303。共同类别0–5；303独有类别7不纳入本轮封闭集任务。类别筛选和分层划分属于基准构建时已知的信息，不声称整个实验从未使用目标类别信息。
- 复用现有VTMamba按类别时间顺序划定的80%训练、20%测试边界。源域80%中再留出10%作为验证，因此原始数据约72%用于拟合、8%用于验证、20%保留测试。与历史VTMamba直接使用80%训练的设置不同。
- 按30步窗口检查连续性，窗口不跨分区，也不跨超过2分钟的时间缺口。静态方法只读取窗口末时刻的18个变量；时序方法读取完整窗口。输入为现有10个核心变量和8个衍生变量，不虚构原文实验台才具有的测点。
- 最终测试采用此前完整R1实验相同的100条/方向，覆盖6类。核对原CSV哈希、原始行号、端点和标签。测试标签仅由共用评估器读取，不传给训练函数。
- 公共填补、缩放统计只在源域拟合部分计算。论文方法有额外域内标准化时，仅从允许的适配数据计算，并另存参数。
- 目标域可用信息不相同，见下表。历史知识库可能拥有不同范围的目标知识，因此这些结果不能直接解释为“相同信息条件下谁更好”。

| 方法 | 训练阶段获得的目标域信息 |
|---|---|
| TCDF-CAN、TCA-SVM-AD | 无标签的目标域80%适配部分 |
| Graph-UDA | 无标签适配数据，另有从适配部分提供的已确认正常基准 |
| AWA-Ensemble | 每类20个有标签训练窗口、10个有标签验证窗口，各窗口无原始行重叠；当前实现不使用其余无标签适配样本 |
| HDS-DANN | 仅适配部分中已确认正常的窗口，不用目标故障样本训练 |

神经方法默认使用全部符合条件的窗口，可通过参数限制规模。TCA默认按原文实验规模使用500条源数据和1000条目标数据做精确核分解，并记录抽样索引。各方法的参数搜索、训练轮数和源数据用量请以各自配置为准，不声称完全等计算预算。

## 运行

使用已有`llm`环境，并自动引用`Code/.venv/Lib/site-packages`中的现有依赖。没有创建新的CUDA环境，不需要云端或API Key。

在项目根目录的PowerShell中，顺序运行5组、两个方向：

```powershell
Set-Location 'D:\Onedrive\GSHP Thesis'
& 'D:\Anaconda3\envs\llm\python.exe' -s -u '.\Experiment 2.0\Comparative experiment\run_all.py' --direction both --run-name comparison_v1 --device cuda
```

此命令包含两篇明确标注的框架适配版；写论文时应区分这些状态，待完整方法材料可用后再校准。TCA/SVM在CPU计算，即使命令指定CUDA，其核心算法也不使用GPU。

需要独立后台运行时，将命令中的`run_all.py`替换为`launch_background.py`。该Windows启动器脱离临时命令会话，日志保存在`Output/<实验名>/`，启动前检查是否已有同一队列或工作进程。同名队列恢复时追加`--resume`，保留已完成项目。

CAN现在每轮结束原子保存`training_checkpoint.pt`，包括模型、优化器、随机状态与训练阶段，恢复时核对数据协议和配置后接续训练；未完成的一轮会重做。2026-10-25首次中断发生在加入此机制之前，因此当时没有保存的11轮权重无法恢复，原训练记录已另存。其他方法已完成的正式结果不重跑。

单独运行一篇，例如：

```powershell
& 'D:\Anaconda3\envs\llm\python.exe' -s -u '.\Experiment 2.0\Comparative experiment\TCA_SVM_AD\run.py' --direction 304to303 --run-name tca_v1
```

只检查流程可追加`--smoke`；只准备划分可追加`--prepare-only`。`--smoke`强制2轮、每轮最多2批，并缩小数据，**不能用其准确率作为正式结果**。若已存在完成的同名实验，程序拒绝覆盖；修改`--run-name`即可开始新一轮。

正式实验建议保留完整默认数据，选定超参数后用`--seed`重复独立运行。不要根据最终100条测试集反复调参。每篇`run.py --help`列出额外参数。

## 输出文件

每篇结果写在`该方法/Output/实验名/跨域方向/`：

- `protocol.json`：数据哈希、全部选样端点、可用目标信息、分区和预处理统计。
- `config.json`、`environment.json`：运行参数、Python/PyTorch版本、设备和代码哈希。
- `status.json`：准备、训练、完成或报错状态。
- `predictions.csv`：每条测试样本的原始行号、真实类别和预测。
- `metrics.json`：准确率、宏F1、混淆矩阵、总训练及预测耗时、复现限制。该耗时不是单样本在线诊断延迟。
- 各方法另保存模型、训练记录、因果图或循环验证结果，详情见子目录说明。

汇总完成的正式结果：

```powershell
& 'D:\Anaconda3\envs\llm\python.exe' -s -u '.\Experiment 2.0\Comparative experiment\summarize.py' --run-name comparison_v1
```

默认排除冒烟测试。共用文件`common.py`负责数据与评估，`run_all.py`负责顺序启动，`summarize.py`负责汇总；各论文的算法仍保存在各自子文件夹下。

## 首次代码交付验证

首次代码交付时，21项算法/隔离/模型恢复测试通过；5种方法的两个方向共10次真实数据短流程通过。CAN与Graph在现有RTX 5080上验证；CAN另验证了正式224×224输入的CUDA前向与反向计算。记录见`validation.json`与各方法的`Output`。这些短流程成绩不用于论文效果对比；之后按用户要求启动的正式队列为`comparison_20261025_full`。

AWA的完整自适应权重公式和HDS的完整标准化流程仍需取得两篇原文PDF后校准。这两项目前交付的是已标明差异的可运行框架，不是已完成的逐公式复现。
