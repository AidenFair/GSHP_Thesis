# TCA-SVM-AD

论文：Ron van de Sand, Sandra Corasaniti, Jörg Reiff-Stephan. **Data-driven fault diagnosis for heterogeneous chillers using domain adaptation techniques**. *Control Engineering Practice*, 112, 104815, 2021. [出版页](https://doi.org/10.1016/j.conengprac.2021.104815)；[共同作者公开上传的完整预印本](https://www.researchgate.net/publication/351037343_Data-driven_fault_diagnosis_for_heterogeneous_chillers_using_domain_adaptation_techniques)。方法细节按预印本核对，未将其冒充最终出版版本逐字复现。

## 实现与原文对应

| 原文位置 | 本地实现 |
|---|---|
| §2.3，式(4)–(5) | RBF核TCA，MMD对齐、方差约束、广义特征分解；支持未参与训练的新样本投影。 |
| §2.4.2，式(8)–(9) | 每类独立的一对其余SVM；移除离边界远的源样本，加入间隔内接近±1边界的目标伪标签样本；稳定伪标签的权重按存续轮次二次增长。 |
| §2.4.2 | 任一侧无可用目标间隔样本即停止；源样本惩罚系数保持不变，保留源域信息。 |
| §2.4.3、§4.1 | 源域3折选择SVM参数；反向适配回源域计算宏F1；以0.6筛选候选。 |

## 303/304适配与限制

- 输入为当前时刻的CORE18，类别为共同的0–5。未虚构原文所需但本项目缺失的制冷剂物性、流量、焓和COP。既有数据未额外实施论文实验台的稳态过滤。
- 仅目标适配集参与TCA与伪标签训练；不读目标真实标签及最终测试标签。数据划分由上级`common.py`完成。
- 默认抽取500条源域、1000条无标签目标域，采用精确核矩阵，未将全部数据宣称为已训练；数量对应预印本实验的训练规模。源域抽样保证类别覆盖，目标域均匀抽样。抽样索引保存。
- 保留原文的TCA维数候选10/15/20/25/30及μ=1。核带宽采用中位距离；SVM及适配参数的搜索范围是本项目的明确实现选择，不声称为作者未公开的范围。
- 原文同时报告合格模型的平均成绩与目标域最佳成绩。为避免用测试答案选模型，这里返回**源域反向宏F1最高**的单个模型，并保存全部候选记录。若无人达到0.6，会明确标记未通过筛选。
- 每个二分类器至多100轮；另保留每侧至少一个源样本，避免数值退化。停止后会用保留下来的伪标签再拟合一次。这些保护措施有明确记录。
- 核TCA和SVM在CPU上运行；本方法不需要GPU或API。

## 运行

在项目根目录的PowerShell中：

```powershell
& 'D:/Anaconda3/envs/llm/python.exe' -s -u 'Experiment 2.0/Comparative experiment/TCA_SVM_AD/run.py' --direction both
```

附加`--smoke`仅做小规模流程检查，结果不能当作正式对照成绩。通过`--tca-source-cap`、`--tca-target-cap`调整抽样量；完整核分解的内存及时间会随样本数显著增长。

`method.py`为算法，`run.py`为入口。运行输出包含模型`model.joblib`、抽样索引、全部循环验证记录与选择说明；共用入口另保存预测和评估结果。
