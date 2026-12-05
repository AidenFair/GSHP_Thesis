# HDS_DANN

对应 Zhu 等人的 *Transfer learning based methodology for migration and application of fault detection and diagnosis between building chillers for improving energy efficiency*，Building and Environment 200 (2021), 107957。

- [出版社原文](https://www.sciencedirect.com/science/article/pii/S0360132321003619)
- [出版社方法片段](https://www.sciencedirect.com/science/article/abs/pii/S0360132321003619)
- DOI：10.1016/j.buildenv.2021.107957

**复现状态：部分机制适配版，不能宣称完整复现原文的异构数据标准化。** HDS_DANN是本项目的文件夹简称。2026-10-25可获取摘要和方法片段，未取得全文。

## 已核实与未核实的区别

已核实：原研究先统一异构数据，再用DANN迁移；目标域训练只需要正常运行数据。原文片段提到转为SI单位、稳态检测，以及针对蒸发器出口温度导数的Savitzky–Golay滤波，参数为K=3、M=10。

未核实：完整标准化公式、稳态阈值、神经网络层数与宽度、域损失是否只对源域正常数据计算。代码不把这些未知项伪装为原文参数。

## 当前实现

1. 两个机组统一采用项目的CORE18列顺序，由源域训练数据拟合缺失值填补及Z-score。由于压力单位、表压/绝压、制冷剂型号未经确认，没有擅自做SI换算或制冷剂物性换算。因此这一部分是GSHP数据接口适配，尚未完成原文物理标准化的复现。
2. `steady_mask` 在各自30点历史内检查冷冻水出水温度变化，使用三阶、21点SG滤波。用冷冻水出水温度替代未核实的原文测点，默认阈值0.1原始温度单位/采样步、最后10步取最大绝对变化，这些均是**本项目设定**。它只筛选训练样本，最终100条测试样本全部预测，不通过过滤测试集抬高准确率。若筛掉某类，直接报错，不静默跳过该类。
3. 分类器用源域全部共有类别监督；目标侧仅接收已经确定为正常的训练窗口。默认将源、目标的正常数据输入域分类器，避免把所有源故障都强行对齐到目标正常分布。这个源域选择是明确的本地设计，原文细节待全文核对；可用`--domain-source all`进行敏感性分析。
4. MLP为18→128→64，分类器为64→6，域分类器为64→32→2；优化`CE_source + 0.1*CE_domain`，GRL系数按训练进程增加。模型选择只看源域验证集，不使用目标故障标签或最终测试标签。

模型只读取当前18维值；历史仅用于训练数据的稳态筛选。原文原始传感器、实验装置与GSHP数据不同，上述对应关系应在论文实验设置中明确披露。

## 运行

在 `Experiment 2.0/Comparative experiment` 中运行：

```powershell
conda run -n llm python -s -u .\HDS_DANN\run.py --direction both --device cuda --epochs 30 --run-name first
```

`--steady-threshold`调整训练稳态筛选阈值；`--no-steady-filter`是取消稳态筛选的单独消融选项。阈值应根据训练数据确定，不应根据最终测试准确率挑选。

`--smoke`只做两轮、每轮两步的程序检查，并跳过稳态筛选以免极少数抽样缺类；输出会记录该差异，结果不是科学实验结果。

## 文件

- `run.py`：入口。
- `method.py`：训练稳态选择、分类器、梯度反转和域判别。
- `test_method.py`：CPU合成数据检查：GRL方向、分类/域参数更新、稳态检测不拼接无关窗口、保存模型能恢复相同预测。
- `Output/<运行名>/<方向>/model.pt`：模型及源域预处理参数。
- `history.json`：源分类、域判别及源验证损失。
- `probabilities.npy`：全部测试样本的六类概率。
- `metrics.json`的`details`：训练筛选数量、目标正常样本数量、默认域对齐方式及尚未复现的部分。

在取得原文全文和必要的GSHP测点说明之前，请将此方法标注为“基于Zhu等方法构建的正常目标域DANN适配基线”，不要标注为完整HDS-DANN严格复现。
