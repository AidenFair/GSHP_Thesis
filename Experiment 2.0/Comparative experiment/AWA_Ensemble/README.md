# AWA_Ensemble

对应 Chen 等人的 *Cross-condition fault diagnosis of chillers based on an ensemble approach with adaptive weight allocation*，Energy and Buildings 325 (2024), 115007。

- [出版社原文与摘要](https://www.sciencedirect.com/science/article/pii/S037877882401123X)
- [作者所在大学的接受稿页面](https://eprints.ncl.ac.uk/302383)
- DOI：10.1016/j.enbuild.2024.115007

**复现状态：可运行的方法适配版，尚不能宣称严格复现。** 2026-10-25 已核对出版社摘要、引言及方法片段。Newcastle 页面列有接受稿，但实际访问返回服务器 500；本次未能取得方法全文。AWA_Ensemble 是本项目采用的文件夹简称，不冒充论文正式网络名称。

## 已核实与代码对应

| 原文可核实内容 | 代码 |
|---|---|
| 将 FT 与改进 DANN 集成 | `fit_predict` 先训练源模型，再产生两个独立专家 |
| 改进 DANN 使用少量目标域类别标签 | `train_dann` 同时优化源域分类、目标域分类和域判别 |
| 每个样本动态分配集成权重 | `AdaptiveFusion` 为两个专家生成两个归一化权重 |

当前明确采用的工程表达是：

`p = softmax(g([x,p_FT,p_DANN]))[0] * p_FT + softmax(g([x,p_FT,p_DANN]))[1] * p_DANN`。

这个门控输入、32维隐藏层、Softmax 表达以及分阶段训练顺序是依据已公开描述构建的本地实现，**不是已经核对过的原文公式**。需要接受稿后进一步核对替换。

## 对303/304的适配

使用共有类别0—5以及同一套18个变量；分类器取当前时刻的值，不使用窗口历史。源模型采用18→128→64的两层MLP，类别输出为6维；域分类器为64→32→2。这些宽度、Adam、学习率、训练轮数及域损失系数均是本项目公开的配置，不代表论文原参数。

先用源域训练数据预训练，并用源域验证集选轮次；FT 和 DANN 使用每类20个目标域带标签样本训练，每类10个独立样本用于验证；训练动态门控时冻结两个专家，也只用上述目标训练标签。分类/域损失为 `CE_source + target_weight*CE_target + domain_weight*CE_domain`，特征提取器的域梯度通过GRL反向。默认不使用其余未标注目标域样本。

原研究还分类故障严重程度。现有GSHP数据没有已核实的严重程度标签，代码只做已有类别分类，不人为制造严重程度标签。数据划分、训练/验证窗口隔离、固定100条最终测试样本由上一级`common.py`管理，方法函数拿不到测试标签。

## 运行

在 `Experiment 2.0/Comparative experiment` 中运行：

```powershell
conda run -n llm python -s -u .\AWA_Ensemble\run.py --direction both --device cuda --epochs 30 --run-name first
```

先检查短流程可加 `--smoke`。这只训练两轮、每轮两步，不能用来汇报论文对比准确率。

## 文件

- `run.py`：命令行入口。
- `method.py`：两个迁移专家及动态门控。
- `test_method.py`：CPU合成数据检查：GRL反向、专家参数确实更新、动态权重、冻结专家不被门控训练改写、保存模型能恢复相同预测。
- `Output/<运行名>/<方向>/model.pt`：两个专家、门控参数与预处理参数。
- `history.json`：各阶段的训练和验证损失。
- `expert_weights.npy`：最终测试中，每个样本的FT/DANN权重；列顺序为FT、DANN。
- `probabilities.npy`：测试样本的六类概率。
- 其他`protocol.json`、`metrics.json`、`predictions.csv`由共用入口保存。

输出的`details.fidelity`固定注明适配状态；在全文核对完成之前，不应在论文中将结果直接称为作者原法的严格复现结果。
