# VTMamba本机训练

入口：`train_VTMamba.py`。脚本用完整新版“_噪声.csv”训练，不调用知识库或LLM。

使用Conda `llm` 的Python 3.10解释器。该Conda目录无写权限，CUDA版PyTorch及科学计算依赖装在 `Code/.venv`；脚本会优先加载这套依赖，避免用户目录中的CPU版PyTorch覆盖它。

```powershell
& 'D:/Anaconda3/envs/llm/python.exe' -s -u './Code/train_VTMamba.py'
```

全量数据按 `label_id_clean` 分层：每个类别内部按时间先80%训练、后20%测试，双方均覆盖全部类别。这不是全局时间先后划分。

| 机组 | 完整数据行数 | 训练行数 | 测试行数 | 有效训练窗口 | 有效测试窗口 |
|---|---:|---:|---:|---:|---:|
|303|232980|186381|46599|184831|45360|
|304|235919|188733|47186|186770|44900|

30步窗口必须完全属于同一分区，且不能跨越超过2分钟的时间缺口。使用全部有效训练窗口，步长1；训练窗口与测试窗口不共用原始行。预处理仅拟合训练行。

两个模型依次在RTX 5080 GPU上训练，各固定100轮，BF16混合精度，SSM状态FP32。实测批量后自动选择，给桌面显示预留显存。测试集不参与选模型；最终在全部有效测试窗口上计算指标。

最终权重保存到：
- `Model/VTMamba/VTMamba_303.pt`
- `Model/VTMamba/VTMamba_304.pt`

日志、训练曲线、完整测试预测、各类指标、划分端点和运行状态保存到 `Code/Output/local_llm_vtmamba_20261012/`。最终权重只有在对应机组训练完成后才写入；中间状态每10轮保存。退出聊天不会终止已启动的隐藏后台训练进程。

`label_id_clean`是数据集参照标签，尚不等同于独立现场核验的真实故障标签。

活动代码保留整体实验入口main.py、训练入口及必需的 `data.py`、`model.py`、`predict.py`、`__init__.py`。42个暂不需要的代码/快照文件已移除；压缩源码备份与逐文件校验清单位于 `Output/maintenance/`。历史实验输出和模型保留。

CUDA轮子安装来源：[PyTorch官方版本说明](https://pytorch.org/get-started/previous-versions/)，使用2.8.0+cu128。

## 当前整体实验：本地执行、云端vLLM

`main.py`运行VTMamba + Knowledge_Base 2.0 + DeepSeek-R1-Distill-Qwen-32B。四项任务为303→303、303→304、304→303、304→304，各150条，共600条。303每类21–22条；304每类25条。抽样仅从已训练模型的留出测试集进行，同一目标机组复用相同样本。

本机负责抽样、VTMamba推理、BGE-M3向量化、Qdrant检索、提示词、调用与结果记录。云端只运行vLLM，接口绑定127.0.0.1:8012，经SSH转发访问，不接收测试真值。

机组画像固定提供；按目标机组过滤，向量检索4条类别知识；当前观测相对高低沿用知识库基准，不引入时序规则。现有知识库来自两台机组完整数据，因此本轮属于有目标知识辅助的跨机组实验，不是完全独立知识留出的跨域验证。

输出：`Code/Output/vtmamba_kb2_32b_150_20261012/`。
- `samples_303.csv`、`samples_304.csv`：固定抽样及参照标签。
- `protocol.json`：配置、范围与输入哈希。
- `retrieval.json`、`requests.json`：本地检索证据和实际请求。
- `responses.jsonl`：逐条模型回复，完成一条即保存。
- `results.json/csv`：VTMamba单独及组合准确率、宏F1、错误数。
- `status.json`、`run.log`、`stderr.log`：进度和日志。

解释器仍为Conda llm，复用Code/.venv依赖。SSH密码仅通过进程环境变量GSHP_SSH_PASSWORD传入，不写入代码、结果或命令行。可以用GSHP_SSH_HOST、GSHP_SSH_PORT、GSHP_VLLM_PORT覆盖连接参数。再次运行会复用同一协议下已经保存的回复。实验完成不会自动关闭云端vLLM。


## 当前改进轮：跨域＋固定正常中位数

`main.py`当前只运行303→304与304→303，各150条，共300条。
每条提示词最前面固定提供目标机组23个观测变量的正常工况中位数；来自当前完整新版数据的label_id_clean=0，已与知识库已有统计逐项核对。正常参考值不作为硬性阈值。
为单独比较此项改动，直接复用上一轮相同测试样本、VTMamba预测概率、检索证据和其余提示词。上一轮main.py已保存在其结果目录的main_snapshot.py。
本轮输出：`Code/Output/cross_normal_medians_150_20261012/`；其中normal_medians.json保存本轮固定参考数值，requests.json保存实际完整提示词。所有实验仍在本地执行，云端只提供vLLM。


## 模块隔离实验（2026-10-12）

`main.py` 提供两个独立开关：

- `--isolate-vtmamba`：隔离 VTMamba，仅保留检索知识、CORE18 当前数值和类别清单；不发送模型预测、概率或可信度。
- `--isolate-knowledge-base`：隔离知识库，不读取检索结果或发送知识、画像、正常参考；保留 VTMamba、当前数值和任务类别清单。
- 两个开关同时使用：仅当前数值和类别清单；不加开关：两个模块均启用。

所有模式使用相同的 300 条历史测试样本，按模式保存到 `Output/cross_ablation_<mode>_150_20261012`，支持断点续跑。隔离 VTMamba 后，方向名仅表示原样本分组，不代表发生了源模型迁移。类别清单属于任务定义，所有模式均保留。启用知识库时复用原始23变量查询得到的同一组 top4 检索知识，LLM 当前样本段只提供18变量。

本轮启动参数：`python -s -u main.py --isolate-vtmamba`。


## 当前策略：Top-2类别直接选择知识

此节替代上节的缓存RAG知识策略。main.py直接从Knowledge_Base.jsonl读取目标机组Top-2候选类别对应的数据特征、直观证据变量，最多4条。无向量编码、相似度查询或历史retrieval.json读取；目标机组无此类别时明确记录缺失，不用源机组知识替代。

当前组合：默认两个模块启用；`--isolate-knowledge-base`只保留VTMamba；两个隔离开关同时使用则只保留观测及类别清单。由于选择知识依赖VTMamba，单独使用`--isolate-vtmamba`会明确报错，不能作为纯知识库消融。旧版消融代码可在Output/maintenance/before_top2_knowledge_20261012.zip中恢复。

新运行输出目录为Output/cross_top2knowledge_<mode>_150_20261012，不与此前结果混合。本次仅修改与本地验证，没有发起新云端实验。


## 2026-10-13：共有类别、Top-2限制实验

本轮屏蔽303独有类别7：从样本真值和概率候选空间同时排除。每个目标域保留类别0～5、每类25条，共150条。保留原有共有类别样本，303额外从训练时保存的独立测试窗口中补22条；不依据预测正确性筛样本。屏蔽后概率保持原值、不重新归一化。
LLM只能从剩余概率Top-2选择；parse也检查候选范围。宏F1和混淆矩阵按全部6类统计，同时记录top2_coverage作为候选准确率上限。知识直接取目标机组Top-2类别对应的数据特征及直观证据，不采用RAG。
本轮输出：Output/cross_top2closed_both_150_20261013。由于样本组成已变，不能直接把准确率变化全部归因于提示词。


## 当前状态：移除子LLM，独立测试知识引擎

main.py已移除7B配置、提示词、解析、缓存、交接和阶段开关；保留32B Top-4流程。7B/32B切换启动器已删除，历史实验结果和快照保留。未恢复云端实验。
固定阈值先验经验已按303/304写入Knowledge_Base.md和Knowledge_Base.jsonl，结构化可执行条件保存在Knowledge_Base/固定阈值先验经验.json。共8个独立规则，303适用7条、304适用6条。原规则条件未改，未命中不沿用旧类别5兜底。
Knowledge_Engine.py默认先执行候选范围内固定经验，未命中再使用原相对特征及直观区间评分；use_fixed=False可禁用新增固定规则。

运行本地测试：python -s test_Knowledge_Engine.py
读取已保存的300条相同测试观测：每方向150条，类别0～5各25条，类别7继续屏蔽。比较matching_all、engine_all、engine_top4。拒判按错误计入总体准确率，另报决定覆盖率和已决定样本准确率。指标、逐样本结果、详细证据、混淆矩阵、代码与知识哈希写入Output/knowledge_engine_local_20261013。
独立引擎只使用目标机组知识，没有源模型迁移；方向名用于匹配既有实验样本组。仅engine_top4依赖源域VTMamba候选。知识源含目标域统计，所以不代表目标知识完全未知的跨域能力。


当前规则引擎独立测试：test_Knowledge_Engine.py默认每个机组1000条，共2000条；从已保存的独立测试窗口端点按类别均衡抽样（每类166或167条），继续屏蔽类别7。全部候选为0～5，不读取VTMamba概率或Top-4。--samples可修改每机组数量，--seed控制抽样。输出Output/knowledge_engine_1000_20261013；旧150条测试脚本保存在旧结果目录test_snapshot.py。未改变Knowledge_Engine阈值或恢复云端实验。


本轮联合实验：main.py默认每个跨域方向100条，共200条，类别0～5各16或17条。保留同一独立测试池，按seed=0分层抽样，复用源模型已保存概率。Knowledge_Engine在全部6类中独立判断；32B候选=VTMamba Top-4与引擎有效结论并集。引擎为uncertain时不扩展候选。向32B传递原始数值、相关类别知识、规则命中条件、相对高低和匹配分说明，分数不视为概率。输出目录cross_engine_vtmamba32b_both_100_20261013，记录规则、VTMamba和最终准确率。云端只运行32B vLLM，全部编排本地运行。
