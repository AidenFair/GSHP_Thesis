# Knowledge_Base_过程修正

面向 **过程修正 / 噪声实验** 数据的故障分类知识库，样式对齐旧版 `Knowledge_Base/`，供 **LLM Agent 训练与推理** 使用。

## 文件

| 文件 | 说明 |
|------|------|
| `GSHP_故障分类知识库.md` | 人类可读完整知识文档 |
| `gshp_fault_kb.json` | 机器可读本体/规则/图谱/建模配方 |
| `kb_rule_engine.py` | 规则推理引擎（支持 unit=303/304） |
| `rag.jsonl` | RAG 检索块（Agent 语料） |
| `README.md` | 本说明 |

## 快速检查

```bash
cd "Data 2/Knowledge_Base_过程修正"
python kb_rule_engine.py
```

## 与数据对应关系

- 干净：`../303_修正版/` · `../304_修正版/`
- 噪声：`../303_修正版/` · `../304_修正版/`

## Agent 最小闭环

1. 检索 `rag.jsonl`  
2. 调用 `predict_row(测点, unit)`  
3. 结合 `class_card` / `confusion_advice` 生成结构化诊断 JSON  
