"""Reproducible static class profiles of the user-designated current 303 data."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Knowledge_Base'
SRC = ROOT / 'Data/303_修正版/热泵303数据_修正版_噪声.csv'
RAW = ['平均低级电机负载','平均高级电机负载','冷凝器制冷剂压力','蒸发器制冷剂压力',
       'HS压缩机制冷剂排放温度','LS压缩机制冷剂排放温度','冷冻水进水温度','冷冻水出水温度',
       '冷凝水进水温度','冷凝水出水温度','冷凝器制冷剂饱和温度','蒸发器制冷剂饱和温度',
       '过冷制冷剂液体温度','蒸发器制冷剂液体温度','冷凝器压差温度','蒸发器压差温度']
DERIVED = ['load_mean','load_imbalance','ΔP_ref','ΔT_chw','ΔT_cdw','superheat_proxy','subcool_proxy']
BOX = {0:['冷凝器制冷剂压力','HS压缩机制冷剂排放温度'],
       1:['load_mean','冷凝器制冷剂压力'],
       2:['load_mean','HS压缩机制冷剂排放温度'],
       3:['load_mean','HS压缩机制冷剂排放温度'],
       4:['load_mean','冷凝器制冷剂压力'],
       5:['load_mean','HS压缩机制冷剂排放温度'],
       7:['平均低级电机负载','平均高级电机负载','冷凝器制冷剂压力']}
PAIRS = [('平均低级电机负载','平均高级电机负载'),('冷凝器制冷剂压力','冷凝器制冷剂饱和温度'),
         ('蒸发器制冷剂压力','蒸发器制冷剂饱和温度'),('冷凝器制冷剂压力','HS压缩机制冷剂排放温度'),
         ('冷凝器制冷剂压力','冷凝水出水温度'),('蒸发器制冷剂压力','冷冻水出水温度'),
         ('HS压缩机制冷剂排放温度','LS压缩机制冷剂排放温度')]
DESCRIPTIONS = {
0:('双级负载较高、冷凝压力最高的一组',
   '类别 0 的冷凝压力中位数在七类中最高；与类别 4 的平均负载中位数接近，但冷凝压力、HS 排放温度和冷凝水出水温度更高。它不等于本数据中压力最低的一类。',
   '重点比较类别 4 的冷凝压力及温度、类别 1 的双级负载水平。类别 0 与 1 的压力区间存在重叠，不能仅凭一个压力值确定类别。'),
1:('双级负载均处于较高水平',
   '低级和高级负载均较高，两级负载差值通常较小；相较类别 0、4，平均负载更高，冷冻水出水温度较低。冷凝压力中位数低于类别 0。',
   '重点比较类别 0 的更高冷凝压力，以及类别 4 的较低负载。当前过程量不能直接证明导流叶片限位开关的开闭。'),
2:('低负载、HS 排放温度仍较高',
   '双级负载接近零，冷凝与蒸发压力接近，但 HS 排放温度明显高于同为低负载的类别 3、5，HS 与 LS 排放温度差也更大。',
   '与类别 5 优先比较 HS 排放温度，再看 LS 温度和两者温差。这里只描述静态高温低负载组合，不能据此确认油泵是否运行或认定停机后的残余热。'),
3:('低负载、排放温度较低、两侧压力接近',
   '双级负载接近零，HS、LS 排放温度及冷凝水出水温度较低，但冷冻水出水温度的中位数高于其余各类；冷凝与蒸发压力接近，绝对读数高于类别 2 的典型水平。',
   '与类别 5 的低温子群存在重叠，需联合 HS、LS 温度及压力。名称含“电流高”，但这些样本的电机负载典型值很低；未提供独立电流测点及报警锁存说明，不能验证该名称对应的故障原因。'),
4:('双级中高负载、冷凝压力低于类别 0',
   '双级负载均较高，平均负载与类别 0 接近；相较类别 0，冷凝压力、HS/LS 排放温度及冷凝水出水温度较低。相较类别 1，平均负载较低。',
   '最需与类别 0、1 联合区分。不能将“冷凝压力最高”作为类别 4 的数据定义，也不能由本类别统计量推导设备高压报警阈值。'),
5:('低负载主群，排放温度分布较宽',
   '双级负载接近零，两侧压力接近；HS 排放温度整体高于类别 3、低于类别 2，但类内温度分布较宽，单一中位数不能概括所有样本。',
   '与类别 3 的较高温尾部和类别 2 的较低温尾部容易重叠。ΔP_ref 是冷凝压力减蒸发压力，并非旁路独立压差测量，不能据此确认旁路故障。'),
7:('低级高负载、高级接近零的非对称组合',
   '低级负载明显高于高级负载，平均负载只反映两者平均；典型冷凝压力居于低负载群与双级高负载群之间。LS 排放温度通常高于 HS。',
   '应同时读取两级负载，避免把平均负载约 45 理解为两级均中等负载。该组合不能单独证明高级压缩机损坏，仍缺少启停指令和现场测点定义。'),
}


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(x).replace('|', '\\|') for x in r)+' |' for r in rows])


def main():
    f = pd.read_csv(SRC, encoding='utf-8-sig')
    ts = pd.to_datetime(f.Timestamp, errors='raise')
    assert not ts.duplicated().any()
    assert f.label_id_clean.notna().all()
    assert set(f.label_id_clean) == set(DESCRIPTIONS)
    assert f.groupby('label_id_clean').label_clean.nunique().eq(1).all()
    assert np.isfinite(f[RAW+DERIVED].to_numpy()).all()
    formulas = {
        'load_mean':(f['平均低级电机负载']+f['平均高级电机负载'])/2,
        'load_imbalance':abs(f['平均低级电机负载']-f['平均高级电机负载']),
        'ΔP_ref':f['冷凝器制冷剂压力']-f['蒸发器制冷剂压力'],
        'ΔT_chw':f['冷冻水进水温度']-f['冷冻水出水温度'],
        'ΔT_cdw':f['冷凝水出水温度']-f['冷凝水进水温度'],
        'superheat_proxy':f['HS压缩机制冷剂排放温度']-f['蒸发器制冷剂饱和温度'],
        'subcool_proxy':f['冷凝器制冷剂饱和温度']-f['过冷制冷剂液体温度']}
    formula_errors = {c:float(abs(f[c]-v).max()) for c,v in formulas.items()}
    assert max(formula_errors.values()) < 1e-8
    low,high=f['平均低级电机负载'],f['平均高级电机负载']
    conditions = {
        '双级负载均 ≤10':(low<=10)&(high<=10),
        '双级负载均 >50':(low>50)&(high>50),
        '低级 >60 且高级 <10':(low>60)&(high<10),
        '冷凝压力 > 蒸发压力':f['ΔP_ref']>0,
        '|冷凝压力−蒸发压力| ≤10':abs(f['ΔP_ref'])<=10,
        '冷冻水进水温度 > 出水温度':f['ΔT_chw']>0,
        '冷凝水出水温度 > 进水温度':f['ΔT_cdw']>0,
        'HS 排放温度 > LS 排放温度':f['HS压缩机制冷剂排放温度']>f['LS压缩机制冷剂排放温度']}
    data={'source':str(SRC.relative_to(ROOT)),'sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),
          'n':len(f),'time':[str(ts.min()),str(ts.max())],
          'missing':{c:int(v) for c,v in f.isna().sum().items() if v},
          'constants':{c:str(f[c].iloc[0]) for c in f if f[c].nunique(dropna=False)==1},
          'formula_max_abs_error':formula_errors,'classes':{}}
    for cls,g in f.groupby('label_id_clean',sort=True):
        cls=int(cls)
        stats={c:{'min':float(g[c].min()),'p10':float(g[c].quantile(.1)),
                  'p25':float(g[c].quantile(.25)),'median':float(g[c].median()),
                  'p75':float(g[c].quantile(.75)),'p90':float(g[c].quantile(.9)),
                  'max':float(g[c].max()),'mean':float(g[c].mean()),'sd':float(g[c].std())}
               for c in RAW+DERIVED}
        mask=pd.Series(True,index=f.index)
        bounds={}
        for c in BOX[cls]:
            bounds[c]=[round(stats[c]['p10'],2),round(stats[c]['p90'],2)]
            mask &= f[c].between(*bounds[c])
        matched=f.loc[mask,'label_id_clean'].value_counts().sort_index()
        corr=g[RAW].rank().corr()
        data['classes'][str(cls)]={'name':str(g.label_clean.iloc[0]),'n':len(g),'fraction':len(g)/len(f),
             'statistics':stats,'conditions':{k:{'count':int(v.loc[g.index].sum()),'fraction':float(v.loc[g.index].mean())} for k,v in conditions.items()},
             'spearman':{a+' / '+b:float(corr.loc[a,b]) for a,b in PAIRS},
             'box':{'bounds':bounds,'matches':{str(k):int(v) for k,v in matched.items()},
                    'coverage':int(matched.get(cls,0))/len(g),'purity':int(matched.get(cls,0))/int(mask.sum()),'total':int(mask.sum())}}
    assert sum(c['n'] for c in data['classes'].values()) == len(f)
    (OUT/'_analysis').mkdir(exist_ok=True,parents=True)
    (OUT/'_analysis/统计_303.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# 知识库 2.0：303 数据类别特征','',
        '本文按 `label_id_clean` 提炼 303 机组的静态数据特征。类别名称取自同一文件的 `label_clean`。各区间和关系均由当前数据重新统计，不沿用旧知识库中的阈值。','',
        '## 1. 数据与统计口径','',
        f'- 数据源：[`{SRC.name}`](../Data/303_修正版/{SRC.name})，采用用户确认的新真实数据。',
        f'- 样本数：**{len(f):,} 行**；时间覆盖：{ts.min()} 至 {ts.max()}。',
        '- 分组字段：`label_id_clean`；不使用 `label_id` 分组，不更改任何标签。',
        '- 分析粒度：一行一个观测点，使用全量 303 数据；不构造时序窗口，不使用时间、先后变化或持续时长作为类别证据。',
        '- 预处理：无删行、插补、平滑、裁剪或标准化。分析的 23 个连续过程／派生字段无缺失或无穷值，时间戳无重复。',
        '- 典型值为中位数；P10–P90 表示单变量中间约 80% 的观测区间，不是设备安全范围、置信区间或硬分类边界。',
        '- 压力单位及表压／绝压口径、电机负载单位尚未核实，全部保留原始数值，不写成 kPa 或负载百分比。温度按字段名称理解，单位仍以现场测点说明为准。',
        '- 标签名称是现有数据集的类别语义，尚无独立现场真值验证。统计关系不直接证明标签名称对应的故障原因。',
        '- 本文是全量数据的描述性知识。若用于新的训练／测试评估，应仅用训练部分重新提炼知识，避免把测试标签信息带入知识库。','',
        '## 2. 类别总览','',
        table(['label_id_clean','原类别名称','样本数','占比','静态特征概括'],
              [[k,c['name'],f"{c['n']:,}",f"{100*c['fraction']:.2f}%",DESCRIPTIONS[int(k)][0]] for k,c in data['classes'].items()]),'',
        '本文件出现类别 0、1、2、3、4、5、7；没有类别 6，不作补造。类别 5 占比较高，区间匹配的类别占比会受此影响。','',
        '### 核心变量中位数对照','',
        table(['类别','低级负载','高级负载','冷凝压力','蒸发压力','HS 排放温度','LS 排放温度','冷凝水出水温度'],
              [[k]+[f"{c['statistics'][v]['median']:.2f}" for v in [RAW[0],RAW[1],RAW[2],RAW[3],RAW[4],RAW[5],'冷凝水出水温度']] for k,c in data['classes'].items()]),'',
        '## 3. 各类别特征','']
    for k,c in data['classes'].items():
        cls=int(k); title,desc,dist=DESCRIPTIONS[cls]
        lines += [f"### 3.{list(data['classes']).index(k)+1} 类别 {k}：{c['name']}",'',
                  f"样本 **{c['n']:,}**，占 **{100*c['fraction']:.2f}%**。核心特征：**{title}**。",'',desc,'',
                  '**过程变量分布**','',table(['变量','P10','中位数','P90'],
                  [[v]+[f"{c['statistics'][v][q]:.2f}" for q in ['p10','median','p90']] for v in RAW]),'',
                  '**派生变量分布**','',table(['变量','P10','中位数','P90'],
                  [[v]+[f"{c['statistics'][v][q]:.2f}" for q in ['p10','median','p90']] for v in DERIVED]),'',
                  '**典型组合与变量关系**','',
                  table(['静态条件','本类满足样本数','本类满足比例'],[[cond,f"{r['count']:,}",f"{100*r['fraction']:.2f}%"] for cond,r in c['conditions'].items()]),'',
                  '上表的 10、50、60 仅是便于比较的固定描述刻度，均为原始单位；它们没有经过设备运行标准或独立诊断验证。','',
                  '**与其他类别的区分**','',dist,'',
                  '**本类典型区间组合（描述性匹配）**','']
        box=c['box']
        lines += ['以下各条件同时满足：','']+[f'- `{v}` ∈ [{b[0]:.2f}, {b[1]:.2f}]。' for v,b in box['bounds'].items()]
        lines += ['',f"这些边界取自本类对应变量的 P10/P90，并四舍五入到两位小数后重新统计。组合覆盖本类 **{100*box['coverage']:.2f}%**；全量 303 中满足组合的 **{box['total']:,}** 个观测里，本类占 **{100*box['purity']:.2f}%**。",'',
                  table(['匹配到的类别','样本数','占全部匹配样本比例'],[[z,f'{n:,}',f'{100*n/box["total"]:.2f}%'] for z,n in box['matches'].items()]),'',
                  '这是从同一批数据提炼并回看的描述性匹配率，不是测试准确率。组合外的观测仍可能属于本类，各类组合也不保证互斥。','']
    lines += ['## 4. 易混类别与静态鉴别依据','',table(['比较对象','数据中较有用的区别','容易误用之处'],[
        ['0 与 4','平均负载中位数接近；0 的冷凝压力、HS/LS 排放温度和冷凝水出水温度整体更高。','不能按“排气压力高”的名称认定 4 必然比 0 压力高。'],
        ['1 与 0/4','1 的双级负载更高且更接近；需与冷凝压力联合观察。','压力区间有重叠，高负载本身不能证明限位开关故障。'],
        ['2 与 5','均为低负载；2 的 HS 排放温度典型值更高，HS−LS 温差也更大。','不能仅凭低负载区分，温度也存在尾部交叠。'],
        ['3 与 5','3 的 HS/LS 和冷凝水出水温度更低，但冷冻水出水温度更高；5 的排放温度范围较宽。','较低排放温度的 5 会靠近 3；两类的冷凝与蒸发压力均常接近。'],
        ['7 与其他类','低级负载高、高级负载接近零，且压力处于中间水平。','仅看平均负载会丢失双级非对称信息。']]),'',
        '## 5. 类内静态相关关系','',
        '下表为各类别内部的 Spearman 秩相关系数。变量对在统计前固定选取，未按结果挑选；未进行显著性检验或因果识别。重复、相邻观测可能相关，不把行数当成独立样本数。相关关系只用于描述，不单独决定类别。','',
        table(['变量对']+list(data['classes']),[[a+' / '+b]+[f"{c['spearman'][a+' / '+b]:.3f}" for c in data['classes'].values()] for a,b in PAIRS]),'',
        '## 6. 字段解释与不适合直接诊断的字段','',
        table(['派生字段','已核验的计算关系'],[
            ['load_mean','(平均低级电机负载 + 平均高级电机负载) / 2'],
            ['load_imbalance','abs(平均低级电机负载 − 平均高级电机负载)'],
            ['ΔP_ref','冷凝器制冷剂压力 − 蒸发器制冷剂压力'],
            ['ΔT_chw','冷冻水进水温度 − 冷冻水出水温度'],
            ['ΔT_cdw','冷凝水出水温度 − 冷凝水进水温度'],
            ['superheat_proxy','HS 压缩机制冷剂排放温度 − 蒸发器制冷剂饱和温度'],
            ['subcool_proxy','冷凝器制冷剂饱和温度 − 过冷制冷剂液体温度']]),'',
        '`superheat_proxy` 使用排放温度，不能直接当作吸气过热度。`subcool_proxy` 的物理解释仍依赖测点位置和定义。原始“冷凝器压差温度”“蒸发器压差温度”的厂家定义未核实，保留字段原名，不等同于两侧水温差。','',
        '恒定的过程／控制字段如下，不能提供本文件内的类别区分信息：','',
        table(['字段','恒定值'],[[c,v] for c,v in data['constants'].items() if c!='label_source']),'',
        '- 两个流量字段均为 0，不能据此计算有效冷量、热量或 COP，也不将其解释为实际无水流。',
        '- `系统状态` 缺少代码说明，`警告` 呈连续数值且缺少编码定义，本次不将它们用作故障证据。',
        '- `is_running` 为既有二值派生字段；本次直接描述双级负载，不把它当作独立运行状态真值。',
        '- `label_id`、`label`、`label_en`、`label_source`、`label_clean`、`is_label_flipped` 均不作为诊断输入。`label_id_clean` 只用于本次分组。','',
        '## 7. 溯源与复算','',
        '- 生成日期：2026-10-12。',
        f"- 输入 SHA-256：`{data['sha256']}`。",
        '- 统计程序：[`_analysis/analyze_303.py`](_analysis/analyze_303.py)。',
        '- 完整统计：[`_analysis/统计_303.json`](_analysis/统计_303.json)，包括各字段均值、标准差、最小值、最大值、P10/P25/P50/P75/P90、组合计数和相关系数。',
        '- 七类计数之和已核对等于全部行数；派生字段与原始字段计算关系的最大绝对误差小于 1e-8。',
        '- 本文仅属于知识库 2.0 的 303 部分；304 部分需单独提炼，本文数值不直接迁移到 304。','']
    (OUT/'数据特征_303.md').write_text('\n'.join(lines).replace('| -0.00 |','| 0.00 |'),encoding='utf-8')
    print(json.dumps({'n':len(f),'sha256':data['sha256'],'class_profiles':{k:{'n':v['n'],'box':v['box']} for k,v in data['classes'].items()}},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
