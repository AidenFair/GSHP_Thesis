"""Summarize completed and independently verified RP-1043 runs."""
import json
from pathlib import Path

import pandas as pd


def read(filename):
    return json.loads(filename.read_text(encoding='utf-8'))


if __name__=='__main__':
    root=Path(__file__).resolve().parent/'Output'/'figure1_he'/'RP1043'
    original_acc={200:91.72,100:95.97,40:98.04,20:99.10,10:99.53,5:99.67,3:99.82}
    rows=[]
    for fp in root.glob('IR_*/seed_*/verification.json'):
        folder=fp.parent
        configs=read(folder/'protocol.json')
        for stage,data in read(fp)['stage_results'].items():
            ratio=configs['ratio']
            source_acc=original_acc[ratio] if stage=='single_stage' else 93.61 if ratio==200 else None
            source_f1=({ 'single_stage':92.08,'two_stage':93.74}[stage] if ratio==200 else None)
            metrics=read(folder/(stage+'_metrics.json'))
            cm=metrics['confusion']
            r=dict(ratio=ratio,seed=configs['config']['seed'],instrument_alarm='masked' if configs['active_fault_column_masked'] else 'retained',
                   architecture=stage,train_count=sum(configs['counts'][0]),val_count=sum(configs['counts'][1]),
                   test_count=sum(configs['counts'][2]),split_sha256=configs['split_sha256'])
            for key in ('accuracy','macro_precision','macro_recall','macro_f1','normal_far','missed_fault_rate'):
                r[key+'_pct']=100*metrics[key]
            r.update(rl_recall_pct=100*cm[6][6]/sum(cm[6]), ro_recall_pct=100*cm[7][7]/sum(cm[7]),
                     published_accuracy_pct=source_acc,accuracy_difference_pp=(r['accuracy_pct']-source_acc) if source_acc is not None else None,
                     published_8class_macro_f1_pct=source_f1,macro_f1_difference_pp=(r['macro_f1_pct']-source_f1) if source_f1 is not None else None)
            rows.append(r)
    if not rows:
        raise RuntimeError('No verified runs found')
    table=pd.DataFrame(rows).sort_values(['ratio','instrument_alarm','architecture'],ascending=[False,False,True])
    assert table.groupby('ratio').split_sha256.nunique().eq(1).all()
    table.to_csv(root/'results.csv',index=False,float_format='%.6f')
    lines=['# 原始 RP-1043 复现实测结果','','种子 0。每组验证与测试均为每类 1,200 条，共 9,600 条。数据、模型选择和告警通道定义见方法目录的《RP1043说明.md》。',
           '','| 正常与单类故障之比 | 告警字段 | 分类方式 | 本次 Acc | 本次八类 Macro-F1 | 原文同次口径 Acc | Acc 差值（百分点） |',
           '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for _,r in table.iterrows():
        alarm='表 S2 原字段' if r.instrument_alarm=='retained' else '屏蔽'; stage='单阶段' if r.architecture=='single_stage' else '两阶段'
        lines.append(f'| {r.ratio}:1 | {alarm} | {stage} | {r.accuracy_pct:.2f}% | {r.macro_f1_pct:.2f}% | {r.published_accuracy_pct:.2f}% | {r.accuracy_difference_pp:+.2f} |')
    lines+=['','单阶段准确率对照原文图 5 和图 S1。200:1 的单阶段与两阶段八类宏 F1 在原文表 4 分别为 92.08% 和 93.74%。各组混淆矩阵、正常误报率和故障漏检率详见同目录下结果文件。',
            '','1:1 组因筛选后七个故障类各自都不足 12,000 个唯一时点，未作重复抽样。']
    (root/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(table[['ratio','instrument_alarm','architecture','accuracy_pct','macro_f1_pct','accuracy_difference_pp']].to_string(index=False))
