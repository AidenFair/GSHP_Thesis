"""Audit disjoint source rows and reproduce all test predictions from weights."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from gshp_protocol import HERE, common
from model import PIAECAResNet
from routed_inference import infer, predict_routed
from rp1043_train import PAPER_CODE, PAPER_NAMES, configure_training


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def recount(actual,pred):
    cm=np.bincount(actual*8+pred,minlength=64).reshape(8,8)
    recall=cm.diagonal()/cm.sum(1)
    precision=np.divide(cm.diagonal(),cm.sum(0),out=np.zeros(8),where=cm.sum(0)>0)
    f1=np.divide(2*cm.diagonal(),cm.sum(0)+cm.sum(1),out=np.zeros(8),where=(cm.sum(0)+cm.sum(1))>0)
    return dict(samples=cm.sum(),accuracy=cm.trace()/cm.sum(),macro_precision=np.mean(precision),
                macro_recall=np.mean(recall),macro_f1=np.mean(f1),normal_far=cm[0,1:].sum()/cm[0].sum(),
                missed_fault_rate=cm[1:,0].sum()/cm[1:,:].sum(),confusion=cm)


def verify(folder):
    protocol=read(folder/'protocol.json')
    normalization=read(folder/'normalization.json')
    split=pd.read_csv(folder/'split.csv')
    pred=pd.read_csv(folder/'predictions.csv')
    raw=HERE/'sources'/'ashrae'/'prepared'/'raw.npz'
    assert common.sha256(raw)==protocol['raw_sha256']
    assert common.sha256(folder/'split.csv')==protocol['split_sha256']
    assert split['id'].is_unique and not split[['file_id','row']].duplicated().any()
    assert list(protocol['classes'])==PAPER_NAMES
    blocks=split.assign(minute=split.row//6).groupby(['file_id','minute']).split.nunique()
    assert blocks.max()==1
    with np.load(raw,allow_pickle=False) as z:
        x=z['x']
        assert protocol['unit_status_original_values']==np.unique(x[:,42]).tolist()
        assert protocol['active_fault_original_values']==np.unique(x[:,43]).tolist()
        if protocol['active_fault_column_masked']:
            x[:,43]=0
        for tag,field in [('file_id','file_id'),('row','row'),('y','label'),('group','condition'),('severity','severity')]:
            selected=z[tag][split.id]
            assert np.array_equal(PAPER_CODE[selected] if tag=='y' else selected,split[field])
    for i,name in enumerate(('train','val','test')):
        subset=split.loc[split.split.eq(name)]
        assert np.array_equal(np.bincount(subset.label),protocol['counts'][i])
        assert subset.groupby('label').condition.nunique().eq(27).all()
        assert subset.loc[subset.label.gt(0)].groupby('label').severity.nunique().eq(4).all()
    train_x=x[split.loc[split.split.eq('train'),'id']]
    mean=train_x.mean(axis=0,dtype=np.float64)
    std=train_x.std(axis=0,dtype=np.float64)
    std[std<1e-8]=1.
    assert np.array_equal(mean,normalization['mean']) and np.array_equal(std,normalization['std'])
    test=split.loc[split.split.eq('test')]
    assert np.array_equal(test[['id','file_id','row','label']],pred[['id','file_id','row','label']])
    features=torch.as_tensor(np.asarray((x[test.id]-mean)/std,dtype='float32'),device='cuda')
    batch=protocol['config']['batch_size']
    def load(stage,outputs):
        model=PIAECAResNet(64,outputs).to('cuda').eval()
        path=folder/f'stage{stage}_best.pt'
        history=read(folder/f'stage{stage}_history.json')
        assert [r['epoch'] for r in history]==list(range(1,31))
        model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
        return model
    results={}
    for name in ('single_stage','two_stage'):
        if name+'_prediction' not in pred:
            continue
        if name=='single_stage':
            restored=infer(load(0,8),features,batch).argmax(1).cpu().numpy()
        else:
            t=read(folder/'thresholds.json')
            out=predict_routed(load(1,2),load(2,7),features,batch,[6,7],
                               [t[k] for k in ('t_low','t_high','t2','t2_hard')])
            restored=out['prediction']
            assert np.array_equal(out['stage2_ran'],pred.stage2_ran)
            assert np.array_equal(np.isnan(pred.fault_confidence),~out['stage2_ran'])
        assert np.array_equal(restored,pred[name+'_prediction'])
        result=recount(pred.label.to_numpy(),restored)
        reported=read(folder/(name+'_metrics.json'))
        assert all(np.allclose(value,reported[key],rtol=0,atol=1e-12) for key,value in result.items())
        results[name]=dict(accuracy=result['accuracy'],macro_f1=result['macro_f1'],
                           prediction_count=len(restored),replay_matches=True,recount_matches=True)
    files=[*folder.glob('stage?_best.pt'),folder/'split.csv',folder/'predictions.csv',folder/'protocol.json',folder/'normalization.json']
    common.save_json(folder/'verification.json',dict(seed=protocol['config']['seed'],
                     non_overlapping_rows_and_minute_blocks=True,sha256={f.name:common.sha256(f) for f in files},
                     stage_results=results,gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__)))
    print(folder.parent.name,results,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pattern',default='IR_*')
    args=p.parse_args()
    torch.set_num_threads(3)
    configure_training(0)
    root=HERE/'Output'/'figure1_he'/'RP1043'
    for out in sorted(root.glob(args.pattern+'/seed_0')):
        if (out/'predictions.csv').exists():
            verify(out)
