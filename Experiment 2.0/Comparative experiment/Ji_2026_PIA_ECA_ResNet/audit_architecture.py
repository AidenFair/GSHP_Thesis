"""Check the counts reported in Ji Table 5 without fitting a model."""
from collections import Counter
from itertools import combinations_with_replacement

import torch
from torch import nn

from gshp_protocol import HERE, common
from model import PIAECAResNet


def component(name):
    if name.startswith('pia.'):
        return 'pia'
    if name.startswith('body.') and ('.eca' in name or '.pool' in name):
        return 'eca'
    return 'base'


def count(classes):
    model=PIAECAResNet(64,classes).eval()
    params,macs=Counter(),Counter()
    for name, p in model.named_parameters():
        params[component(name)]+=p.numel()

    def register(name,module):
        bucket=component(name)
        def inspect(layer, inputs, output):
            if isinstance(layer,nn.Conv1d):
                macs[bucket]+=output.numel()*layer.kernel_size[0]*layer.in_channels//layer.groups
            elif isinstance(layer,nn.Linear):
                macs[bucket]+=output.numel()*layer.in_features
            elif isinstance(layer,nn.BatchNorm1d):
                macs[bucket]+=4*output.numel()
            elif isinstance(layer,nn.AdaptiveAvgPool1d):
                macs[bucket]+=inputs[0].numel()+output.numel()
        module.register_forward_hook(inspect)
    for name,module in model.named_modules():
        register(name,module)
    with torch.no_grad():
        model(torch.zeros(1,64))
    return params,macs


if __name__=='__main__':
    param,mac=count(8)
    published={'ResNet':(3848008,10984960),'ECA-ResNet':(3848048,11006464),
               'PIA-ResNet':(3856264,10989056),'PIA-ECA-ResNet':(3856304,11010560),
               'Two-Stage':(7709017,22017536)}
    observed={}
    for model,components in [('ResNet',['base']),('ECA-ResNet',['base','eca']),
                             ('PIA-ResNet',['base','pia']),('PIA-ECA-ResNet',['base','pia','eca'])]:
        observed[model]=(sum(param[c] for c in components),sum(mac[c] for c in components))
    stage_counts=[count(k) for k in (2,7)]
    observed['Two-Stage']=tuple(sum(sum(c.values()) for c in group) for group in zip(*stage_counts))
    candidates=[]
    for ks in combinations_with_replacement(range(1,20,2),4):
        extra_params=2*sum(ks)
        extra_macs=sum(2*c*(k+1+length) for c,k,length in zip((64,128,256,512),ks,(16,8,4,2)))
        if (extra_params,extra_macs)==(40,21504):
            candidates.append(ks)
    if observed!=published or candidates!=[(3,5,5,7)]:
        raise RuntimeError((observed,published,candidates))
    output=HERE/'Output'/'figure1_he'
    output.mkdir(parents=True,exist_ok=True)
    common.save_json(output/'architecture_audit.json',dict(published=published,observed=observed,
                     unique_within_assumed_family=candidates,
                     assumption='Same odd ECA width in the two blocks of a stage, nondecreasing by channel count.',
                     mac_convention='Module forward counting: Conv, Linear, affine BN x4, global average input+output. Functional mixing/pointwise gates excluded.'))
    print(observed)
