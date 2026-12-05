"""Record the source-checked training protocol before the final experiment."""
from unittest.mock import patch

from train import HERE,common,configure_training,torch
from model import PIAECAResNet
from torch import nn


def probe(inputs,outputs):
    configure_training(0)
    with patch('torch.nn.init.kaiming_normal_',wraps=nn.init.kaiming_normal_) as called:
        model=PIAECAResNet(inputs,outputs)
    affine=[m for m in model.modules() if isinstance(m,(nn.Conv1d,nn.Linear))]
    assert len(affine)==called.call_count
    assert all(c.kwargs==dict(mode='fan_in',nonlinearity='relu') for c in called.call_args_list)
    assert torch.equal(model.pia.coupling,torch.eye(inputs))
    assert all(torch.all(m.weight==1) and torch.all(m.bias==0) for m in model.modules() if isinstance(m,nn.BatchNorm1d))
    model=model.cuda()
    x=torch.randn(16,inputs,device='cuda')
    assert torch.equal(model.pia(x),x)
    targets=torch.arange(len(x),device='cuda')%outputs
    loss=nn.functional.cross_entropy(model(x),targets)
    loss.backward()
    torch.optim.Adam(model.parameters(),lr=.001).step()
    weights=model.classifier.weight.detach().cpu().clone()
    return float(loss.detach()),weights


if __name__=='__main__':
    audit={}
    for a,b in ((64,8),(64,2),(64,7),(18,2),(18,5)):
        loss,w=probe(a,b); second,w2=probe(a,b)
        assert loss==second and torch.equal(w,w2)
        audit[f'{a}_input_{b}_output']=dict(identical_two_initializations_and_updates=True,probe_loss=loss)
    files=['model.py','train.py','routed_inference.py','rp1043_train.py','gshp_protocol.py','rp1043_prepare.py',
           'sources/article.pdf','sources/mmc1.docx','sources/ashrae/prepared/raw.npz']
    common.save_json(HERE/'Output'/'figure1_he'/'protocol_freeze.json',dict(sha256={f:common.sha256(HERE/f) for f in files},
                backend=dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                             fp32=True,tf32=False,strict_determinism=True),
                architecture='PIA identity eq.5; FC/sigmoid eq.6; fig.3 recalibrated U plus shortcut; q=3,5,5,7; table 5 audited',
                init='All Conv1d and Linear He normal fan-in ReLU gains + zero biases; BN scale=1 bias=0; P=I',
                probes=audit))
    print('All five layouts reproduced the exact same FP32 loss and Adam-updated head on two deterministic trials.')
