"""Exercise the architecture on all three VRF layouts and a four-component heat pump."""
import json
from pathlib import Path

import torch
from model import HPMGAT, gshp_penalties, training_loss, vrf_penalties


def check(layout, dimensions, instances, classes, loss_terms):
    torch.manual_seed(314)
    n = sum(instances)
    model = HPMGAT(dimensions, classes)
    model.eval()
    xs = tuple(torch.randn(16, copies, channels)
               for copies, channels in zip(instances, dimensions))
    result = model(xs)
    expected = [(16, classes), (16, n, classes), (16, 6, n, n), (16, n)]
    assert [tuple(result[key].shape) for key in ("logits", "node_logits", "attention", "weights")] == expected
    edges = result["graph_edges"]
    assert torch.allclose(edges, edges.transpose(1, 2))
    assert (edges.bool().sum(-1) <= 3).all() and (edges.diagonal(dim1=1, dim2=2) > 0).all()
    attention = result["attention"]
    assert torch.allclose(attention.sum(-1), torch.ones_like(attention[..., 0]), atol=1e-6)
    assert torch.count_nonzero(attention * (~edges.bool())[:, None]) == 0
    assert torch.allclose(result["weights"].sum(-1), torch.ones(16))
    same = [torch.full_like(g, 0.5) for g in result["gates"]]
    assert all(term.item() == 0.0 for term in loss_terms(same))
    penalties = loss_terms(result["gates"])
    assert all(float(t.detach()) > 0 for t in penalties)
    training_loss(result, torch.arange(16) % classes, penalties).backward()
    for key, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all(), key
    assert model.edge_scores.weight.grad.norm().item() > 0
    return dict(layout=layout, nodes=n, dimensions=dimensions, device_instances=instances,
                heads=6, node_classes=classes, symmetric_top_k=True, finite_gradients=True)


if __name__ == "__main__":
    records = [check(place, (10, 5), (1, count), 4, vrf_penalties)
               for place, count in (("Shanghai", 4), ("Suzhou", 3), ("Dalian", 5))]
    records.append(check("GSHP", (4, 4, 2, 2), (1, 1, 1, 1), 6, gshp_penalties))
    report = {"device": "cpu", "input": "synthetic shapes only", "checks": records}
    Path(__file__).with_name("structure_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
