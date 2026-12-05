"""Lai et al., Energy and Buildings 371, 118175. See Figure 5 and Eqs. 1–21."""
import torch
from torch import nn
from torch.nn import functional as F


class SensorProjector(nn.Module):
    def __init__(self, sensors, hidden):
        super().__init__()
        self.gate = nn.Linear(sensors, sensors, bias=False)
        self.project = nn.Linear(sensors, hidden)

    def forward(self, measurements):
        gates = self.gate(measurements).sigmoid()
        node = self.project(measurements * (1.0 + gates))
        return node, gates


class GraphAttention(nn.Module):
    def __init__(self, hidden, heads, dropout, slope):
        super().__init__()
        self.head_values = nn.Linear(hidden, hidden * heads, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, hidden))
        self.att_dst = nn.Parameter(torch.empty(heads, hidden))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.dropout = nn.Dropout(dropout)
        self.heads, self.hidden, self.slope = heads, hidden, slope

    def forward(self, nodes, support, edges):
        batch, n, _ = nodes.shape
        values = self.head_values(nodes).reshape(batch, n, self.heads, self.hidden).transpose(1, 2)
        src = (values * self.att_src[None, :, None, :]).sum(-1)
        dst = (values * self.att_dst[None, :, None, :]).sum(-1)
        logits = F.leaky_relu(src[..., None] + dst[:, :, None, :], self.slope)
        masked_max = logits.masked_fill(~edges[:, None], -torch.inf).amax(-1, keepdim=True)
        weights = (logits - masked_max.detach()).clamp(max=15).exp() * support[:, None]
        attention = weights / weights.sum(-1, keepdim=True)
        embedding = F.elu((self.dropout(attention) @ values).mean(1))
        return embedding, attention


class HPMGAT(nn.Module):
    """One projector/gate per device type; instances of one type share the module."""
    def __init__(self, sensor_dims, classes, hidden=32, heads=6, dropout=0.3, slope=0.2, top_k=3, layers=2):
        super().__init__()
        self.projectors = nn.ModuleList(SensorProjector(d, hidden) for d in sensor_dims)
        self.edge_scores = nn.Linear(hidden, 2, bias=False)
        self.layers = nn.ModuleList(GraphAttention(hidden, heads, dropout, slope) for _ in range(layers))
        self.node_class = nn.Linear(hidden, classes)
        self.importance = nn.Linear(hidden, 1)
        self.graph_class = nn.Linear(hidden, classes)
        self.top_k, self.slope, self.heads, self.hidden = top_k, slope, heads, hidden

    def forward(self, measurements):
        groups = [proj(x) for proj, x in zip(self.projectors, measurements)]
        nodes = torch.cat([g[0] for g in groups], dim=1)
        gates = [g[1] for g in groups]
        batch, n, _ = nodes.shape
        scores = self.edge_scores(nodes)
        directed = F.leaky_relu(scores[:, :, 0, None] + scores[:, None, :, 1], self.slope).sigmoid()
        weighted = (directed + directed.transpose(1, 2)) / 2
        identity = torch.eye(n, dtype=torch.bool, device=nodes.device).unsqueeze(0)
        # Reserve the self edge; mutual top-k respects symmetry and degree <= k.
        ranked = weighted.masked_fill(identity, float("inf")).topk(min(self.top_k, n), dim=-1).indices
        selected = torch.zeros_like(weighted, dtype=torch.bool).scatter_(-1, ranked, True)
        edges = selected & selected.transpose(1, 2)
        # Use exact binary support in the forward pass and a straight-through
        # derivative for the learned edge scorer across a discrete top-k.
        support = edges.to(weighted.dtype) + (weighted - weighted.detach())
        embedding = nodes
        for layer in self.layers:
            embedding, attention = layer(embedding, support, edges)
        beta = self.importance(embedding).squeeze(-1).softmax(1)
        graph = (embedding * beta.unsqueeze(-1)).sum(1)
        return dict(logits=self.graph_class(graph), node_logits=self.node_class(embedding),
                    weights=beta, graph_edges=weighted * edges, attention=attention, gates=gates)


def pair_error(g, i, j):
    return (g[..., i] - g[..., j]).square().mean()


def vrf_penalties(gates):
    """Table 4 order OU [TC, TO, TH, TL, TS, TGas, TLiq, PH, PL, FC],
    IU [SUC, DIS, T1, T2, T3]. Each tensor is [batch, devices, sensors].
    """
    ou, iu = gates
    pressure = pair_error(ou, 7, 2) + pair_error(ou, 8, 3)
    compressor = pair_error(ou, 0, 4) + pair_error(ou, 0, 9) + pair_error(ou, 4, 9)
    exchanger = pair_error(iu, 2, 3) + pair_error(iu, 2, 4) + pair_error(iu, 3, 4)
    return pressure, compressor, exchanger


def gshp_penalties(gates):
    """Nodes [evaporator, condenser], each [P, Tsat, water in, water out]."""
    evaporator, condenser = gates[:2]
    pressure = pair_error(evaporator, 0, 1) + pair_error(condenser, 0, 1)
    water = (pair_error(evaporator, 2, 3) + pair_error(condenser, 2, 3)) / 2
    return pressure, water


def training_loss(result, labels, penalties, physics_weight=0.1, node_weight=0.25):
    node_targets = labels[:, None].expand(-1, result["node_logits"].size(1))
    node_loss = F.cross_entropy(result["node_logits"].flatten(0, 1), node_targets.reshape(-1))
    return F.cross_entropy(result["logits"], labels) + node_weight * node_loss + physics_weight * sum(penalties)
