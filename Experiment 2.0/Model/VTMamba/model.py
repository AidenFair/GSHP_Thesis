"""Pure data-driven dual-branch classification of historical process windows.

The temporal encoder contains a portable, explicit Mamba-style selective scan.
It implements input-dependent step sizes and B/C coefficients, rather than an
ordinary fixed state-space layer or an RNN renamed as Mamba. This is a research
reference implementation, NOT the official ``mamba-ssm`` accelerated package,
and no equivalence of speed or checkpoints is claimed.

Reference equations: Gu and Dao, https://arxiv.org/abs/2312.00752 .
The recurrence convention follows the public real-valued selective scan at
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py .
This implementation uses native PyTorch and has no physical topology or losses.

Inputs must contain only observations up to the prediction time. Temporal
encoders are causal; variable tokens summarize the entire supplied historical
window. The classifier returns logits for that window's final observation.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


VARIANTS = ("full", "concat", "variable", "temporal", "tcn", "mamba")


@dataclass
class ModelConfig:
    """Serializable network settings; use ``dataclasses.asdict`` in checkpoints."""

    n_features: int = 18
    n_classes: int = 7
    window: int = 30
    d_model: int = 64
    n_heads: int = 4
    d_state: int = 8
    dropout: float = 0.1
    variant: str = "full"

    def __post_init__(self) -> None:
        for name in ("n_features", "n_classes", "window", "d_model", "n_heads", "d_state"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.n_classes < 2:
            raise ValueError("n_classes must be at least 2")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")


class CausalConv1d(nn.Module):
    """Left-padded convolution: output at t never uses samples after t."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int,
        dilation: int = 1, groups: int = 1, bias: bool = True,
    ) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, dilation=dilation,
            groups=groups, bias=bias,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


class MultiScaleCausalBlock(nn.Module):
    """Parallel depthwise/pointwise filters at 3, 5 and 7 samples."""

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.filters = nn.ModuleList([
            nn.Sequential(
                CausalConv1d(d_model, d_model, size, groups=d_model),
                nn.SiLU(), nn.Conv1d(d_model, d_model, 1),
            )
            for size in (3, 5, 7)
        ])
        self.mix = nn.Linear(3 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        channels = self.norm(x).transpose(1, 2)
        features = torch.cat([layer(channels) for layer in self.filters], dim=1)
        update = self.mix(F.silu(features.transpose(1, 2)))
        return x + self.dropout(update)


def selective_scan_reference(
    u: Tensor, delta: Tensor, a: Tensor, b: Tensor, c: Tensor, skip: Tensor,
) -> Tensor:
    """Differentiable real-valued selective recurrence, with zero initial state.

    Shapes: u/delta=(batch,length,channels), a=(channels,state),
    b/c=(batch,length,state), skip=(channels,). The caller supplies positive
    delta and negative a. B and C are shared over channels as in Mamba-1.

    h[t] = exp(delta[t] * A) * h[t-1] + delta[t] * B[t] * u[t]
    y[t] = sum(C[t] * h[t]) + D * u[t]

    This uses the Mamba reference scan's input discretization convention. It
    does not replace the input term with a different exact-ZOH expression.
    An explicit loop favors portability and auditability over kernel speed.
    Half-precision inputs accumulate the recurrent state in float32.
    """
    if u.ndim != 3 or u.shape != delta.shape or u.shape[1] == 0:
        raise ValueError("u and delta must have matching nonempty (B,L,D) shapes")
    batch, length, width = u.shape
    if a.ndim != 2 or a.shape[0] != width:
        raise ValueError("a must have shape (D,N)")
    state_size = a.shape[1]
    if b.shape != (batch, length, state_size) or c.shape != b.shape:
        raise ValueError("b and c must have shape (B,L,N)")
    if skip.shape != (width,):
        raise ValueError("skip must have shape (D,)")
    accumulation_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    values = u.to(accumulation_dtype)
    steps = delta.to(accumulation_dtype)
    transition = a.to(accumulation_dtype)
    inputs = b.to(accumulation_dtype)
    readouts = c.to(accumulation_dtype)
    bypass = skip.to(accumulation_dtype)
    state = values.new_zeros((batch, width, state_size))
    outputs = []
    for index in range(length):
        dt = steps[:, index, :, None]
        decay = torch.exp(dt * transition[None, :, :])
        injection = dt * values[:, index, :, None] * inputs[:, index, None, :]
        state = decay * state + injection
        output = (state * readouts[:, index, None, :]).sum(dim=-1)
        outputs.append(output + bypass * values[:, index, :])
    return torch.stack(outputs, dim=1).to(u.dtype)


class ReferenceMambaBlock(nn.Module):
    """Pre-norm residual selective SSM; native PyTorch, without fused kernels.

    Expanded channel dimension, causal depthwise convolution, low-rank delta
    projection, input-conditioned B/C, and a SiLU output gate follow the
    Mamba-1 design. LayerNorm and dropout are wrapper choices in this experiment.
    """

    def __init__(
        self, d_model: int, d_state: int = 8, dropout: float = 0.1,
        expand: int = 2,
    ) -> None:
        super().__init__()
        self.d_state = d_state
        self.inner = expand * d_model
        self.dt_rank = max(1, math.ceil(d_model / 16))
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.inner, bias=False)
        self.conv = CausalConv1d(self.inner, self.inner, 4, groups=self.inner)
        self.parameter_proj = nn.Linear(self.inner, self.dt_rank + 2 * d_state, bias=False)
        self.delta_proj = nn.Linear(self.dt_rank, self.inner)
        self.a_log = nn.Parameter(
            torch.arange(1, d_state + 1, dtype=torch.float32).log().repeat(self.inner, 1)
        )
        self.skip = nn.Parameter(torch.ones(self.inner))
        self.out_proj = nn.Linear(self.inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self._initialize_steps()

    def _initialize_steps(self) -> None:
        # Initial step sizes span 0.001--0.1 after softplus, avoiding rapid
        # decay of the entire state at initialization.
        nn.init.uniform_(self.delta_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        initial_steps = torch.empty(self.inner).uniform_(math.log(0.001), math.log(0.1)).exp()
        inverse_softplus = initial_steps + torch.log(-torch.expm1(-initial_steps))
        with torch.no_grad():
            self.delta_proj.bias.copy_(inverse_softplus)

    def selective_parameters(self, u: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return input-conditioned positive delta, B and C for audit/tests."""
        delta_low, b, c = torch.split(
            self.parameter_proj(u), (self.dt_rank, self.d_state, self.d_state), dim=-1,
        )
        delta = F.softplus(self.delta_proj(delta_low))
        return delta, b, c

    def forward(self, x: Tensor) -> Tensor:
        u, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        u = F.silu(self.conv(u.transpose(1, 2)).transpose(1, 2))
        delta, b, c = self.selective_parameters(u)
        # Keep A in full precision under autocast.
        a = -self.a_log.float().exp()
        scan = selective_scan_reference(u, delta, a, b, c, self.skip)
        update = self.out_proj(scan * F.silu(gate))
        return x + self.dropout(update)


class VariableEncoder(nn.Module):
    """One token per observed variable; no prescribed inter-variable graph."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.history_proj = nn.Linear(config.window, config.d_model)
        self.variable_embedding = nn.Parameter(torch.empty(1, config.n_features, config.d_model))
        nn.init.normal_(self.variable_embedding, std=0.02)
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = nn.MultiheadAttention(
            config.d_model, config.n_heads, dropout=config.dropout, batch_first=True,
        )
        self.ff_norm = nn.LayerNorm(config.d_model)
        self.ff = nn.Sequential(
            nn.Linear(config.d_model, 2 * config.d_model), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(2 * config.d_model, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.history_proj(x.transpose(1, 2)) + self.variable_embedding
        normalized = self.attention_norm(tokens)
        update, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + self.dropout(update)
        return tokens + self.dropout(self.ff(self.ff_norm(tokens)))


class TemporalEncoder(nn.Module):
    """Causal sample tokens. Only requested temporal components are allocated."""

    def __init__(self, config: ModelConfig, use_tcn: bool, use_mamba: bool) -> None:
        super().__init__()
        self.input_proj = nn.Linear(config.n_features, config.d_model)
        self.tcn = MultiScaleCausalBlock(config.d_model, config.dropout) if use_tcn else None
        self.mamba = ReferenceMambaBlock(config.d_model, config.d_state, config.dropout) if use_mamba else None
        self.output_norm = nn.LayerNorm(config.d_model)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.input_proj(x)
        if self.tcn is not None:
            tokens = self.tcn(tokens)
        if self.mamba is not None:
            tokens = self.mamba(tokens)
        return self.output_norm(tokens)


class CrossAttentionFusion(nn.Module):
    """Bidirectional interaction between variable and historical time tokens."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.variable_norm = nn.LayerNorm(config.d_model)
        self.temporal_norm = nn.LayerNorm(config.d_model)
        self.variable_to_time = nn.MultiheadAttention(
            config.d_model, config.n_heads, dropout=config.dropout, batch_first=True,
        )
        self.time_to_variable = nn.MultiheadAttention(
            config.d_model, config.n_heads, dropout=config.dropout, batch_first=True,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, variable: Tensor, temporal: Tensor) -> Tensor:
        v = self.variable_norm(variable)
        t = self.temporal_norm(temporal)
        variable_update, _ = self.variable_to_time(v, t, t, need_weights=False)
        # Classification is at the final sample; earlier temporal queries
        # would be unused, so evaluate only the final one.
        time_update, _ = self.time_to_variable(t[:, -1:, :], v, v, need_weights=False)
        variable_summary = (variable + self.dropout(variable_update)).mean(dim=1)
        temporal_summary = temporal[:, -1, :] + self.dropout(time_update[:, 0, :])
        return torch.cat((variable_summary, temporal_summary), dim=-1)


class DualBranchClassifier(nn.Module):
    """Window classifier with actual component-removal and fusion ablations.

    full: variable attention + causal multiscale filters + selective SSM,
          with bidirectional cross attention.
    concat: identical encoders with simple pooled concatenation.
    variable: variable attention encoder alone.
    temporal: multiscale filters followed by selective SSM alone.
    tcn: multiscale causal convolution alone.
    mamba: reference selective SSM alone (its local depthwise conv is retained).

    Logits are deliberately uncalibrated; softmax/temperature calibration belongs
    to the training/evaluation pipeline. No threshold is hard-coded here.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        both = config.variant in ("full", "concat")
        self.variable_encoder = VariableEncoder(config) if both or config.variant == "variable" else None
        if config.variant != "variable":
            self.temporal_encoder = TemporalEncoder(
                config, use_tcn=config.variant != "mamba", use_mamba=config.variant != "tcn",
            )
        else:
            self.temporal_encoder = None
        self.fusion = CrossAttentionFusion(config) if config.variant == "full" else None
        head_width = (2 if both else 1) * config.d_model
        self.classifier = nn.Sequential(
            nn.LayerNorm(head_width), nn.Linear(head_width, config.d_model), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(config.d_model, config.n_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        expected = (self.config.window, self.config.n_features)
        if x.ndim != 3 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"expected input (B,{expected[0]},{expected[1]}), got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise TypeError("input must be a floating-point tensor")
        variable = self.variable_encoder(x) if self.variable_encoder is not None else None
        temporal = self.temporal_encoder(x) if self.temporal_encoder is not None else None
        if self.fusion is not None:
            features = self.fusion(variable, temporal)
        elif variable is not None and temporal is not None:
            features = torch.cat((variable.mean(dim=1), temporal[:, -1, :]), dim=-1)
        elif variable is not None:
            features = variable.mean(dim=1)
        else:
            features = temporal[:, -1, :]
        return self.classifier(features)
