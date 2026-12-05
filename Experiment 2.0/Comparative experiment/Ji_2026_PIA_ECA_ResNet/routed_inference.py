"""Ji et al. Algorithm 1. Only windows above the low threshold enter stage 2."""
import numpy as np
import torch


@torch.no_grad()
def infer(model, x, size):
    model.eval()
    return torch.cat([model(batch).float().softmax(-1) for batch in x.split(size)])


def decide(abn, conf, pred, hard, thresholds):
    low, high, accept, relaxed = thresholds
    required = np.where(np.isin(pred, hard), relaxed, accept)
    return np.where((abn > low) & ((abn >= high) | (conf >= required)), pred, 0)


@torch.no_grad()
def predict_routed(binary, multiclass, x, batch_size, hard_classes, thresholds):
    abnormal_probability = infer(binary, x, batch_size)[:, 1].cpu().numpy()
    stage2_ran = abnormal_probability > thresholds[0]
    prediction = np.zeros(len(x), dtype=np.int64)
    confidence = np.full(len(x), np.nan, dtype=np.float32)
    if stage2_ran.any():
        indices = torch.as_tensor(np.flatnonzero(stage2_ran), device=x.device)
        posterior = infer(multiclass, x.index_select(0, indices), batch_size).cpu().numpy()
        confidence[stage2_ran] = posterior.max(1)
        prediction[stage2_ran] = decide(
            abnormal_probability[stage2_ran], confidence[stage2_ran], posterior.argmax(1) + 1,
            hard_classes, thresholds,
        )
    return dict(prediction=prediction, abnormal_probability=abnormal_probability,
                stage2_ran=stage2_ran, fault_confidence=confidence)
