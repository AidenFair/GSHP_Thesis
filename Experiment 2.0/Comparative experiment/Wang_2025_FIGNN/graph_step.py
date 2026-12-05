"""Capture the fixed-shape forward and backward pass; keep the original Adam update."""
import torch
from torch.nn import functional as F


class FixedBatchGradients:
    def __init__(self, model, optimizer, batch_size):
        self.model = model
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.graph = None
        self.warmups = 0
        self.capture_stream = torch.cuda.Stream()

    def gradients(self, windows, labels):
        self.optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.model(windows), labels)
        loss.backward()
        self.model.ramp.grad.mul_(0.25)
        return loss.detach()

    def __call__(self, windows, labels):
        if len(windows) != self.batch_size or self.warmups < 3:
            if self.warmups < 3 and len(windows) == self.batch_size:
                self.capture_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.capture_stream):
                    loss = self.gradients(windows, labels)
                torch.cuda.current_stream().wait_stream(self.capture_stream)
                self.warmups += 1
            else:
                loss = self.gradients(windows, labels)
        else:
            if self.graph is None:
                self.windows = windows.clone()
                self.labels = labels.clone()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=self.capture_stream):
                    self.loss = self.gradients(self.windows,self.labels)
                self.grad_buffers = [p.grad for p in self.model.parameters()]
            else:
                self.windows.copy_(windows)
                self.labels.copy_(labels)
                # A short eager tail batch can have replaced the gradient tensors.
                for p, gradient in zip(self.model.parameters(), self.grad_buffers):
                    p.grad = gradient
            self.graph.replay()
            loss = self.loss
        self.optimizer.step()
        return loss
