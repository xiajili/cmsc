import torch

@torch.no_grad()
def top1_acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()

class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.sum = 0.0
        self.cnt = 0
    def update(self, val: float, n: int = 1):
        self.sum += val * n
        self.cnt += n
    @property
    def avg(self):
        return self.sum / max(1, self.cnt)
