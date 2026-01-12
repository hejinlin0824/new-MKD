import torch

def accuracy(output, target, topk=(1,)):
    """
    计算 Top-k 准确率。
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

class TopKAccuracy:
    """维护平均准确率的 Meter"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

if __name__ == "__main__":
    # 测试准确率计算
    logits = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]]) # class 1, class 0
    labels = torch.tensor([1, 0])
    acc1, acc2 = accuracy(logits, labels, topk=(1, 2))
    print(f"Top-1 Acc: {acc1.item()}%") # 应该 100%
    print(f"Top-2 Acc: {acc2.item()}%")