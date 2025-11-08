# lr_schedulers.py
import math


class WarmupLinearScheduler:
    """
    线性 warmup + 线性 decay (到 0) 的学习率调度器。

    用法：
      optimizer = Adam(...)
      scheduler = WarmupLinearScheduler(
          optimizer,
          warmup_steps=4000,
          total_steps=100000,
          base_lr=1e-3,
      )

      for step in range(total_steps):
          ...
          loss.backward()
          optimizer.step()
          scheduler.step()    # 每步更新 lr
    """

    def __init__(self, optimizer, warmup_steps, total_steps, base_lr):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.base_lr = base_lr
        self.step_num = 0

    def get_lr_scale(self):
        """
        线性 warmup + 线性 decay:
          step <= warmup:  lr = base_lr * step / warmup
          step > warmup :  lr = base_lr * max(0, 1 - (step - warmup)/(total-warmup))
        """
        step = self.step_num
        if step <= 0:
            return 0.0
        if step < self.warmup_steps:
            return step / float(self.warmup_steps)
        else:
            if self.total_steps <= self.warmup_steps:
                return 1.0
            decay_steps = self.total_steps - self.warmup_steps
            decay_factor = max(0.0, 1.0 - (step - self.warmup_steps) / decay_steps)
            return decay_factor

    def step(self):
        self.step_num += 1
        scale = self.get_lr_scale()
        lr = self.base_lr * scale
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr