# train_transformer_seq2seq_toy.py
import torch
from torch import nn

from ..model import TransformerSeq2Seq, cross_entropy_logits


def demo_train_transformer_seq2seq_toy():
    """
    用 TransformerSeq2Seq 在 toy 数据上做一个“伪翻译”任务：
      给定 src 序列，目标是把 src 做一个简单变换后输出出来。

    只是为了说明 training loop 的写法。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ----------------------------
    # toy 数据配置
    # ----------------------------
    batch_size = 64
    src_len = 10
    tgt_len = 12
    src_vocab_size = 50
    tgt_vocab_size = 60
    bos_id = 1   # 随便用一个非 0 id 做 <bos>
    padding_idx = 0

    # ----------------------------
    # 建立模型
    # ----------------------------
    model = TransformerSeq2Seq(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=256,
        num_layers=3,
        num_heads=4,
        d_ff=512,
        max_len= max(src_len, tgt_len) + 2,
        dropout=0.1,
        padding_idx=padding_idx,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = cross_entropy_logits  # 支持 (B,L_tgt,V) vs (B,L_tgt)

    # ----------------------------
    # 构造 toy 数据函数
    # ----------------------------
    def make_toy_batch(batch_size):
        """
        返回:
          src_ids: (B, src_len)
          tgt_in_ids: (B, tgt_len)
          tgt_out_ids:(B, tgt_len)
        """
        # 随机 src 序列  (不含 padding_idx/bos_id)
        src_ids = torch.randint(
            low=2, high=src_vocab_size,
            size=(batch_size, src_len),
            device=device,
            dtype=torch.long,
        )

        # 构造一个简单“翻译”：比如 +1 再 clip 到 tgt_vocab 范围
        tgt_sequence = (src_ids + 1) % tgt_vocab_size  # (B,src_len)
        # 为了方便对齐，这里假设 tgt_len >= src_len
        if tgt_len > src_len:
            pad = torch.full(
                (batch_size, tgt_len - src_len),
                padding_idx,
                device=device,
                dtype=torch.long,
            )
            tgt_sequence = torch.cat([tgt_sequence, pad], dim=1)  # (B,tgt_len)

        # decoder 输入: <bos> + y[:-1]
        tgt_in_ids = tgt_sequence.clone()
        tgt_in_ids[:, 1:] = tgt_sequence[:, :-1]
        tgt_in_ids[:, 0] = bos_id

        tgt_out_ids = tgt_sequence
        return src_ids, tgt_in_ids, tgt_out_ids

    # ----------------------------
    # 训练循环
    # ----------------------------
    num_epochs = 20
    num_batches = 100

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0

        for _ in range(num_batches):
            src_ids, tgt_in_ids, tgt_out_ids = make_toy_batch(batch_size)

            logits = model(src_ids, tgt_in_ids)          # (B,L_tgt,V)
            loss = loss_fn(logits, tgt_out_ids)          # 标准 CE

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / num_batches
        print(f"[Transformer Seq2Seq toy] Epoch {epoch:02d} | loss={avg_loss:.4f}")


if __name__ == "__main__":
    demo_train_transformer_seq2seq_toy()