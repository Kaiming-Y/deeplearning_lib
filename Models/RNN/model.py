# rnn_models.py
import math
import torch
from torch import nn


# ============================================================
# 1. 多层 RNNBlock（单向），按照你给的 myRNNBlock 标准
# ============================================================
class RNNBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        batch_first: bool = False,
        dropout: float = 0.0,
    ):
        """
        手写多层 RNN:
          h_t = tanh(x_t W_ih + h_{t-1} W_hh + b_ih + b_hh)

        Args:
            input_size:   每个时间步输入特征维度
            hidden_size:  隐层维度
            num_layers:   堆叠多少层 RNN
            batch_first:  True -> input 形状为 (B, T, D); False -> (T, B, D)
            dropout:      层与层之间的 dropout（最后一层不加）
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.dropout_p = dropout

        # 每层一套参数
        self.W_ih = nn.ParameterList()
        self.W_hh = nn.ParameterList()
        self.b_ih = nn.ParameterList()
        self.b_hh = nn.ParameterList()

        for layer in range(num_layers):
            in_dim = input_size if layer == 0 else hidden_size
            self.W_ih.append(nn.Parameter(torch.empty(in_dim, hidden_size)))
            self.W_hh.append(nn.Parameter(torch.empty(hidden_size, hidden_size)))
            self.b_ih.append(nn.Parameter(torch.zeros(hidden_size)))
            self.b_hh.append(nn.Parameter(torch.zeros(hidden_size)))

        self.dropout_layer = nn.Dropout(p=dropout) if dropout > 0 and num_layers > 1 else None
        self.reset_parameters()

    def reset_parameters(self):
        for layer in range(self.num_layers):
            nn.init.kaiming_uniform_(self.W_ih[layer], a=math.sqrt(5))
            nn.init.orthogonal_(self.W_hh[layer])
            nn.init.zeros_(self.b_ih[layer])
            nn.init.zeros_(self.b_hh[layer])

    def forward(self, x, hidden=None):
        """
        x:
          if batch_first: (B, T, D)
          else:           (T, B, D)

        hidden:
          None 或 (num_layers, B, H)

        return:
          output:
            if batch_first: (B, T, H)
            else:           (T, B, H)
          h_n: (num_layers, B, H) 每层最后一个时间步的 hidden
        """
        if self.batch_first:
            batch_size, seq_len, _ = x.size()
            x_seq = x.transpose(0, 1)  # (T, B, D)
        else:
            seq_len, batch_size, _ = x.size()
            x_seq = x  # (T, B, D)

        # 处理 hidden 初值
        if hidden is None:
            h_prev = [
                x_seq.new_zeros(batch_size, self.hidden_size)
                for _ in range(self.num_layers)
            ]
        else:
            # hidden: (num_layers, B, H)
            if isinstance(hidden, torch.Tensor):
                h_prev = [hidden[layer] for layer in range(self.num_layers)]
            else:
                h_prev = hidden

        hidden_next = []
        out_seq = x_seq  # 当前层的输入 (T, B, dim)

        for layer in range(self.num_layers):
            Wih = self.W_ih[layer]  # (in_dim, H)
            Whh = self.W_hh[layer]  # (H, H)
            bih = self.b_ih[layer]  # (H,)
            bhh = self.b_hh[layer]  # (H,)

            h_t = h_prev[layer]     # (B, H)
            outputs_layer = []

            for t in range(seq_len):
                x_t = out_seq[t]  # (B, in_dim)
                h_t = torch.tanh(x_t @ Wih + bih + h_t @ Whh + bhh)  # (B, H)
                outputs_layer.append(h_t)

            out_seq = torch.stack(outputs_layer, dim=0)  # (T, B, H)
            if self.dropout_layer is not None and layer < self.num_layers - 1:
                out_seq = self.dropout_layer(out_seq)

            hidden_next.append(h_t)  # 该层最后一个时间步

        # 输出格式
        if self.batch_first:
            output = out_seq.transpose(0, 1)  # (B, T, H)
        else:
            output = out_seq                  # (T, B, H)

        h_n = torch.stack(hidden_next, dim=0)  # (num_layers, B, H)
        return output, h_n


# ============================================================
# 2. 双向 BiRNNBlock（多层双向 RNN）
# ============================================================
class BiRNNBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        batch_first: bool = False,
        dropout: float = 0.0,
    ):
        """
        多层双向 RNN:
          每层都有 forward 和 backward 两个 RNN，输出在特征维上拼接。

        output 维度:
          单方向 hidden_size -> 双向输出 dim = 2 * hidden_size
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.dropout_p = dropout

        # forward / backward 各一套参数
        self.W_ih_f = nn.ParameterList()
        self.W_hh_f = nn.ParameterList()
        self.b_ih_f = nn.ParameterList()
        self.b_hh_f = nn.ParameterList()

        self.W_ih_b = nn.ParameterList()
        self.W_hh_b = nn.ParameterList()
        self.b_ih_b = nn.ParameterList()
        self.b_hh_b = nn.ParameterList()

        for layer in range(num_layers):
            in_dim = input_size if layer == 0 else 2 * hidden_size  # 上一层输出是 2H
            # forward
            self.W_ih_f.append(nn.Parameter(torch.empty(in_dim, hidden_size)))
            self.W_hh_f.append(nn.Parameter(torch.empty(hidden_size, hidden_size)))
            self.b_ih_f.append(nn.Parameter(torch.zeros(hidden_size)))
            self.b_hh_f.append(nn.Parameter(torch.zeros(hidden_size)))
            # backward
            self.W_ih_b.append(nn.Parameter(torch.empty(in_dim, hidden_size)))
            self.W_hh_b.append(nn.Parameter(torch.empty(hidden_size, hidden_size)))
            self.b_ih_b.append(nn.Parameter(torch.zeros(hidden_size)))
            self.b_hh_b.append(nn.Parameter(torch.zeros(hidden_size)))

        self.dropout_layer = nn.Dropout(p=dropout) if dropout > 0 and num_layers > 1 else None
        self.reset_parameters()

    def reset_parameters(self):
        for layer in range(self.num_layers):
            nn.init.kaiming_uniform_(self.W_ih_f[layer], a=math.sqrt(5))
            nn.init.orthogonal_(self.W_hh_f[layer])
            nn.init.zeros_(self.b_ih_f[layer])
            nn.init.zeros_(self.b_hh_f[layer])

            nn.init.kaiming_uniform_(self.W_ih_b[layer], a=math.sqrt(5))
            nn.init.orthogonal_(self.W_hh_b[layer])
            nn.init.zeros_(self.b_ih_b[layer])
            nn.init.zeros_(self.b_hh_b[layer])

    def forward(self, x, hidden=None):
        """
        x:
          if batch_first: (B, T, D)
          else:           (T, B, D)

        hidden:
          None 或 (num_layers * 2, B, H)
          约定 0..L-1 为 forward，L..2L-1 为 backward

        return:
          output:
            if batch_first: (B, T, 2H)
            else:           (T, B, 2H)
          h_n: (num_layers * 2, B, H)
        """
        if self.batch_first:
            batch_size, seq_len, _ = x.size()
            x_seq = x.transpose(0, 1)  # (T, B, D)
        else:
            seq_len, batch_size, _ = x.size()
            x_seq = x  # (T, B, D)

        # 处理 hidden 初值
        if hidden is None:
            h_prev_f = [
                x_seq.new_zeros(batch_size, self.hidden_size)
                for _ in range(self.num_layers)
            ]
            h_prev_b = [
                x_seq.new_zeros(batch_size, self.hidden_size)
                for _ in range(self.num_layers)
            ]
        else:
            # hidden: (num_layers * 2, B, H)
            if isinstance(hidden, torch.Tensor):
                h_prev_f = [hidden[layer] for layer in range(self.num_layers)]
                h_prev_b = [hidden[layer + self.num_layers] for layer in range(self.num_layers)]
            else:
                raise ValueError("hidden must be tensor if provided for BiRNN")

        hidden_next_f = []
        hidden_next_b = []

        in_seq = x_seq  # 当前层输入 (T, B, dim)

        for layer in range(self.num_layers):
            Wih_f = self.W_ih_f[layer]
            Whh_f = self.W_hh_f[layer]
            bih_f = self.b_ih_f[layer]
            bhh_f = self.b_hh_f[layer]

            Wih_b = self.W_ih_b[layer]
            Whh_b = self.W_hh_b[layer]
            bih_b = self.b_ih_b[layer]
            bhh_b = self.b_hh_b[layer]

            # forward direction
            h_f = h_prev_f[layer]
            out_f = []
            for t in range(seq_len):
                x_t = in_seq[t]
                h_f = torch.tanh(x_t @ Wih_f + bih_f + h_f @ Whh_f + bhh_f)
                out_f.append(h_f)
            out_f = torch.stack(out_f, dim=0)  # (T, B, H)

            # backward direction
            h_b = h_prev_b[layer]
            out_b_rev = []
            for t in reversed(range(seq_len)):
                x_t = in_seq[t]
                h_b = torch.tanh(x_t @ Wih_b + bih_b + h_b @ Whh_b + bhh_b)
                out_b_rev.append(h_b)
            # 反向列表需要再翻转回来对齐时间顺序
            out_b_rev.reverse()
            out_b = torch.stack(out_b_rev, dim=0)  # (T, B, H)

            # 拼接 forward & backward
            out_cat = torch.cat([out_f, out_b], dim=2)  # (T, B, 2H)

            if self.dropout_layer is not None and layer < self.num_layers - 1:
                out_cat = self.dropout_layer(out_cat)

            in_seq = out_cat
            hidden_next_f.append(h_f)
            hidden_next_b.append(h_b)

        if self.batch_first:
            output = in_seq.transpose(0, 1)  # (B, T, 2H)
        else:
            output = in_seq                  # (T, B, 2H)

        h_n_f = torch.stack(hidden_next_f, dim=0)  # (num_layers, B, H)
        h_n_b = torch.stack(hidden_next_b, dim=0)  # (num_layers, B, H)
        h_n = torch.cat([h_n_f, h_n_b], dim=0)     # (2*num_layers, B, H)

        return output, h_n


# ============================================================
# 3. RNNClassifier：序列分类（支持单向 / 双向）
# ============================================================
class RNNClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int,
        num_layers: int = 1,
        bidirectional: bool = False,
        batch_first: bool = True,
        dropout: float = 0.0,
    ):
        """
        RNN 序列分类模型：
        - 输入: (B, T, D) 或 (T, B, D)
        - 输出: (B, num_classes)
        """
        super().__init__()
        self.batch_first = batch_first
        self.bidirectional = bidirectional

        if not bidirectional:
            self.rnn = RNNBlock(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=batch_first,
                dropout=dropout,
            )
            fc_in_dim = hidden_size
        else:
            self.rnn = BiRNNBlock(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=batch_first,
                dropout=dropout,
            )
            fc_in_dim = hidden_size * 2

        self.fc = nn.Linear(fc_in_dim, num_classes)

    def forward(self, x, hidden=None):
        """
        x: (B,T,D) if batch_first else (T,B,D)
        return:
            logits: (B, num_classes)
        """
        output, h_n = self.rnn(x, hidden)  # output: (B,T,H) or (T,B,H)

        # 取最后时间步的输出作为句子表示
        if self.batch_first:
            last_out = output[:, -1, :]  # (B, feat_dim)
        else:
            last_out = output[-1, :, :]  # (B, feat_dim)

        logits = self.fc(last_out)
        return logits, h_n


# ============================================================
# 4. RNNSequenceTagger：序列标注（每个时间步分类）
# ============================================================
class RNNSequenceTagger(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int,
        num_layers: int = 1,
        bidirectional: bool = False,
        batch_first: bool = True,
        dropout: float = 0.0,
    ):
        """
        RNN 序列标注模型:
          - 输入:  (B,T,D) 或 (T,B,D)
          - 输出:  logits 与 input 对齐的时间维:
              if batch_first: (B, T, num_classes)
              else:           (T, B, num_classes)
        """
        super().__init__()
        self.batch_first = batch_first
        self.bidirectional = bidirectional

        if not bidirectional:
            self.rnn = RNNBlock(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=batch_first,
                dropout=dropout,
            )
            feat_dim = hidden_size
        else:
            self.rnn = BiRNNBlock(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=batch_first,
                dropout=dropout,
            )
            feat_dim = hidden_size * 2

        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x, hidden=None):
        output, h_n = self.rnn(x, hidden)
        # output (B,T,feat) 或 (T,B,feat)，fc 对最后一维做线性
        logits = self.fc(output)
        return logits, h_n


# ============================================================
# 5. RNNLanguageModel：语言模型 + 文本生成
# ============================================================
class RNNLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        batch_first: bool = True,
    ):
        """
        简单 RNN 语言模型:
          - 单向 RNN（语言模型一般不用双向）
          - 输入 token 序列，输出每个位置的下一个 token 概率 logits
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.batch_first = batch_first

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = RNNBlock(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=dropout,
        )
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids, hidden=None):
        """
        input_ids:
          if batch_first: (B, T)
          else:           (T, B)
        return:
          logits: same time shape as input, 最后一维是 vocab_size
        """
        if self.batch_first:
            x = self.embedding(input_ids)           # (B,T,E)
        else:
            x = self.embedding(input_ids).transpose(0, 1)  # 你也可以改成统一风格

        output, hidden_out = self.rnn(x, hidden)    # (B,T,H) or (T,B,H)
        logits = self.fc(output)                    # (..., vocab_size)
        return logits, hidden_out

    @torch.no_grad()
    def generate(
        self,
        start_tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        sample: bool = False,
    ):
        """
        简单文本生成:
          start_tokens: (B,) 起始 token（比如 <bos>）
          返回: (B, max_new_tokens) 生成的 token 序列
        """
        self.eval()
        device = start_tokens.device
        batch_size = start_tokens.size(0)

        hidden = None
        cur_tokens = start_tokens  # (B,)
        generated = []

        for _ in range(max_new_tokens):
            # (B,1) -> embedding
            x = self.embedding(cur_tokens)  # (B,E)
            if self.batch_first:
                x = x.unsqueeze(1)          # (B,1,E)
            else:
                x = x.unsqueeze(0)          # (1,B,E)

            output, hidden = self.rnn(x, hidden)
            # 取当前时间步输出
            if self.batch_first:
                h_t = output[:, -1, :]      # (B,H)
            else:
                h_t = output[-1, :, :]      # (B,H)

            logits = self.fc(h_t)           # (B, vocab_size)
            logits = logits / max(temperature, 1e-8)

            probs = torch.softmax(logits, dim=-1)
            if sample:
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = probs.argmax(dim=-1)

            generated.append(next_tokens)
            cur_tokens = next_tokens

        # (num_steps, B) -> (B, num_steps)
        generated = torch.stack(generated, dim=0).transpose(0, 1)
        return generated


# ============================================================
# 6. Seq2Seq：RNN Encoder-Decoder（不带注意力）
# ============================================================

class RNNEncoder(nn.Module):
    """
    RNN 编码器：
      - 输入: 源句子 token 序列 src_ids: (B, T_src)
      - 输出:
          enc_outputs: (B, T_src, H)  每个时间步的隐藏状态
          enc_hidden:  (num_layers, B, H) 最后一个时间步的 hidden，用于传给 decoder
    """

    def __init__(
        self,
        vocab_size: int,
        embed_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        padding_idx: int = 0,
        batch_first: bool = True,
    ):
        super().__init__()
        self.batch_first = batch_first
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=padding_idx)
        self.rnn = RNNBlock(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=dropout,
        )

    def forward(self, src_ids, hidden=None):
        """
        src_ids: (B, T_src) or (T_src, B) 取决于 batch_first
        """
        if self.batch_first:
            # (B,T_src) -> (B,T_src,E)
            x = self.embedding(src_ids)
        else:
            # (T_src,B) -> (T_src,B,E)
            x = self.embedding(src_ids)

        enc_outputs, enc_hidden = self.rnn(x, hidden)
        return enc_outputs, enc_hidden


class RNNDecoder(nn.Module):
    """
    RNN 解码器（训练时使用 teacher forcing）：

      - 输入:
          tgt_ids:     (B, T_tgt)  decoder 输入序列（通常是 <bos> + y[:-1]）
          init_hidden: (num_layers, B, H)  编码器最后的 hidden
      - 输出:
          logits:      (B, T_tgt, vocab_size)
          hidden_out:  (num_layers, B, H)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        padding_idx: int = 0,
        batch_first: bool = True,
    ):
        super().__init__()
        self.batch_first = batch_first
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=padding_idx)
        self.rnn = RNNBlock(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=dropout,
        )
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(self, tgt_ids, init_hidden):
        """
        tgt_ids: (B, T_tgt) or (T_tgt, B)
        init_hidden: (num_layers, B, H)
        """
        if self.batch_first:
            x = self.embedding(tgt_ids)      # (B,T_tgt,E)
        else:
            x = self.embedding(tgt_ids)      # (T_tgt,B,E)

        outputs, hidden_out = self.rnn(x, init_hidden)  # (...,H)
        logits = self.fc_out(outputs)                   # (...,V)
        return logits, hidden_out


class RNNSeq2Seq(nn.Module):
    """
    标准 Seq2Seq RNN Encoder-Decoder（不带注意力）：

      训练时（teacher forcing）：
        src_ids: (B, T_src)
        tgt_in:  (B, T_tgt)   = <bos> + y[:-1]
        forward 返回:
          logits: (B, T_tgt, V)

      推理时可用 greedy_decode():
        给 src_ids + bos_id，逐步生成若干步目标 token。
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        src_embed_size: int,
        tgt_embed_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        src_padding_idx: int = 0,
        tgt_padding_idx: int = 0,
        batch_first: bool = True,
    ):
        super().__init__()
        self.batch_first = batch_first
        self.tgt_vocab_size = tgt_vocab_size

        self.encoder = RNNEncoder(
            vocab_size=src_vocab_size,
            embed_size=src_embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            padding_idx=src_padding_idx,
            batch_first=batch_first,
        )

        self.decoder = RNNDecoder(
            vocab_size=tgt_vocab_size,
            embed_size=tgt_embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            padding_idx=tgt_padding_idx,
            batch_first=batch_first,
        )

    def forward(self, src_ids, tgt_input_ids, enc_hidden=None):
        """
        训练用 forward（全量 teacher forcing）：

        src_ids:      (B, T_src) / (T_src,B)
        tgt_input_ids:(B, T_tgt) / (T_tgt,B)  解码器输入（shift 后的序列）
        enc_hidden:   可选编码器初始隐状态（一般 None）

        return:
          logits: (B, T_tgt, V)
        """
        # 1) 编码器
        enc_outputs, enc_last_hidden = self.encoder(src_ids, enc_hidden)

        # 2) 解码器（teacher forcing）
        logits, dec_hidden = self.decoder(tgt_input_ids, enc_last_hidden)
        return logits, (enc_outputs, enc_last_hidden, dec_hidden)

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int | None = None,
        max_tgt_len: int = 50,
    ):
        """
        推理用的贪心解码（类似你 LM 里的 generate）：

        src_ids: (B, T_src)  源句子 token
        bos_id:  int         目标语言 BOS token
        eos_id:  int or None 若给定，在遇到 eos 后提前停止
        max_tgt_len: int     生成的最大长度

        return:
          all_tokens: (B, max_len) 生成的目标 token 序列
        """
        self.eval()
        device = src_ids.device
        batch_size = src_ids.size(0)

        # 1) 编码
        enc_outputs, enc_last_hidden = self.encoder(src_ids, hidden=None)

        # 2) 逐步解码
        # cur_tokens: 当前时间步 decoder 输入 token（初始为 BOS）
        cur_tokens = torch.full(
            (batch_size,), bos_id, dtype=torch.long, device=device
        )
        hidden = enc_last_hidden

        generated = []

        for t in range(max_tgt_len):
            # 形状对齐给 decoder.rnn
            if self.batch_first:
                dec_input = cur_tokens.unsqueeze(1)    # (B,1)
            else:
                dec_input = cur_tokens.unsqueeze(0)    # (1,B)

            # 只解一个时间步（可以用 decoder + RNNBlock）
            logits_step, hidden = self.decoder(dec_input, hidden)
            # logits_step: (B,1,V) or (1,B,V)
            if self.batch_first:
                logits_step = logits_step[:, -1, :]   # (B,V)
            else:
                logits_step = logits_step[-1, :, :]   # (B,V)

            probs = torch.softmax(logits_step, dim=-1)
            next_tokens = probs.argmax(dim=-1)        # (B,)

            generated.append(next_tokens)
            cur_tokens = next_tokens

        # (T,B) -> (B,T)
        generated = torch.stack(generated, dim=0)
        if self.batch_first:
            generated = generated.transpose(0, 1)     # (B,T)
        # 如果需要根据 eos 截断，可以在外部自己处理
        return generated
    

# ============================================================
# 7. Seq2Seq with Attention：RNN Encoder-Decoder + Luong dot 注意力
# ============================================================

class DotAttention(nn.Module):
    """
    Luong 'dot' 注意力（最简单好记的一种）：

      score(h_t, h_s) = h_s · h_t^T   (点积)
      α_t = softmax(score_t)         (在所有 source 位置上归一化)
      context_t = Σ_s α_t,s * h_s

    这里:
      dec_hidden: (B, H)   当前 decoder 的 hidden (顶层)
      enc_outputs: (B, T_src, H)  encoder 所有时间步的 hidden
      src_mask: (B, T_src)  1/True 表示有效，0/False 表示 padding
    """

    def __init__(self):
        super().__init__()

    def forward(self, dec_hidden, enc_outputs, src_mask=None):
        """
        dec_hidden:  (B, H)
        enc_outputs: (B, T_src, H)
        src_mask:    (B, T_src) 或 None

        return:
          context: (B, H)
          attn_weights: (B, T_src)
        """
        # (B, T_src, H) @ (B, H, 1) -> (B, T_src, 1) -> squeeze -> (B, T_src)
        scores = torch.bmm(
            enc_outputs, dec_hidden.unsqueeze(2)
        ).squeeze(2)  # (B, T_src)

        if src_mask is not None:
            # src_mask == 0 的地方设为 -inf
            scores = scores.masked_fill(src_mask == 0, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)  # (B, T_src)

        # context = Σ_s α_s * h_s
        # (B, 1, T_src) @ (B, T_src, H) -> (B, 1, H) -> squeeze -> (B, H)
        context = torch.bmm(
            attn_weights.unsqueeze(1), enc_outputs
        ).squeeze(1)  # (B, H)
        return context, attn_weights


class RNNDecoderWithAttention(nn.Module):
    """
    带 Luong dot 注意力的 Decoder：

      训练（teacher forcing）时:
        - 输入: tgt_ids (B, T_tgt), enc_outputs (B, T_src, H), enc_hidden (num_layers,B,H), src_mask (B,T_src)
        - 输出: logits (B, T_tgt, V)

      注意力计算:
        对每个 decoder 时间步 t:
          h_t       = decoder RNN 输出 hidden_t (B,H)
          context_t = Attention(h_t, enc_outputs)
          concat    = [h_t ; context_t]
          out_t     = tanh(W_c concat)
          logits_t  = W_out out_t
    """

    def __init__(
        self,
        vocab_size: int,
        embed_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        padding_idx: int = 0,
        batch_first: bool = True,
    ):
        super().__init__()
        self.batch_first = batch_first
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=padding_idx)
        self.rnn = RNNBlock(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=dropout,
        )

        self.attn = DotAttention()
        # 把 [h_t; context_t] → 一个新的“融合表示”
        self.W_c = nn.Linear(hidden_size * 2, hidden_size)
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(self, tgt_ids, enc_outputs, enc_hidden, src_mask=None):
        """
        tgt_ids:    (B, T_tgt) or (T_tgt, B)
        enc_outputs:(B, T_src, H)
        enc_hidden: (num_layers, B, H)
        src_mask:   (B, T_src)  1 = 有效，0 = padding

        return:
          logits: (B, T_tgt, V)
          attn_weights_all: (B, T_tgt, T_src)
        """
        # 1) 嵌入 + RNN（整段跑一遍）
        if self.batch_first:
            x = self.embedding(tgt_ids)  # (B,T_tgt,E)
        else:
            x = self.embedding(tgt_ids)  # (T_tgt,B,E)

        rnn_outputs, hidden_out = self.rnn(x, enc_hidden)
        # rnn_outputs: (B,T_tgt,H) or (T_tgt,B,H)

        if not self.batch_first:
            # 统一成 (B,T_tgt,H) 便于后面循环
            rnn_outputs = rnn_outputs.transpose(0, 1)  # (B,T_tgt,H)
            enc_outputs = enc_outputs.transpose(0, 1)  # 如果之前不是 (B,T_src,H) 的话

        B, T_tgt, H = rnn_outputs.shape
        _, T_src, _ = enc_outputs.shape

        logits_list = []
        attn_list = []

        # 2) 对每个 decoder 时间步，做注意力 + 输出
        for t in range(T_tgt):
            h_t = rnn_outputs[:, t, :]  # (B,H)
            context_t, attn_t = self.attn(h_t, enc_outputs, src_mask)  # (B,H), (B,T_src)

            # 拼接 [h_t; context_t]
            concat = torch.cat([h_t, context_t], dim=-1)  # (B,2H)
            fused = torch.tanh(self.W_c(concat))          # (B,H)
            logits_t = self.fc_out(fused)                 # (B,V)

            logits_list.append(logits_t)
            attn_list.append(attn_t)

        # 3) 堆叠所有时间步
        # (T_tgt,B,V) -> (B,T_tgt,V)
        logits = torch.stack(logits_list, dim=1)      # (B,T_tgt,V)
        attn_weights_all = torch.stack(attn_list, dim=1)  # (B,T_tgt,T_src)
        return logits, hidden_out, attn_weights_all

    @torch.no_grad()
    def greedy_decode(
        self,
        enc_outputs,
        enc_hidden,
        src_mask,
        bos_id: int,
        max_tgt_len: int,
    ):
        """
        推理时：给定 encoder 输出 + hidden，从 BOS 开始贪心解码。

        enc_outputs: (B, T_src, H)
        enc_hidden:  (num_layers, B, H)
        src_mask:    (B, T_src)
        bos_id:      int
        max_tgt_len: int

        return:
          generated: (B, max_tgt_len)
        """
        self.eval()
        device = enc_outputs.device
        num_layers = enc_hidden.size(0)
        batch_size = enc_hidden.size(1)

        # 当前时间步输入 token
        cur_tokens = torch.full(
            (batch_size,), bos_id, dtype=torch.long, device=device
        )
        hidden = enc_hidden
        generated = []

        for t in range(max_tgt_len):
            # 1) 嵌入 + RNN 走一个时间步
            if self.batch_first:
                x = self.embedding(cur_tokens).unsqueeze(1)  # (B,1,E)
            else:
                x = self.embedding(cur_tokens).unsqueeze(0)  # (1,B,E)

            rnn_outputs, hidden = self.rnn(x, hidden)
            if self.batch_first:
                h_t = rnn_outputs[:, -1, :]  # (B,H)
            else:
                h_t = rnn_outputs[-1, :, :]  # (B,H)

            # 2) 注意力
            context_t, attn_t = self.attn(h_t, enc_outputs, src_mask)

            concat = torch.cat([h_t, context_t], dim=-1)
            fused = torch.tanh(self.W_c(concat))
            logits_t = self.fc_out(fused)               # (B,V)
            probs = torch.softmax(logits_t, dim=-1)
            next_tokens = probs.argmax(dim=-1)          # (B,)

            generated.append(next_tokens)
            cur_tokens = next_tokens

        generated = torch.stack(generated, dim=1)       # (B, max_tgt_len)
        return generated


class RNNSeq2SeqWithAttention(nn.Module):
    """
    RNN seq2seq + 注意力 总封装：

      训练:
        src_ids:      (B, T_src)
        tgt_input_ids:(B, T_tgt) = decoder 输入（<bos> + y[:-1]）
        返回 logits:  (B, T_tgt, V)

      推理:
        用 greedy_decode(src_ids, bos_id, ...) 逐步生成。
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        src_embed_size: int,
        tgt_embed_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        src_padding_idx: int = 0,
        tgt_padding_idx: int = 0,
        batch_first: bool = True,
    ):
        super().__init__()
        self.batch_first = batch_first
        self.src_padding_idx = src_padding_idx

        self.encoder = RNNEncoder(
            vocab_size=src_vocab_size,
            embed_size=src_embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            padding_idx=src_padding_idx,
            batch_first=batch_first,
        )

        self.decoder = RNNDecoderWithAttention(
            vocab_size=tgt_vocab_size,
            embed_size=tgt_embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            padding_idx=tgt_padding_idx,
            batch_first=batch_first,
        )

    def make_src_mask(self, src_ids):
        """
        src_ids: (B, T_src)
        返回:
          src_mask: (B, T_src) 1=有效 0=padding
        """
        return (src_ids != self.src_padding_idx).long()

    def forward(self, src_ids, tgt_input_ids, enc_hidden=None):
        """
        src_ids:       (B, T_src)
        tgt_input_ids: (B, T_tgt)  decoder 输入
        enc_hidden:    编码器初始 hidden，一般 None

        return:
          logits: (B, T_tgt, V)
          extra:  (enc_outputs, enc_last_hidden, dec_hidden, attn_weights)
        """
        # 1) 编码器
        enc_outputs, enc_last_hidden = self.encoder(src_ids, enc_hidden)
        src_mask = self.make_src_mask(src_ids)  # (B,T_src)

        # 2) 带注意力的解码器
        logits, dec_hidden, attn_weights = self.decoder(
            tgt_ids=tgt_input_ids,
            enc_outputs=enc_outputs,
            enc_hidden=enc_last_hidden,
            src_mask=src_mask,
        )
        return logits, (enc_outputs, enc_last_hidden, dec_hidden, attn_weights)

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        max_tgt_len: int = 50,
    ):
        """
        src_ids: (B,T_src)
        返回: generated: (B, max_tgt_len)
        """
        self.eval()
        # 编码
        enc_outputs, enc_last_hidden = self.encoder(src_ids, hidden=None)
        src_mask = self.make_src_mask(src_ids)  # (B,T_src)

        # 解码
        generated = self.decoder.greedy_decode(
            enc_outputs=enc_outputs,
            enc_hidden=enc_last_hidden,
            src_mask=src_mask,
            bos_id=bos_id,
            max_tgt_len=max_tgt_len,
        )
        return generated


# ============================================================
# 手写 cross entropy（如果你不想用 nn.CrossEntropyLoss）
# ============================================================
def cross_entropy_logits(logits, targets):
    """
    logits: (B, C) 或 (B,T,C) / (T,B,C)
    targets: 同时间维的 int64 标签
    只做最后一维 softmax + CE。
    """
    if logits.dim() == 2:
        # (B,C)
        log_probs = logits - logits.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits.size(0)), targets].mean()
        return loss
    else:
        # 展平时间维
        # e.g. (B,T,C) & (B,T)
        num_classes = logits.size(-1)
        logits_flat = logits.reshape(-1, num_classes)
        targets_flat = targets.reshape(-1)
        log_probs = logits_flat - logits_flat.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits_flat.size(0)), targets_flat].mean()
        return loss
