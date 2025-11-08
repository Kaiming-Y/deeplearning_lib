# lstm_models.py
import math
import torch
from torch import nn


# ============================================================
# 1. 多层 LSTMBlock（单向）
# ============================================================
class LSTMBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        batch_first: bool = False,
        dropout: float = 0.0,
    ):
        """
        手写多层 LSTM:
          i_t = σ(x_t W_ii + h_{t-1} W_hi + b_i)
          f_t = σ(x_t W_if + h_{t-1} W_hf + b_f)
          g_t = tanh(x_t W_ig + h_{t-1} W_hg + b_g)
          o_t = σ(x_t W_io + h_{t-1} W_ho + b_o)
          c_t = f_t * c_{t-1} + i_t * g_t
          h_t = o_t * tanh(c_t)

        参数打包成:
          W_ih: (in_dim, 4H)
          W_hh: (H, 4H)
          b_ih, b_hh: (4H,)
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.dropout_p = dropout

        self.W_ih = nn.ParameterList()
        self.W_hh = nn.ParameterList()
        self.b_ih = nn.ParameterList()
        self.b_hh = nn.ParameterList()

        for layer in range(num_layers):
            in_dim = input_size if layer == 0 else hidden_size
            self.W_ih.append(nn.Parameter(torch.empty(in_dim, 4 * hidden_size)))
            self.W_hh.append(nn.Parameter(torch.empty(hidden_size, 4 * hidden_size)))
            self.b_ih.append(nn.Parameter(torch.empty(4 * hidden_size)))
            self.b_hh.append(nn.Parameter(torch.empty(4 * hidden_size)))

        self.dropout_layer = (
            nn.Dropout(p=dropout) if dropout > 0.0 and num_layers > 1 else None
        )

        self.reset_parameters()

    def reset_parameters(self):
        # xavier + orthogonal，忘记门 bias 初始化为 1
        for layer in range(self.num_layers):
            nn.init.xavier_uniform_(self.W_ih[layer])
            nn.init.orthogonal_(self.W_hh[layer])

            nn.init.zeros_(self.b_ih[layer])
            nn.init.zeros_(self.b_hh[layer])

            # forget gate 偏置设为 1: [i, f, g, o]
            with torch.no_grad():
                H = self.hidden_size
                self.b_ih[layer][H : 2 * H].fill_(1.0)
                self.b_hh[layer][H : 2 * H].fill_(0.0)  # 这个可以留 0

    def forward(self, x, hidden=None):
        """
        x:
          if batch_first: (B, T, D)
          else:           (T, B, D)

        hidden:
          None 或 (h_0, c_0)
          其中 h_0, c_0: (num_layers, B, H)

        return:
          output:
            if batch_first: (B, T, H)
            else:           (T, B, H)
          (h_n, c_n):
            h_n, c_n: (num_layers, B, H)
        """
        if self.batch_first:
            batch_size, seq_len, _ = x.size()
            x_seq = x.transpose(0, 1)  # (T,B,D)
        else:
            seq_len, batch_size, _ = x.size()
            x_seq = x                 # (T,B,D)

        # 处理 hidden 初值
        if hidden is None:
            h_prev = [
                x_seq.new_zeros(batch_size, self.hidden_size)
                for _ in range(self.num_layers)
            ]
            c_prev = [
                x_seq.new_zeros(batch_size, self.hidden_size)
                for _ in range(self.num_layers)
            ]
        else:
            h_0, c_0 = hidden  # 都是 (num_layers,B,H)
            if isinstance(h_0, torch.Tensor):
                h_prev = [h_0[layer] for layer in range(self.num_layers)]
                c_prev = [c_0[layer] for layer in range(self.num_layers)]
            else:
                h_prev, c_prev = hidden

        h_next = []
        c_next = []

        in_seq = x_seq  # 当前层输入: (T,B,dim)

        for layer in range(self.num_layers):
            W_ih = self.W_ih[layer]  # (in_dim,4H)
            W_hh = self.W_hh[layer]  # (H,4H)
            b_ih = self.b_ih[layer]  # (4H,)
            b_hh = self.b_hh[layer]  # (4H,)

            h_t = h_prev[layer]      # (B,H)
            c_t = c_prev[layer]      # (B,H)

            outputs_layer = []

            for t in range(seq_len):
                x_t = in_seq[t]      # (B,in_dim)

                gates = x_t @ W_ih + b_ih + h_t @ W_hh + b_hh  # (B,4H)
                i, f, g, o = gates.chunk(4, dim=-1)

                i = torch.sigmoid(i)
                f = torch.sigmoid(f)
                g = torch.tanh(g)
                o = torch.sigmoid(o)

                c_t = f * c_t + i * g
                h_t = o * torch.tanh(c_t)

                outputs_layer.append(h_t)

            out_seq = torch.stack(outputs_layer, dim=0)  # (T,B,H)

            if self.dropout_layer is not None and layer < self.num_layers - 1:
                out_seq = self.dropout_layer(out_seq)

            in_seq = out_seq
            h_next.append(h_t)
            c_next.append(c_t)

        if self.batch_first:
            output = in_seq.transpose(0, 1)  # (B,T,H)
        else:
            output = in_seq                  # (T,B,H)

        h_n = torch.stack(h_next, dim=0)     # (num_layers,B,H)
        c_n = torch.stack(c_next, dim=0)     # (num_layers,B,H)
        return output, (h_n, c_n)


# ============================================================
# 2. 多层 BiLSTMBlock（双向 LSTM）
# ============================================================
class BiLSTMBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        batch_first: bool = False,
        dropout: float = 0.0,
    ):
        """
        多层双向 LSTM:
          每层有 forward 和 backward 两个 LSTM，
          输出在特征维上拼接 -> dim = 2H
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.dropout_p = dropout

        # forward / backward 各一套 4H 权重
        self.W_ih_f = nn.ParameterList()
        self.W_hh_f = nn.ParameterList()
        self.b_ih_f = nn.ParameterList()
        self.b_hh_f = nn.ParameterList()

        self.W_ih_b = nn.ParameterList()
        self.W_hh_b = nn.ParameterList()
        self.b_ih_b = nn.ParameterList()
        self.b_hh_b = nn.ParameterList()

        for layer in range(num_layers):
            in_dim = input_size if layer == 0 else 2 * hidden_size

            # forward
            self.W_ih_f.append(nn.Parameter(torch.empty(in_dim, 4 * hidden_size)))
            self.W_hh_f.append(nn.Parameter(torch.empty(hidden_size, 4 * hidden_size)))
            self.b_ih_f.append(nn.Parameter(torch.empty(4 * hidden_size)))
            self.b_hh_f.append(nn.Parameter(torch.empty(4 * hidden_size)))

            # backward
            self.W_ih_b.append(nn.Parameter(torch.empty(in_dim, 4 * hidden_size)))
            self.W_hh_b.append(nn.Parameter(torch.empty(hidden_size, 4 * hidden_size)))
            self.b_ih_b.append(nn.Parameter(torch.empty(4 * hidden_size)))
            self.b_hh_b.append(nn.Parameter(torch.empty(4 * hidden_size)))

        self.dropout_layer = (
            nn.Dropout(p=dropout) if dropout > 0.0 and num_layers > 1 else None
        )

        self.reset_parameters()

    def reset_parameters(self):
        H = self.hidden_size
        for layer in range(self.num_layers):
            # forward
            nn.init.xavier_uniform_(self.W_ih_f[layer])
            nn.init.orthogonal_(self.W_hh_f[layer])
            nn.init.zeros_(self.b_ih_f[layer])
            nn.init.zeros_(self.b_hh_f[layer])
            with torch.no_grad():
                self.b_ih_f[layer][H : 2 * H].fill_(1.0)

            # backward
            nn.init.xavier_uniform_(self.W_ih_b[layer])
            nn.init.orthogonal_(self.W_hh_b[layer])
            nn.init.zeros_(self.b_ih_b[layer])
            nn.init.zeros_(self.b_hh_b[layer])
            with torch.no_grad():
                self.b_ih_b[layer][H : 2 * H].fill_(1.0)

    def forward(self, x, hidden=None):
        """
        x:
          if batch_first: (B,T,D)
          else:           (T,B,D)

        hidden:
          None 或 (h_0, c_0)
          其中 h_0, c_0: (num_layers*2, B, H)
          前 num_layers 层是 forward，后 num_layers 层是 backward

        return:
          output:
            if batch_first: (B,T,2H)
            else:           (T,B,2H)
          (h_n, c_n):
            h_n, c_n: (num_layers*2, B, H)
        """
        if self.batch_first:
            batch_size, seq_len, _ = x.size()
            x_seq = x.transpose(0, 1)  # (T,B,D)
        else:
            seq_len, batch_size, _ = x.size()
            x_seq = x

        H = self.hidden_size

        if hidden is None:
            h_prev_f = [
                x_seq.new_zeros(batch_size, H) for _ in range(self.num_layers)
            ]
            c_prev_f = [
                x_seq.new_zeros(batch_size, H) for _ in range(self.num_layers)
            ]
            h_prev_b = [
                x_seq.new_zeros(batch_size, H) for _ in range(self.num_layers)
            ]
            c_prev_b = [
                x_seq.new_zeros(batch_size, H) for _ in range(self.num_layers)
            ]
        else:
            h_0, c_0 = hidden  # (2L,B,H)
            h_prev_f = [h_0[layer] for layer in range(self.num_layers)]
            h_prev_b = [h_0[layer + self.num_layers] for layer in range(self.num_layers)]
            c_prev_f = [c_0[layer] for layer in range(self.num_layers)]
            c_prev_b = [c_0[layer + self.num_layers] for layer in range(self.num_layers)]

        h_next_f, c_next_f = [], []
        h_next_b, c_next_b = [], []

        in_seq = x_seq  # (T,B,dim)

        for layer in range(self.num_layers):
            W_ih_f = self.W_ih_f[layer]
            W_hh_f = self.W_hh_f[layer]
            b_ih_f = self.b_ih_f[layer]
            b_hh_f = self.b_hh_f[layer]

            W_ih_b = self.W_ih_b[layer]
            W_hh_b = self.W_hh_b[layer]
            b_ih_b = self.b_ih_b[layer]
            b_hh_b = self.b_hh_b[layer]

            # forward direction
            h_f = h_prev_f[layer]
            c_f = c_prev_f[layer]
            out_f = []

            for t in range(seq_len):
                x_t = in_seq[t]
                gates = x_t @ W_ih_f + b_ih_f + h_f @ W_hh_f + b_hh_f
                i, f, g, o = gates.chunk(4, dim=-1)
                i = torch.sigmoid(i)
                f = torch.sigmoid(f)
                g = torch.tanh(g)
                o = torch.sigmoid(o)

                c_f = f * c_f + i * g
                h_f = o * torch.tanh(c_f)
                out_f.append(h_f)
            out_f = torch.stack(out_f, dim=0)  # (T,B,H)

            # backward direction
            h_b = h_prev_b[layer]
            c_b = c_prev_b[layer]
            out_b_rev = []
            for t in reversed(range(seq_len)):
                x_t = in_seq[t]
                gates = x_t @ W_ih_b + b_ih_b + h_b @ W_hh_b + b_hh_b
                i, f, g, o = gates.chunk(4, dim=-1)
                i = torch.sigmoid(i)
                f = torch.sigmoid(f)
                g = torch.tanh(g)
                o = torch.sigmoid(o)

                c_b = f * c_b + i * g
                h_b = o * torch.tanh(c_b)
                out_b_rev.append(h_b)
            out_b_rev.reverse()
            out_b = torch.stack(out_b_rev, dim=0)  # (T,B,H)

            out_cat = torch.cat([out_f, out_b], dim=2)  # (T,B,2H)

            if self.dropout_layer is not None and layer < self.num_layers - 1:
                out_cat = self.dropout_layer(out_cat)

            in_seq = out_cat
            h_next_f.append(h_f)
            c_next_f.append(c_f)
            h_next_b.append(h_b)
            c_next_b.append(c_b)

        if self.batch_first:
            output = in_seq.transpose(0, 1)  # (B,T,2H)
        else:
            output = in_seq                  # (T,B,2H)

        h_n_f = torch.stack(h_next_f, dim=0)  # (L,B,H)
        c_n_f = torch.stack(c_next_f, dim=0)
        h_n_b = torch.stack(h_next_b, dim=0)
        c_n_b = torch.stack(c_next_b, dim=0)

        h_n = torch.cat([h_n_f, h_n_b], dim=0)  # (2L,B,H)
        c_n = torch.cat([c_n_f, c_n_b], dim=0)
        return output, (h_n, c_n)


# ============================================================
# 3. LSTMClassifier：序列分类（支持单向 / 双向）
# ============================================================
class LSTMClassifier(nn.Module):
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
        LSTM 序列分类模型：
        和之前 RNNClassifier 结构对应：
          - 用最后时间步的输出作为句子表示
        """
        super().__init__()
        self.batch_first = batch_first
        self.bidirectional = bidirectional

        if not bidirectional:
            self.lstm = LSTMBlock(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=batch_first,
                dropout=dropout,
            )
            fc_in_dim = hidden_size
        else:
            self.lstm = BiLSTMBlock(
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
          logits: (B,num_classes)
          (h_n, c_n)
        """
        output, (h_n, c_n) = self.lstm(x, hidden)

        # 取最后时间步输出
        if self.batch_first:
            last_out = output[:, -1, :]   # (B,feat_dim)
        else:
            last_out = output[-1, :, :]   # (B,feat_dim)

        logits = self.fc(last_out)
        return logits, (h_n, c_n)


# ============================================================
# 4. LSTMSequenceTagger：序列标注（每个时间步分类）
# ============================================================
class LSTMSequenceTagger(nn.Module):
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
        LSTM 序列标注模型：
          - 输入: (B,T,D) 或 (T,B,D)
          - 输出: logits 和输入时间维对应:
              if batch_first: (B,T,C)
              else:           (T,B,C)
        """
        super().__init__()
        self.batch_first = batch_first
        self.bidirectional = bidirectional

        if not bidirectional:
            self.lstm = LSTMBlock(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=batch_first,
                dropout=dropout,
            )
            feat_dim = hidden_size
        else:
            self.lstm = BiLSTMBlock(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=batch_first,
                dropout=dropout,
            )
            feat_dim = hidden_size * 2

        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x, hidden=None):
        output, (h_n, c_n) = self.lstm(x, hidden)
        logits = self.fc(output)   # 对最后一维做线性
        return logits, (h_n, c_n)


# ============================================================
# 5. LSTMLanguageModel：语言模型 + 文本生成
# ============================================================
class LSTMLanguageModel(nn.Module):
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
        LSTM 语言模型:
          - 单向 LSTM
          - 输入 token id 序列，输出每个时间步下一个 token 的 logits
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.batch_first = batch_first

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = LSTMBlock(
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
          if batch_first: (B,T)
          else:           (T,B)
        return:
          logits: same time shape as input, 最后一维是 vocab_size
          (h_n, c_n)
        """
        if self.batch_first:
            x = self.embedding(input_ids)        # (B,T,E)
        else:
            x = self.embedding(input_ids)        # (T,B,E)

        output, (h_n, c_n) = self.lstm(x, hidden)  # (B,T,H) or (T,B,H)
        logits = self.fc(output)                   # (...,V)
        return logits, (h_n, c_n)

    @torch.no_grad()
    def generate(
        self,
        start_tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        sample: bool = False,
    ):
        """
        简单生成:
          start_tokens: (B,) 起始 token
          返回: (B, max_new_tokens)
        """
        self.eval()
        device = start_tokens.device
        batch_size = start_tokens.size(0)

        # 初始化 hidden
        hidden = None
        cur_tokens = start_tokens   # (B,)
        generated = []

        for _ in range(max_new_tokens):
            x = self.embedding(cur_tokens)  # (B,E)

            if self.batch_first:
                x = x.unsqueeze(1)          # (B,1,E)
            else:
                x = x.unsqueeze(0)          # (1,B,E)

            output, hidden = self.lstm(x, hidden)
            if self.batch_first:
                h_t = output[:, -1, :]      # (B,H)
            else:
                h_t = output[-1, :, :]      # (B,H)

            logits = self.fc(h_t)           # (B,V)
            logits = logits / max(temperature, 1e-8)
            probs = torch.softmax(logits, dim=-1)

            if sample:
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = probs.argmax(dim=-1)

            generated.append(next_tokens)
            cur_tokens = next_tokens

        generated = torch.stack(generated, dim=0).transpose(0, 1)  # (B,steps)
        return generated

# ============================================================
# 6. BiLSTM-CRF 序列标注模型
# ============================================================


class BiLSTMCRFTagger(nn.Module):
    """
    BiLSTM-CRF 序列标注模型（不使用 nn.LSTM / 第三方 CRF）：

    结构：
      input (B,T,D)
        → BiLSTMBlock 输出 (B,T,2H)
        → Linear: (B,T,num_tags) 记为 emissions
        → CRF 层：建模标签序列的转移，训练用 log-likelihood，测试用 Viterbi 解码。

    参数：
      input_size  : 输入特征维度 D
      hidden_size : BiLSTM 每个方向的 hidden 维度 H
      num_tags    : 标签数 C
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_tags: int,
        num_layers: int = 1,
        batch_first: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_tags = num_tags
        self.batch_first = batch_first

        # BiLSTM: 输出特征维度 = 2 * hidden_size
        self.bilstm = BiLSTMBlock(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=dropout,
        )
        self.hidden2tag = nn.Linear(2 * hidden_size, num_tags)

        # CRF 参数：
        # transitions[i, j] 表示 从 tag i → tag j 的转移分数
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        # 序列起始 & 结束转移
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.transitions)
        nn.init.zeros_(self.start_transitions)
        nn.init.zeros_(self.end_transitions)

    # -----------------------------
    # 公共接口 1：前向 + loss（训练时）
    # -----------------------------
    def forward(self, x, tags=None, mask=None):
        """
        x:    (B,T,D) if batch_first else (T,B,D)
        tags: (B,T)  int64 标签（可选）
        mask: (B,T)  bool 或 0/1，标记有效位置（可选）

        如果 tags is not None:
            返回 (loss, best_paths)
        否则:
            只返回 best_paths（用于推理）
        """
        emissions = self._compute_emissions(x)  # (B,T,num_tags)

        if mask is None:
            # 默认所有时间步有效
            mask = torch.ones(
                emissions.size()[:2], dtype=torch.bool, device=emissions.device
            )

        if tags is None:
            best_paths = self.decode(emissions, mask)
            return best_paths

        # 训练：负对数似然
        loss = self.neg_log_likelihood(emissions, tags, mask)
        best_paths = self.decode(emissions, mask)
        return loss, best_paths

    # -----------------------------
    # Step 1: BiLSTM + Linear → emissions
    # -----------------------------
    def _compute_emissions(self, x):
        """
        x: (B,T,D) or (T,B,D)
        return: emissions: (B,T,num_tags)
        """
        if not self.batch_first:
            # 转成 (B,T,D)
            x = x.transpose(0, 1)

        lstm_out, _ = self.bilstm(x)  # (B,T,2H)
        emissions = self.hidden2tag(lstm_out)  # (B,T,num_tags)
        return emissions

    # -----------------------------
    # Step 2: CRF 损失：-log P(y | x)
    # -----------------------------
    def neg_log_likelihood(self, emissions, tags, mask):
        """
        emissions: (B,T,num_tags)
        tags:      (B,T) int64
        mask:      (B,T) bool

        返回：平均 negative log-likelihood
        """
        # gold path 的得分
        gold_score = self._compute_gold_score(emissions, tags, mask)  # (B,)
        # 所有路径的 log-sum-exp (partition function)
        log_partition = self._compute_log_partition(emissions, mask)  # (B,)
        nll = (log_partition - gold_score).mean()
        return nll

    def _compute_gold_score(self, emissions, tags, mask):
        """
        计算正确标签序列的总得分 s(x, y):

        s(x,y) = start_trans[y_0]
                 + sum_t emissions[t, y_t]
                 + sum_t transitions[y_{t-1}, y_t]
                 + end_trans[y_{last}]
        """
        B, T, C = emissions.shape

        # 起始分数：start_transitions[y_0]
        score = self.start_transitions[tags[:, 0]]  # (B,)

        # 加上第 0 个位置的 emission
        score = score + emissions[:, 0, :].gather(1, tags[:, 0:1]).squeeze(1)

        for t in range(1, T):
            mask_t = mask[:, t]

            # 从 y_{t-1} → y_t 的转移分数
            prev_tag = tags[:, t - 1]
            curr_tag = tags[:, t]

            transition_score = self.transitions[prev_tag, curr_tag]  # (B,)
            emission_score = emissions[:, t, :].gather(1, curr_tag.unsqueeze(1)).squeeze(1)

            # 只有 mask=1 的位置才加分
            score = score + (transition_score + emission_score) * mask_t

        # 结束分数：end_transitions[y_last]
        last_tag_indices = mask.long().sum(dim=1) - 1  # (B,)
        last_tags = tags.gather(1, last_tag_indices.unsqueeze(1)).squeeze(1)
        score = score + self.end_transitions[last_tags]

        return score  # (B,)

    def _compute_log_partition(self, emissions, mask):
        """
        前向算法 (log-sum-exp) 计算 log Z(x)：

        α_0(k) = start_transitions[k] + emissions[0, k]
        α_t(k) = log_sum_j ( α_{t-1}(j) + transitions[j,k] ) + emissions[t,k]
        """
        B, T, C = emissions.shape

        # 初始化：α_0
        alpha = self.start_transitions + emissions[:, 0, :]  # (B,C)

        for t in range(1, T):
            emit_t = emissions[:, t, :]  # (B,C)
            mask_t = mask[:, t].unsqueeze(1)  # (B,1)

            # alpha: (B,C_prev)
            # transitions: (C_prev,C)
            # 我们要对所有 prev_tag 求 log-sum-exp：
            # score_ij = alpha_i(prev) + transitions[prev, curr]
            # => (B,C_prev,C)
            alpha_expanded = alpha.unsqueeze(2)                    # (B,C,1)
            trans_expanded = self.transitions.unsqueeze(0)         # (1,C,C)
            scores = alpha_expanded + trans_expanded               # (B,C,C)

            # 对 prev_tag 维度做 log-sum-exp：得到 (B,C)
            new_alpha = torch.logsumexp(scores, dim=1) + emit_t    # (B,C)

            # 对 pad 位置：不更新（保持上一步的 alpha）
            alpha = torch.where(mask_t, new_alpha, alpha)

        # 最后加上结束转移
        alpha = alpha + self.end_transitions  # (B,C)
        # log Z(x) = log_sum_exp over last tag
        log_Z = torch.logsumexp(alpha, dim=1)  # (B,)
        return log_Z

    # -----------------------------
    # Step 3: Viterbi 解码（预测最优标签序列）
    # -----------------------------
    def decode(self, emissions, mask):
        """
        Viterbi 算法，返回每个样本的最优标签序列（list of list[int]）

        emissions: (B,T,num_tags)
        mask:      (B,T) bool
        """
        B, T, C = emissions.shape

        # 初始化
        score = self.start_transitions + emissions[:, 0, :]  # (B,C)
        history = []  # 每一步的回溯指针

        for t in range(1, T):
            emit_t = emissions[:, t, :]      # (B,C)
            mask_t = mask[:, t].unsqueeze(1) # (B,1)

            # 对所有前一标签 prev，计算：
            # score_prev(prev) + transitions[prev, curr]
            score_expanded = score.unsqueeze(2)               # (B,C,1)
            trans_expanded = self.transitions.unsqueeze(0)    # (1,C,C)
            scores = score_expanded + trans_expanded          # (B,C,C)

            best_score, best_path = scores.max(dim=1)         # (B,C)
            # 加上本时间步的 emission
            best_score = best_score + emit_t                  # (B,C)

            # 对 mask=0 的位置，不更新 score
            score = torch.where(mask_t, best_score, score)

            history.append(best_path)                         # list of (B,C)

        # 最后一步加上 end_transitions
        score = score + self.end_transitions  # (B,C)
        best_last_score, best_last_tag = score.max(dim=1)  # (B,)

        # 回溯
        best_paths = []

        for b in range(B):
            seq_len = mask[b].long().sum().item()
            last_tag = best_last_tag[b].item()
            path = [last_tag]

            # history 长度 = T-1，对应 t=1..T-1
            for idx in range(seq_len - 1 - 1, -1, -1):
                best_path_b = history[idx][b]  # (C,)
                last_tag = best_path_b[last_tag].item()
                path.append(last_tag)

            path.reverse()
            best_paths.append(path)

        return best_paths
    

# ============================================================
# 手写 cross-entropy（和之前 RNN 那套兼容）
# ============================================================
def cross_entropy_logits(logits, targets):
    """
    logits: (B,C) 或 (B,T,C)/(T,B,C)
    targets: 同时间维的 int64 标签
    只对最后一维做 softmax + CE。
    """
    if logits.dim() == 2:
        # (B,C)
        log_probs = logits - logits.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits.size(0)), targets].mean()
        return loss
    else:
        # 展平时间维，例如 (B,T,C) & (B,T)
        num_classes = logits.size(-1)
        logits_flat = logits.reshape(-1, num_classes)
        targets_flat = targets.reshape(-1)
        log_probs = logits_flat - logits_flat.logsumexp(dim=-1, keepdim=True)
        loss = -log_probs[torch.arange(logits_flat.size(0)), targets_flat].mean()
        return loss