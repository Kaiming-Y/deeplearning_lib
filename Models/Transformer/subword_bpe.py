# subword_bpe.py
from collections import Counter, defaultdict


class BPETokenizer:
    """
    非常简化版 Byte Pair Encoding (BPE) 子词分词器。

    用法：
      bpe = BPETokenizer()
      bpe.train(corpus, vocab_size=1000)
      ids = bpe.encode("lower newest")
      text = bpe.decode(ids)
    """

    def __init__(self, unk_token="<unk>", end_token="</w>"):
        self.merges = []          # 合并规则列表 [("l", "o"), ("lo","w</w>"), ...]
        self.vocab = {}           # token -> id
        self.inv_vocab = {}       # id -> token
        self.unk_token = unk_token
        self.end_token = end_token
        self.trained = False

    # -------------------------------
    # 训练：从语料学习 merge 规则
    # -------------------------------
    def train(self, corpus, vocab_size=1000, min_freq=2):
        """
        corpus: list[str] 或 单个长字符串
        vocab_size: 最终子词表大小上限（粗略）
        """
        if isinstance(corpus, str):
            corpus = corpus.splitlines()

        # 1) 把每个单词拆成字符 + </w>
        #    统计 word -> freq
        word_freq = Counter()
        for line in corpus:
            for word in line.strip().split():
                # e.g. "low" -> "l o w</w>"
                chars = list(word)
                chars[-1] = chars[-1] + self.end_token
                word_freq[" ".join(chars)] += 1

        # 2) 循环合并 pair，直到 vocab_size 或再也没有高频 pair
        while True:
            # 统计所有 pair 的频率
            pairs = self._get_pair_stats(word_freq)
            if not pairs:
                break
            # 取频率最高的 pair
            best_pair, best_freq = max(pairs.items(), key=lambda x: x[1])
            if best_freq < min_freq:
                break

            self.merges.append(best_pair)
            # 在所有词中，把 best_pair 合并成一个 token
            word_freq = self._merge_vocab(best_pair, word_freq)

            # 简单控制：如果当前 token 种类数 >= vocab_size，停止
            all_tokens = set()
            for w in word_freq:
                all_tokens.update(w.split(" "))
            if len(all_tokens) >= vocab_size:
                break

        # 建立 vocab（所有出现过的子词）
        all_tokens = {self.unk_token}
        for w in word_freq:
            all_tokens.update(w.split(" "))
        self.vocab = {tok: i for i, tok in enumerate(sorted(all_tokens))}
        self.inv_vocab = {i: tok for tok, i in self.vocab.items()}
        self.trained = True

    def _get_pair_stats(self, word_freq):
        """
        统计所有相邻 pair 的频率。
        word_freq: dict[str, int], key 是 "l o w</w>" 形式
        """
        pairs = Counter()
        for word, freq in word_freq.items():
            symbols = word.split(" ")
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pairs[pair] += freq
        return pairs

    def _merge_vocab(self, pair, word_freq):
        """
        在所有 word 里，把 pair 合并为单个 token。
        pair: (a, b)
        word_freq: dict[str,int]
        """
        new_word_freq = {}
        bigram = " ".join(pair)
        replacement = "".join(pair)  # e.g. ("l","o") -> "lo"

        for word, freq in word_freq.items():
            # 用空格两侧包裹，确保只替换完整 token pair
            new_word = " " + word + " "
            new_word = new_word.replace(" " + bigram + " ", " " + replacement + " ")
            new_word = new_word.strip()
            new_word_freq[new_word] = freq

        return new_word_freq

    # -------------------------------
    # 编码 / 解码
    # -------------------------------
    def encode_word(self, word):
        """
        对单个 word 做 BPE 编码，返回子词列表。
        """
        if not self.trained:
            raise RuntimeError("BPE not trained yet.")

        # 初始：字符级分解 + </w>
        chars = list(word)
        chars[-1] = chars[-1] + self.end_token
        symbols = chars

        # 按训练时的 merge 顺序依次尝试合并
        for (a, b) in self.merges:
            i = 0
            while i < len(symbols) - 1:
                if symbols[i] == a and symbols[i + 1] == b:
                    symbols[i:i+2] = [a + b]   # 合并
                else:
                    i += 1
        return symbols

    def encode(self, text):
        """
        text: str
        return: List[int] 子词 id 序列
        """
        tokens = []
        for w in text.strip().split():
            subwords = self.encode_word(w)
            for sw in subwords:
                tok_id = self.vocab.get(sw, self.vocab[self.unk_token])
                tokens.append(tok_id)
        return tokens

    def decode(self, ids):
        """
        ids: List[int]
        return: str
        """
        tokens = [self.inv_vocab.get(i, self.unk_token) for i in ids]
        words = []
        cur_word = ""
        for tok in tokens:
            if tok.endswith(self.end_token):
                # 去掉 "</w>"，结束一个词
                cur_word += tok.replace(self.end_token, "")
                words.append(cur_word)
                cur_word = ""
            else:
                cur_word += tok
        if cur_word:
            words.append(cur_word)
        return " ".join(words)