# file: zero_shot_template_text_classify.py
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import random

random.seed(0); np.random.seed(0)

# ----- 1) 准备一个小型三分类文本数据集（不依赖网络） -----
data = [
    # sports
    ("The team won the league with a last-minute goal.", "sports"),
    ("A brilliant striker scored a hat-trick.", "sports"),
    ("The coach changed the formation to 4-3-3.", "sports"),
    ("Fans celebrated the championship after overtime.", "sports"),
    ("The goalkeeper saved two penalties.", "sports"),
    ("A tactical high-press secured the victory.", "sports"),
    ("The club signed a new midfielder.", "sports"),
    ("A derby match ended in a draw.", "sports"),
    ("The defender blocked the shot on the line.", "sports"),
    ("The winger provided three assists.", "sports"),
    # tech
    ("The new chip improves inference latency.", "tech"),
    ("A transformer model reached state-of-the-art.", "tech"),
    ("The smartphone ships with an optimized kernel.", "tech"),
    ("Edge devices accelerate on-device AI.", "tech"),
    ("The framework adds support for quantization.", "tech"),
    ("A data pipeline handles streaming events.", "tech"),
    ("The database introduces vector indexing.", "tech"),
    ("A robotics lab deployed a new controller.", "tech"),
    ("Cloud GPUs reduce training time.", "tech"),
    ("The compiler optimizes matrix multiplications.", "tech"),
    # politics
    ("Parliament passed a comprehensive reform bill.", "politics"),
    ("The minister announced a new policy package.", "politics"),
    ("Voters debated the merits of the proposal.", "politics"),
    ("A bipartisan committee reviewed the budget.", "politics"),
    ("International talks resumed after the summit.", "politics"),
    ("Turnout increased during the local election.", "politics"),
    ("The cabinet reshuffle changed key portfolios.", "politics"),
    ("Observers monitored the polling stations.", "politics"),
    ("Sanctions were lifted following an agreement.", "politics"),
    ("A public consultation gathered citizen feedback.", "politics"),
]
texts, labels = zip(*data)

# 80/20 切分（虽然是“零样本”，测试集仅用于报告分布；预测仍只用模板）
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)

# ----- 2) 类别模板（可改写同义表达试验鲁棒性） -----
label_set = sorted(list(set(labels)))
templates = {
    "sports":   ["This text is about sports.", "It discusses football or matches."],
    "tech":     ["This text is about technology.", "It discusses software, AI, or devices."],
    "politics": ["This text is about politics.", "It discusses policy, government, or elections."],
}
# 将多个模板当成该类的“模板库”，对每类取最大相似度或平均相似度作为得分
use_agg = "max"  # "max" 或 "mean"

# ----- 3) 统一向量化 -----
# 关键点：向量器在（训练+测试+模板）上 fit，避免词表不一致
all_corpus = list(X_train) + list(X_test) + [t for ts in templates.values() for t in ts]
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=1)
V_all = vectorizer.fit_transform(all_corpus)

# 重新切分向量
n_train, n_test = len(X_train), len(X_test)
V_train = V_all[:n_train]
V_test  = V_all[n_train:n_train+n_test]

# 为每类收集模板向量
tmpl_vecs = {}
offset = n_train + n_test
for lab in label_set:
    k = len(templates[lab])
    tmpl_vecs[lab] = V_all[offset:offset+k]
    offset += k

# ----- 4) 预测（零样本：仅靠模板向量） -----
def score_against_templates(x_vec):
    # 返回一个 dict: {label: score}
    scores = {}
    for lab in label_set:
        sims = cosine_similarity(x_vec, tmpl_vecs[lab])  # 1 x k
        if use_agg == "mean":
            s = float(np.mean(sims))
        else:
            s = float(np.max(sims))
        scores[lab] = s
    return scores

y_pred = []
for i in range(n_test):
    sc = score_against_templates(V_test[i])
    pred = max(sc.items(), key=lambda kv: kv[1])[0]
    y_pred.append(pred)

print("Template-based Zero-shot Classification")
print(classification_report(y_test, y_pred, digits=4, zero_division=0))