"""E026 的線性成員 LIN：隊友 V7 的特徵和分類器，換成我們的 5 折；同時比較三種外部資料篩選。
用法：python linear_cv.py <專案資料夾> <輸出資料夾>
M  隊友的篩選（只排除裁定後 proxy）
MT 隊友的篩選 ＋ 我們的主題門檻 0.2346（E026 用這個，跑之前決定）
O  我們的篩選（五個旗標全排除）＋ 主題門檻
每類最多 8,000 篇、match_weight（0.1–5）加權、官方訓練折權重 3。holdout 只存不評分。
"""
import sys, time, json, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score
ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SEED, PER_CLASS, OFF_W, TOPIC = 42, 8000, 3.0, 0.2346387636968777
df = pd.read_csv(ROOT / 'name-that-llm/train.csv', keep_default_na=False)
folds = pd.read_csv(ROOT / 'outputs/folds.csv', keep_default_na=False)
assert (folds['id'] == df['id']).all()
fold, y = folds['fold'].to_numpy(), df['model'].to_numpy()
CL = np.unique(y)
cols = ['id', 'text', 'model', 'n_words', 'match_weight', 'gen_served_model', 'flag_kb_proxy', 'flag_kb_proxy_after_ruling',
        'flag_gemini37_routing_risk', 'flag_near_train_prompt', 'flag_train_prompt_regen']
p = pd.read_parquet(ROOT / 'external/ntl_open_pool.parquet', columns=cols)
t = lambda c: p[c].fillna(False).astype(bool)
keep = p['n_words'].between(40, 250)
for c in cols[7:]:
    keep &= ~t(c)
sv = p['gen_served_model'].fillna('').str.lower().str.strip()
unk = sv.isin(['', 'nan', 'none', 'unknown', 'unverified', 'n/a'])
keep &= unk | np.array([m in s for m, s in zip(p['model'].str.lower(), sv)])
p = p[keep].copy()
dig = p['text'].map(lambda s: hashlib.blake2b(re.sub(r'\s+', ' ', s).strip().casefold().encode(), digest_size=16).hexdigest())
p = p[~dig.duplicated()]
v = TfidfVectorizer(analyzer='word', stop_words='english', sublinear_tf=True).fit(df['text'])
Xo, Xp = v.transform(df['text']), v.transform(p['text'])
p['topic'] = np.concatenate([(Xp[i:i + 20000] @ Xo.T).max(1).toarray().ravel() for i in range(0, Xp.shape[0], 20000)])
del Xo, Xp
p['w'] = pd.to_numeric(p['match_weight'], errors='coerce').fillna(1).clip(0.1, 5)
p = p.sample(frac=1, random_state=SEED).reset_index(drop=True)
masks = {'M': np.ones(len(p), bool), 'MT': (p['topic'] < TOPIC).to_numpy(), 'O': ((p['topic'] < TOPIC) & ~p['flag_kb_proxy'].fillna(False).astype(bool)).to_numpy()}
sel = {}
for k, m in masks.items():
    r = p[m].groupby('model').cumcount()
    sel[k] = r.index[r < PER_CLASS].to_numpy()
    print(k, '篩完', int(m.sum()), '／抽', len(sel[k]), '／每類可用', p[m]['model'].value_counts().to_dict(), flush=True)
use = np.unique(np.concatenate(list(sel.values())))
pos = {k: np.searchsorted(use, s) for k, s in sel.items()}
q = p.iloc[use].reset_index(drop=True)
q[['id', 'model', 'w', 'topic']].assign(**{k: np.isin(np.arange(len(q)), pos[k]) for k in pos}).to_parquet(OUT / 'lin_sample.parquet')
H = dict(lowercase=False, alternate_sign=False, norm=None, dtype=np.float32)
CV = HashingVectorizer(analyzer='char', ngram_range=(2, 5), n_features=2 ** 21, **H)
WV = HashingVectorizer(analyzer='word', ngram_range=(1, 2), n_features=2 ** 20, token_pattern=r"(?u)\b\w+\b|[^\w\s]", **H)
def feat(tx):
    out = []
    for vec in (CV, WV):
        M = vec.transform(tx); M.data = np.log1p(M.data)
        n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
        out.append(sp.diags((1 / np.maximum(n, 1e-9)).astype(np.float32)) @ M)
    return sp.hstack(out, format='csr', dtype=np.float32)
def featurize(tx, c=4000):
    tx = list(tx)
    return sp.vstack(Parallel(4)(delayed(feat)(tx[i:i + c]) for i in range(0, len(tx), c)), format='csr')
t0 = time.time()
Fp, Fo = featurize(q['text']), featurize(df['text'])
print('特徵', Fp.shape, Fp.nnz, round(time.time() - t0), '秒', flush=True)
def bw(l, w):
    w = w / pd.Series(w).groupby(l).transform('sum').to_numpy()
    return w / w.mean()
res = {}
for k in ['MT', 'M', 'O']:
    oof = np.full((len(df), 18), np.nan); ho = np.zeros((5, (fold == -1).sum(), 18)); s = pos[k]
    for f in range(5):
        tr, va = np.where((fold >= 0) & (fold != f))[0], np.where(fold == f)[0]
        l = np.concatenate([q['model'].to_numpy()[s], y[tr]])
        w = bw(l, np.concatenate([q['w'].to_numpy()[s], np.full(len(tr), OFF_W)]))
        c = SGDClassifier(loss='log_loss', alpha=1e-6, max_iter=5, tol=None, average=True, n_jobs=4, random_state=SEED + f)
        c.fit(sp.vstack([Fp[s], Fo[tr]], format='csr'), l, sample_weight=w)
        assert (c.classes_ == CL).all()
        g = lambda i: np.log(np.clip(c.predict_proba(Fo[i]), 1e-12, 1))
        oof[va], ho[f] = g(va), g(np.where(fold == -1)[0])
        res[f'{k}{f}'] = balanced_accuracy_score(y[va], CL[oof[va].argmax(1)])
        print(k, f, round(res[f'{k}{f}'], 4), round(time.time() - t0), '秒', flush=True)
    b = [res[f'{k}{f}'] for f in range(5)]; print(k, '平均', np.mean(b).round(4), '±', np.std(b).round(4), flush=True)
    np.save(OUT / f'lin_{k}_oof.npy', oof); np.save(OUT / f'lin_{k}_holdout.npy', ho)
json.dump(res, open(OUT / 'lin_scores.json', 'w'), indent=1)
