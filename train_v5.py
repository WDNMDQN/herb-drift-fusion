import os

for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "2"
import numpy as np, pandas as pd, json, csv, lightgbm as lgb
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from pathlib import Path


def read(k):
    return pd.read_csv("data/" + k + ".csv")


users = read("user_features")
test = read("test")
pairs = read("train_interactions")
tr = np.unique(pairs.user_id)
te = test.user_id.to_numpy()
assert np.array_equal(users.user_id, np.arange(len(users)))
assert users.symptom_ids.iloc[te].tolist() == test.symptom_ids.tolist()
S = users.symptom_ids.map(json.loads).tolist()
X = np.zeros((len(S), 390), "f")
for i, s in enumerate(S):
    X[i, s] = 1
Y = np.zeros((len(S), 805), "f")
Y[pairs.user_id, pairs.item_id] = 1
L = X.sum(1)
W = 10 / (5 + Y.sum(1))
B = np.load("features/symptom_bge.npz")["vectors"]
H = np.load("features/herb_bge.npz")["vectors"]
sem = B @ H.T
sim = B @ B.T
np.fill_diagonal(sim, 0)
sim = np.maximum(sim - 0.45, 0) ** 4


def div(a, b):
    return a / np.maximum(b, 1e-7)


def build(t, q):
    groups, idx, inv = np.unique(
        users.symptom_ids.iloc[q], return_index=True, return_inverse=True
    )
    u = q[idx]
    x = X[t]
    y = Y[t]
    w = W[t, None]
    z = y * w
    f = z.mean(0)
    p = y.mean(0)
    a = x.T @ z
    b = x.T @ y
    n = x.sum(0)[:, None]
    m = L[t] > 1
    am = x[m].T @ z[m]
    nm = x[m].sum(0)[:, None]
    mean = (a + 10 * f) / (n + 10)
    sm = (am + 25 * mean) / (nm + 25)
    graph = y.T @ z
    np.fill_diagonal(graph, 0)
    graph = normalize(graph, norm="l1")
    co = normalize(x.T @ x - np.diagflat(n), norm="l1")
    near = normalize(sim, norm="l1") @ mean
    ctx = co @ mean
    R = normalize(x)
    Q = normalize(X[u])
    ridge = Q @ np.linalg.solve(R.T @ R + 9 * np.eye(390, dtype="f"), R.T @ (z - f)) + f
    # 余弦核的高次幂强调组合匹配
    k = csr_matrix(Q) @ csr_matrix(R).T
    den = np.asarray((k.power(5)).sum(1))
    kn = (k.power(5) @ z + 8 * ridge) / (den + 8)
    matches = pd.Index(groups).get_indexer(users.symptom_ids.iloc[t])
    ii = np.flatnonzero(matches >= 0)
    E = csr_matrix((np.ones(len(ii), "f"), (matches[ii], ii)), shape=(len(u), len(t)))
    ex = E @ z
    cnt = np.asarray(E.sum(1))
    exact = (ex + 12 * kn) / (cnt + 12)
    avg = normalize(X[u], norm="l1")
    A = avg @ mean
    M = avg @ sm
    base = 0.33 * exact + 0.34 * ridge + 0.33 * M
    g = normalize(np.maximum(base, 0), norm="l1") @ graph
    feats = [
        base,
        exact,
        kn,
        ridge,
        A,
        M,
        ex,
        E @ y,
        cnt,
        den,
        g,
        avg @ near,
        avg @ ctx,
        avg @ sem,
        avg @ n,
        avg @ nm,
        avg @ a,
        avg @ b,
        avg @ am,
        avg @ div(a, n),
        avg @ div(b, n),
        avg @ div(am, nm),
        avg @ np.log(mean + 1e-6),
        avg @ np.log(sm + 1e-6),
        L[u, None],
        f[None, :],
        p[None, :],
        div(A, f + 0.001),
        div(M, A + 0.001),
        div(base, g + 0.001),
    ]
    for arr in [mean, sm, sem, n]:
        for fn in [np.max, np.min]:
            feats.append(np.stack([fn(arr[S[i]], axis=0) for i in u]))
    candidates = np.maximum.reduce(
        [base, ridge * 0.82, exact * 0.86, A * 0.85, M * 0.85, g * 0.8]
    )
    ids = np.argpartition(-candidates, 35, axis=1)[:, :35]
    F = np.stack(
        [
            np.take_along_axis(np.broadcast_to(v, base.shape), ids, axis=1)
            for v in feats
        ],
        axis=2,
    )
    return F[inv], ids[inv]


def train(t):
    blocks = (t // 100) % 5
    fs = []
    ys = []
    ws = []
    for i in range(5):
        q = t[blocks == i]
        F, I = build(t[blocks != i], q)
        fs.append(F.reshape(-1, F.shape[-1]))
        ys.append(Y[q[:, None], I].ravel())
        ws.append(np.repeat(W[q], I.shape[1]))
        print("fold", i, flush=True)
    return (
        lgb.LGBMClassifier(
            n_estimators=110,
            num_leaves=15,
            learning_rate=0.065,
            min_child_samples=400,
            reg_lambda=5,
            colsample_bytree=0.75,
            random_state=2026,
            n_jobs=2,
            verbosity=-1,
            force_col_wise=True,
        )
        .fit(np.concatenate(fs), np.concatenate(ys), sample_weight=np.concatenate(ws))
        .booster_
    )


def predict(t, q):
    model = train(t)
    F, I = build(t, q)
    raw = model.predict(F.reshape(-1, F.shape[-1])).reshape(I.shape)
    a = np.zeros_like(Y[q])
    a[np.arange(len(q))[:, None], I] = raw
    return a


splits = [
    (12400, 15400),
    (15400, 18000),
    (18000, 21300),
    (21300, 24500),
    (24500, 27012),
    (27012, 33765),
]
from sklearn.linear_model import LogisticRegression, Ridge


def ratio(x, q):
    l = LogisticRegression(C=1, max_iter=200)
    l.fit(np.vstack([x, q]), np.r_[np.zeros(len(x)), np.ones(len(q))])
    return [l.decision_function(t) + np.log(len(x) / len(q)) for t in (x, q)]


def empirical(x, y, Q, w):
    z = y * (w * 10 / (5 + y.sum(1)))[:, None]
    R = normalize(x)
    P = normalize(Q)
    f = z.sum(0) / w.sum()
    ridge = (
        P
        @ np.linalg.solve(
            R.T @ (R * w[:, None]) + 10 * np.eye(x.shape[1], dtype="f"),
            R.T @ (z - w[:, None] * f),
        )
        + f
    )
    K = (csr_matrix(P) @ csr_matrix(R).T).power(5)
    kn = (K @ z + 12 * ridge) / ((K @ w)[:, None] + 12)
    return np.maximum(0.4 * ridge + 0.6 * kn, 0)


def profile(x, y, Q):
    p, r = ratio(x, Q)
    f = y.mean(0)
    # 药材对症状分布漂移的响应程度
    y0 = normalize(y)
    a = Ridge(alpha=14).fit(y0, np.clip(p, -1, 1.5)).coef_
    d = (a - a @ f / f.sum()) / (a @ a / len(a)) ** 0.5
    return p, r, d


def extra(x, y, q, p):
    n = len(y)
    f = y.mean(0)
    z = normalize(y)

    # 二阶段：在药材空间估计与目标分布的接近程度，按记录重加权
    def grade(v):
        return (v - v.mean()) / max(v.std(), 1e-7)

    def fit(target, reg=25):
        model = Ridge(alpha=reg).fit(z, target)
        return grade(model.predict(z)), model.coef_

    signal, coef = fit(np.clip(p, -1.2, 1.4))
    strong, coef2 = fit(np.maximum(p - 0.5, 0))
    # 高频处方抑制，按连续区间估计药材在该处的异常聚集
    peaks = np.zeros_like(y)
    for k in [20, 100, 300]:
        for offset in [0, k // 2]:
            ix = (np.arange(n) + offset) // k
            T = csr_matrix((np.ones(n, "f"), (ix, np.arange(n))))
            counts = T @ y
            den = T @ np.ones(n, "f")
            excess = (counts - den[:, None] * f - 1) / (den[:, None] + 15)
            peaks = np.maximum(peaks, excess[ix])
    aberr = peaks * y
    w = np.exp(-3 * aberr.max(1))
    _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    scores = []
    for v in [strong, 0.65 * signal + 0.5 * strong]:
        a = w * np.exp(np.clip(v, -2.5, 2.5))
        a = (a / a.mean()).astype("f")
        M = empirical(x, y, q[idx], a)
        scores.append(M[inv])
    # 让聚集药材只在其自身处方的分数上降权
    P = normalize(q[idx])
    R = normalize(x)
    k = csr_matrix(P) @ csr_matrix(R).T
    weight = k.power(2)
    npred = weight @ (aberr * 3)
    dpred = weight @ y + 4
    pen = (npred / dpred)[inv]
    return scores, pen


def domain():
    p, _ = ratio(X[tr], X[te])
    # 只用输入特征选择更像测试集的记录。连续100人一组，取组号模3为1的候选
    select = (p > 0.45) & ((tr // 100) % 3 == 1)
    return tr[~select], tr[select]


def calculate(t, q, R):
    x, y, Q = X[t], Y[t], X[q]
    p, r, d = profile(x, y, Q)
    _, idx, inv = np.unique(
        users.symptom_ids.iloc[q], return_index=True, return_inverse=True
    )
    A = empirical(x, y, Q[idx], np.ones(len(x), "f"))
    f = y.mean(0)
    n = len(t) // 60
    peak = y[: n * 60].reshape(n, 60, -1).mean(1).max(0)
    bi = np.maximum(peak - f - 0.09, 0) * np.sqrt(1000 / (y.sum(0) + 100))
    G = 0.68 * R + 0.32 * A[inv]
    ids = np.argpartition(-G, 32, axis=1)[:, :32]

    def take(m):
        return np.take_along_axis(m, ids, axis=1)

    sc, pen = extra(x, y, Q, p)
    return dict(
        G=take(G),
        R=take(R),
        ids=ids,
        r=r,
        d=d,
        bi=bi,
        pen=take(pen),
        M=take(sc[1]),
        T=take(sc[0]),
    )


def scores(G, R, ids, r, d, bi, pen, M, T):
    # 高度偏移的症状上缩小校正，减少少量样本的影响
    adjust = np.exp(0.045 * d[ids] - 0.15 * bi[ids] - 0.5 * pen)
    adapted = (0.82 * G + 0.09 * (M + T)) * adjust
    backoff = np.clip((r[:, None] - 1.2) / 0.5, 0, 1)
    return adapted * (1 - backoff) + R * backoff


def top(I, G):
    return np.take_along_axis(I, np.argsort(-G, axis=1, kind="stable")[:, :5], axis=1)


from scipy.special import expit


def concepts(sn, hn):
    cats = [
        s.split("|")
        for s in Path("concepts.txt").read_text(encoding="utf8").splitlines()
    ]
    C = np.stack([np.isin(sn, sx.split()) for _, sx, _ in cats], axis=1).astype("f")
    H = np.stack([np.isin(hn, herb.split()) for _, _, herb in cats]).astype("f")
    return C, H


def flags(hn, sn):
    def tag(v, words):
        return np.isin(v, words.split()).astype("f")

    classic = tag(
        hn,
        "麦门冬 天门冬 附子 川乌 草乌 犀角 羚羊角 虎骨 升麻 巴豆 芍药 乌头 牵牛 罂粟壳 乌药 皂荚 轻粉 斑蝥 干漆 胡黄连 蛇蜕 木通 猪牙皂 夜明砂 细辛 芜荑 贯众 龙齿 滑石 槟榔 使君子 芫花",
    )
    standard = tag(
        hn,
        "党参 黄芪 丹参 三七 麦冬 熟地黄 枸杞子 金银花 何首乌 山楂 冰片 牛黄 薄荷 桔梗 白芍 川芎 陈皮 连翘 益母草 玄参 五味子 甘草 当归 茯苓 山药 川贝母",
    )
    archaic = tag(
        sn,
        "慢惊 头冷 口噤 急惊 痫 赤白带 壮热 目昏 发黄 潮热 胎漏 腹冷 项强 难产 口噤 恶风 角弓反张 手足厥冷 产后血崩 烦躁 神昏 四肢拘急 小便不通 大便溏 小便不利 无名肿毒 瘰疬 寒热往来 臁疮 脱肛",
    )
    newer = tag(
        sn,
        "心悸 胸闷 头晕 牙龈肿痛 胃痛 头昏 多梦 健忘 胸痛 月经过多 痴呆 腹泻 皮肤瘙痒 疲乏 小儿厌食 食欲不振 肥胖 四肢麻木 关节疼痛 脱发 须发早白 低热 闭经 不射精 带状疱疹 声音嘶哑 牙痛 骨痛 便血 气喘 头痛 鼻塞 咳嗽 咳痰",
    )
    return standard, classic, newer, archaic


def prep(x, y, q, sn, hn):
    c, h = concepts(sn, hn)
    st, cl, ne, ar = flags(hn, sn)
    # 同一类别的药材按在语义标注中的中心性（先后次序）加权
    cats = [
        s.split("|")
        for s in Path("concepts.txt").read_text(encoding="utf8").splitlines()
    ]
    for k, (_, sx, herbs) in enumerate(cats):
        for j, name in enumerate(herbs.split()):
            h[k, hn == name] *= (1 + j / 5) ** (-0.82)
        for j, name in enumerate(sx.split()):
            c[sn == name, k] *= (1 + j / 4) ** (-1.0)
    p = q @ c
    p = p**1.5
    f = y.mean(0)
    sem = p @ h
    g = sem * (f + 0.03) ** 0.18 * np.exp(st * 0.28 - cl * 0.28)
    g = g / np.maximum(0.0001, g.sum(1, keepdims=True)) * 5.8
    style = (q @ (ne - 0.95 * ar)) / np.sqrt(q.sum(1))
    return g, style


sn = read("symptoms").symptom_name.to_numpy()
hn = read("items").herb_name.to_numpy()


def expert(x, y, q):
    st, cl, ne, ar = flags(hn, sn)
    # 借助药名与症状词的风格标注，在已有病例中学习倾向
    y0 = normalize(y)
    shift = normalize(x) @ (ne - ar)
    target = normalize(y) @ (st - 1.5 * cl)
    # 从训练处方的药材组合拟合症状用词风格
    p = Ridge(alpha=30).fit(y0, shift).predict(y0)
    z = Ridge(alpha=25).fit(y0, np.maximum(0, shift)).predict(y0)

    def zn(v):
        return (v - v.mean()) / v.std()

    score = 0.4 * zn(p) + 0.15 * zn(z) + 0.85 * zn(target)
    _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    w = np.exp(np.clip(1.25 * score, -3, 3))
    return empirical(x, y, q[idx], (w / w.mean()).astype("f"))[inv]


def geometry(raw):
    a, per, cc, holes, tips, b = raw.T
    return 0.38 * (tips - cc + holes) + 0.62 * (per * 0.016 - 10)


def save(I, name):
    path = Path(name)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "item_ids"])
        for u, items in zip(te, I):
            w.writerow([int(u), json.dumps(items.tolist(), separators=(",", ":"))])
    df = pd.read_csv(path)
    assert (
        list(df) == ["user_id", "item_ids"]
        and df.user_id.equals(test.user_id)
        and df.user_id.is_unique
    )
    valid = set(read("items").item_id)
    for line in df.item_ids:
        seq = json.loads(line)
        assert len(seq) == len(set(seq)) == 5 and all(
            type(j) == int and j in valid for j in seq
        )
    print("verified", len(df))


def semantic(q):
    lines = [
        l.split("|") for l in Path("topics.txt").read_text(encoding="utf8").splitlines()
    ]

    def cols(names, field):
        return np.stack(
            [np.isin(names, l[field].split()) for l in lines], axis=1
        ).astype("f")

    primary, aux = cols(sn, 1), cols(sn, 2)
    matched = q @ primary
    weight = (matched + 0.46 * (q @ aux)) ** 2.35 * (0.28 + 0.72 * (matched > 0))
    profile = cols(hn, 3) + 0.56 * cols(hn, 4) + 0.25 * cols(hn, 5)
    pred = normalize(weight, norm="l1") @ normalize(profile.T, norm="l1")
    conf = np.minimum(1, (matched + 0.46 * (q @ aux)).max(1) / q.sum(1) ** 0.35)
    return 6.15 * pred, conf


def estimate(t, q, rate, style):
    counts = X[t].sum(0)
    cnt = X[q].sum(0)
    us = X[q]
    # 低频症状向总体频率收缩
    logratio = np.log((cnt + 4) / (counts * len(q) / len(t) + 4))
    signal = (us @ logratio) / np.sqrt(us.sum(1))
    shift = 0.58 * rate + 0.42 * signal
    return expit(2.6 * shift + 1.15 * style - 2.32)


def arrays(t, q, D, g, style, sty, v4):
    prior, conf = semantic(X[q])
    ids = D["ids"]
    semids = np.argpartition(-prior, 18, axis=1)[:, :18]
    extract = lambda x: np.take_along_axis(x, semids, axis=1)
    outside = 0.45 * extract(g) + 0.55 * extract(sty)
    dupe = (semids[:, :, None] == ids[:, None, :]).any(2)
    outside[dupe] = -50
    pool = np.hstack([ids, semids])
    outside = np.minimum(outside, 0.04)
    base = np.hstack([v4, outside])
    score = np.take_along_axis(prior, pool, axis=1)
    score[:, 32:][dupe] = -50
    mix = estimate(t, q, D["r"], style) * conf
    return pool, base, score, mix[:, None]


def stress():
    # 用密度比抽取更接近测试集症状分布的训练记录
    p, _ = ratio(X[tr], X[te])
    rng = np.random.default_rng(2026)
    prob = np.exp(np.clip(1.55 * p, -2, 3.5))
    q = np.sort(rng.choice(tr, size=len(te), replace=False, p=prob / prob.sum()))
    return np.setdiff1d(tr, q), q


def local_shift(t, q):
    # 单症状和共现症状的异常增长分别估计
    x = X[t]
    v = X[q]
    f = x.sum(0)
    g = v.sum(0)
    r = np.log((g + 5) / (f * len(q) / len(t) + 5))
    a = x.T @ x
    b = v.T @ v
    lr = np.log((b + 2) / (a * len(q) / len(t) + 2))
    net = np.maximum(0, lr - np.maximum(r[:, None], r[None, :]))
    np.fill_diagonal(net, 0)
    net *= b / (b + 5)
    strength = ((v @ net) * v).sum(1) / np.maximum(2, L[q] * (L[q] - 1))
    # 汇总一个症状周围其他症状的条件分布变化
    changed = (b * net).sum(1) / (b.sum(1) + 10)
    deviation = (v @ changed) / L[q]
    joint = 0.5 * strength + 1.5 * deviation
    return np.clip(joint, 0, 1)


def independent(t, q, ids):
    x, y = X[t], Y[t]
    z = y * (10 / (5 + y.sum(1)))[:, None]
    f = z.mean(0)
    mu = (x.T @ z + 8 * f) / (x.sum(0)[:, None] + 8)
    logodds = np.log((mu + 0.002) / (1.01 - mu))
    prior = np.log((f + 0.002) / (1.01 - f))
    cond = expit(normalize(X[q]) @ (logodds - prior) + prior)
    return np.take_along_axis(cond, ids, axis=1)


def features(t, q, D):
    ids = D["ids"]
    v3 = scores(**D)

    def take(g):
        return np.take_along_axis(g, ids, axis=1)

    g, style = prep(X[t], Y[t], X[q], sn, hn)
    sty = expert(X[t], Y[t], X[q])
    n = len(t)
    u = geometry(np.load("geom.npy"))
    geom = expit((u - 3 - n * 0.00032) / 0.8) * np.exp(-2 * D["bi"])
    size = min(1, len(q) / 5000)
    strength = 0.55 * np.clip((n - 15000) / 10000, 0, 1) * size**0.5
    base = v3 * (1 + strength * geom[ids])
    gate = expit(2.35 * D["r"][:, None] + 1.2 * style[:, None] - 2.45)
    z = gate * (0.65 + 0.35 * size)
    v4 = base * (1 - 0.27 * z) + (0.15 * take(g) + 0.12 * take(sty)) * z
    I, G, P, mix = arrays(t, q, D, g, style, sty, v4)
    return I, G, P, mix, independent(t, q, ids), geom[ids], Y[t].mean(0)[ids], D["r"]


def score5(G, P, mix, logistic, glyph, freq, r, reg, sh, fr, title):
    p = (r > 1.2).mean()
    intensity = min(1, len(r) * p * (1 - p) / 650)
    w = reg * (1 - mix) ** 1.5
    calibrated = G[:, :32] * (1 - w) + logistic * (1 + title * glyph) * w
    calibrated = calibrated * ((freq + 0.025) / 0.1) ** (fr * (1 - mix))
    base = G.copy()
    base[:, :32] = calibrated
    unit = mix * (0.04 + sh * intensity) * min(len(r) / 3000, 1)
    return base * (1 - unit) + unit * P


def variant(G, P, mix, logistic, glyph, freq, r, local):
    p = (r > 1.2).mean()
    intensity = min(1, len(r) * p * (1 - p) / 650)
    weight = 0.24 * (1 - mix) ** 1.5
    g = G.copy()
    g[:, :32] = (g[:, :32] * (1 - weight) + weight * logistic * (1 + 0.36 * glyph)) * (
        (freq + 0.025) / 0.1
    ) ** (0.03 * (1 - mix))
    unit = (
        mix
        * (0.045 + 0.6 * intensity * np.clip(local[:, None] * 2, 0, 1))
        * min(len(r) / 3000, 1)
    )
    return g * (1 - unit) + unit * P


def run(t, q):
    D = calculate(t, q, predict(t, q))
    I, *params = features(t, q, D)
    main = score5(*params, 0.28, 0.10, 0.035, 0.28)
    other = variant(*params, local_shift(t, q))
    return [top(I, params[0]), top(I, main), top(I, other)]


def validate():
    cases = [("block", tr[:i], tr[i:j]) for i, j in splits[:-1]]
    cases += [("shift", *domain())]
    cases += [("tail", tr[:i], tr[i:]) for i in [15400, 18000, 21300]]
    cases += [("stress", *stress())]
    rows = []
    for case, t, q in cases:

        def measure(items):
            return float((Y[q[:, None], items].sum(1) * W[q] * 0.2).mean())

        row = [case, len(t), len(q)] + [measure(items) for items in run(t, q)]
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(
        rows, columns=["method", "train_size", "validation_size", "v4", "v5", "v5_pair"]
    ).to_csv("validation.csv", index=False)


if __name__ == "__main__":
    import sys

    if "--validate" in sys.argv:
        validate()
    else:
        _, main, other = run(tr, te)
        save(main, "submission_v5.csv")
        save(other, "submission_v5_pair.csv")
