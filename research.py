"""ห้องทดลองสูตร: เทียบหลายสูตรกับราคาย้อนหลัง 10 ปี (สั่งรันเองใน Actions > research)

เลือกสูตรจากช่วง "ซ้อม" แล้วค่อยวัดกับช่วง "สอบ" 250 วันล่าสุดซึ่งไม่ถูกใช้เลือก
ทุกวันที่วัดผล โมเดลเรียนจากอดีตของวันนั้นเท่านั้น (walk-forward)
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import homework as H
import update as U

warnings.filterwarnings("ignore")
EXAM, STEP, MAXROWS, WARM = 250, 125, 250_000, 750
OUT = ["^GSPC", "^IXIC", "^VIX", "CL=F", "^N225", "^HSI"]


def load():
    import yfinance as yf
    syms = [x["s"] for x in U.read(os.path.join(U.DATA, "list.json"), {"stocks": []})["stocks"] if x["s"] != U.INDEX]
    charts = {}
    for i in range(0, len(syms), 40):
        part = syms[i:i + 40]
        try:
            df = yf.download([U.yahoo(s) for s in part], period="10y", interval="1d", group_by="ticker", auto_adjust=False, actions=False, progress=False, threads=8)
        except Exception as e:
            print("ข้าม", type(e).__name__)
            continue
        for s in part:
            b = U.bars(df, U.yahoo(s), False)
            if s in U.RELISTED:
                b = [x for x in b if x[0] >= U.RELISTED[s]]
            if len(b) > 100:
                charts[s] = b
    w = {}
    df = yf.download(OUT, period="10y", interval="1d", group_by="ticker", auto_adjust=False, progress=False)
    for s in OUT:
        x = df[s]["Close"].dropna()
        w[s] = pd.Series(x.to_numpy(float), [int(d.strftime("%Y%m%d")) for d in x.index])
    return charts, w


def asof(s, days):
    """ค่าล่าสุดที่วันที่ <= days"""
    i = np.searchsorted(s.index.to_numpy(), days, side="right") - 1
    return np.where(i >= 0, s.to_numpy()[np.maximum(i, 0)], np.nan)


def tick(p):
    return np.select([p < 2, p < 5, p < 10, p < 25, p < 100, p < 200, p < 400], [.01, .02, .05, .1, .25, .5, 1.], 2.)


def wide(F, I, W):
    """คืน (ฟีเจอร์ที่รู้ตอนเย็น, ฟีเจอร์ที่รู้เพิ่มตอนเช้าก่อนเปิดตลาด)"""
    c, o, h, l, v = (F[k] for k in "cohlv")
    base = H.features(F, I)
    r1, T, N = I["r1"], *c.shape
    row = lambda a: np.repeat(np.asarray(a, float)[:, None], N, 1)
    liq = I["val"] >= H.MIN_VALUE
    rk = lambda x: x.where(liq).rank(axis=1, pct=True)
    mk = r1.where(liq).mean(axis=1)
    idx = (1 + mk.fillna(0)).cumprod()
    obv = (np.sign(r1) * v).fillna(0).cumsum()
    sd = c.rolling(20).std().replace(0, np.nan)
    nl = liq.sum(axis=1).replace(0, np.nan)
    X = [rk(r1), rk(I["r5"]), rk(I["r20"]), rk(I["vr"]), r1.shift(), r1.shift(2), o / c.shift() - 1, c / o - 1, (h - np.maximum(c, o)) / c,
         (np.minimum(c, o) - l) / c, (c - c.rolling(20).mean()) / sd, tick(c) / c, (r1 == 0).rolling(60).mean(), np.log(I["val"].clip(1e5)),
         (r1 * r1.shift()).rolling(60).mean() / (r1 ** 2).rolling(60).mean(), (obv - obv.shift(10)) / v.rolling(10).sum(), r1.rolling(20).std(),
         row(((c > I["e20"]) & liq).sum(axis=1) / nl), row(idx / idx.ewm(span=50).mean() - 1), row(mk.rolling(20).std()),
         row(idx / idx.shift(20) - 1), row(((r1 > 0) & liq).sum(axis=1) / nl), row([pd.Timestamp(str(d)).dayofweek for d in c.index])]
    d = c.index.to_numpy()
    for s in ("^N225", "^HSI"):      # ปิดก่อนตลาดไทยปิด รู้แล้วตอนเย็น
        X.append(row(asof(W[s], d) / np.r_[np.nan, asof(W[s], d)[:-1]] - 1))
    yday = np.array([int((pd.Timestamp(str(x)) - pd.Timedelta(days=1)).strftime("%Y%m%d")) for x in d])
    nxt = np.r_[yday[1:], [int(pd.Timestamp.now().strftime("%Y%m%d"))]]
    M = []
    for s in ("^GSPC", "^IXIC", "^VIX", "CL=F"):
        a, b = asof(W[s], yday), asof(W[s], nxt)
        X.append(row(a / np.r_[np.nan, a[:-1]] - 1))      # คืนก่อนหน้า รู้แล้ว
        M.append(row(b / a - 1))                          # คืนนี้ รู้ตอนเช้าเท่านั้น
    st = lambda L: np.stack([np.asarray(x, np.float32) for x in L], -1)
    return np.concatenate([base.astype(np.float32), st(X)], -1), st(M)


def forward(X, y, ok, h, model, seed=0):
    """โอกาสเขียวของทุกวันตั้งแต่ WARM โดยเรียนใหม่ทุก STEP วันจากอดีตเท่านั้น"""
    T, N = ok.shape
    P, rng = np.full((T, N), np.nan, np.float32), np.random.default_rng(seed)
    for a in range(WARM, T, STEP):
        tr = ok & np.isfinite(y)
        tr[max(0, a - h):] = False
        tr[:max(0, a - 1250)] = False
        i, j = np.nonzero(tr)
        if len(i) < 5000:
            continue
        if len(i) > MAXROWS:
            k = rng.choice(len(i), MAXROWS, False)
            i, j = i[k], j[k]
        A, t = X[i, j], (y[i, j] > 0)
        te = ok.copy()
        te[:a] = False
        te[a + STEP:] = False
        q = np.nonzero(te)
        if not len(q[0]):
            continue
        if model == "logit":
            P[q] = H.fit(np.nan_to_num(A.astype(float)), t.astype(float))(np.nan_to_num(X[q].astype(float)))
        else:
            m = HistGradientBoostingClassifier(max_iter=160, learning_rate=.04, max_leaf_nodes=15, min_samples_leaf=400, l2_regularization=20, max_bins=127, random_state=seed)
            P[q] = m.fit(A, t).predict_proba(X[q])[:, 1]
    return P


def picks(P, k, gate):
    """เลือก k ตัวบนสุดของวัน gate = เล่นเฉพาะวันที่ความมั่นใจสูงเทียบ 250 วันก่อนหน้า (0.6 = 40% ของวันที่ดีสุด)"""
    out, past = {}, []
    for i in range(len(P)):
        j = np.flatnonzero(np.isfinite(P[i]))
        if len(j) < 30:
            continue
        top = j[np.argsort(-P[i, j])[:k]]
        s = float(P[i, top].mean())
        if gate == 0 or len(past) >= 60 and s >= np.quantile(past[-250:], gate):
            out[i] = top
        past.append(s)
    return out


def score(sel, fwd, ok, lo, hi, oc=None):
    d = [i for i in sel if lo <= i < hi and np.isfinite(fwd[i, sel[i]]).all()]
    if len(d) < 15:
        return None
    hit = np.array([(fwd[i, sel[i]] > 0).mean() for i in d])
    b = np.array([(fwd[i][ok[i] & np.isfinite(fwd[i])] > 0).mean() for i in d])
    r = np.array([fwd[i, sel[i]].mean() for i in d])
    br = np.array([np.nanmean(fwd[i][ok[i]]) for i in d])
    n = sum(1 for i in range(lo, hi) if ok[i].sum() >= 30)
    x = {"hit": hit.mean() * 100, "base": b.mean() * 100, "se": hit.std() / len(d) ** .5 * 100, "ret": r.mean() * 100, "bret": br.mean() * 100, "days": len(d), "cov": len(d) / n * 100}
    if oc is not None:
        x["oc"] = np.mean([np.nanmean(oc[i, sel[i]]) for i in d]) * 100
    return x


def show(name, x):
    if x is None:
        return print(f"{name:<26} -")
    print(f"{name:<26} hit {x['hit']:5.1f} (+-{x['se']:.1f}) base {x['base']:5.1f} ret {x['ret']:+.2f} bret {x['bret']:+.2f} days {x['days']:4d} cov {x['cov']:3.0f}%" + (f" open>close {x['oc']:+.2f}" if "oc" in x else ""))


def main(charts=None, W=None):
    t0 = time.time()
    if charts is None:
        charts, W = load()
    F = H.frames(charts)
    I = H.indicators(F)
    X, M = wide(F, I, W)
    c, T = F["c"], len(F["c"])
    ok = np.isfinite(X[..., :15]).all(-1) & (I["val"] >= H.MIN_VALUE).to_numpy() & (c >= 1).to_numpy()
    cut = T - EXAM
    print(f"stocks {c.shape[1]} days {T} {c.index[0]}-{c.index[-1]} liquid/day {ok.sum(1)[-250:].mean():.0f} practice {WARM}-{cut} exam {cut}-{T} load {time.time() - t0:.0f}s")
    oc = (c.shift(-1) / F["o"].shift(-1) - 1).to_numpy()
    for h, tag in ((1, "DAY"), (5, "WEEK")):
        y = (c.shift(-h) / c - 1).to_numpy()
        XM = np.concatenate([X, M], -1)
        P = {"old": forward(X[..., :15], y, ok, h, "logit"), "logit+": forward(X, y, ok, h, "logit"), "tree": forward(X, y, ok, h, "tree")}
        P["blend"] = (P["logit+"] + P["tree"]) / 2
        if h == 1:
            a, b = forward(XM, y, ok, h, "logit"), forward(XM, y, ok, h, "tree")
            P["morning"] = (a + b) / 2
        print(f"== {tag} practice ({time.time() - t0:.0f}s)")
        res = {}
        for m, p in P.items():
            for k in (10, 5, 3):
                for g in (0, .6, .8):
                    sel = picks(p, k, g)
                    x = score(sel, y, ok, WARM + 60, cut - h, oc if h == 1 else None)
                    res[m, k, g] = (x, sel)
                    show(f"{m} top{k} gate{g}", x)
        print(f"== {tag} EXAM, chosen on practice only")
        ex = lambda key: score(res[key][1], y, ok, cut, T, oc if h == 1 else None)
        show("now: old top10", ex(("old", 10, 0)))
        for label, want in (("every day", lambda k: k[2] == 0 and k[0] != "morning"), ("best 40% days", lambda k: k[2] == .6 and k[0] != "morning"),
                            ("best 20% days", lambda k: k[2] == .8 and k[0] != "morning"), ("morning every day", lambda k: k[0] == "morning" and k[2] == 0),
                            ("morning 40% days", lambda k: k[0] == "morning" and k[2] == .6), ("morning 20% days", lambda k: k[0] == "morning" and k[2] == .8)):
            keys = [k for k in res if want(k) and res[k][0]]
            if keys:
                b = max(keys, key=lambda k: res[k][0]["hit"] - res[k][0]["se"])
                show(f"{label}: {b[0]} {b[1]}", ex(b))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import contextlib
    import io
    sys.stdout.reconfigure(encoding="utf-8")
    log = io.StringIO()

    class Tee:
        def write(self, x):
            sys.__stdout__.write(x)
            log.write(x)

        def flush(self):
            sys.__stdout__.flush()

    with contextlib.redirect_stdout(Tee()):
        main()
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write("```\n" + log.getvalue() + "```\n")
