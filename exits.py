"""ทดลองจุดขาย: ซื้อราคาเปิดวันถัดไป ตั้งเป้ากำไร จุดตัดขาดทุน และจำนวนวันถือ แล้วดูว่าอัตราชนะสูงๆ เหลือกำไรจริงไหม

ชนะ = กำไรหลังหักค่าคอมไปกลับ 0.3% ถ้าวันเดียวแตะทั้งเป้าและจุดตัด นับว่าโดนตัดก่อน เลือกวิธีจากช่วงซ้อม แล้ววัดกับช่วงสอบ
"""
import time

import numpy as np

import brain as B

COST = .003


def outcome(F, tp, sl, n):
    """กำไรสุทธิของการซื้อราคาเปิดวันถัดไปของทุกหุ้นทุกวัน"""
    o, h, l, c = (F[k].to_numpy(np.float64) for k in "ohlc")
    c = F["c"].ffill().to_numpy(np.float64)
    T, N = c.shape
    up = lambda a, k: np.concatenate([a[k:], np.full((k, N), np.nan)])
    e = up(o, 1)
    t = B.tick(np.nan_to_num(e, nan=1.))
    goal = np.ceil(np.round(e * (1 + tp) / t, 6)) * t      # ราคาขายต้องลงช่องราคาจริง
    stop = np.floor(np.round(e * (1 - sl) / t, 6)) * t if sl else np.zeros_like(e)
    out = np.full((T, N), np.nan)
    live = np.isfinite(e)
    for k in range(1, n + 1):
        O, Hi, Lo = up(o, k), up(h, k), up(l, k)
        for hit, px in ((O <= stop, O), (O >= goal, O), (Lo <= stop, stop), (Hi >= goal, goal)):
            x = live & hit & (k > 1 if px is O else True)
            out[x] = px[x] / e[x] - 1
            live &= ~x
    last = up(c, n)
    x = live & np.isfinite(last)
    out[x] = last[x] / e[x] - 1
    out[T - n:] = np.nan
    return out - COST


def stat(sel, y, lo, hi, month):
    d = [i for i in sel if lo <= i < hi and np.isfinite(y[i, sel[i]]).any()]
    if len(d) < 30:
        return None
    v = [y[i, sel[i]][np.isfinite(y[i, sel[i]])] for i in d]
    a = np.concatenate(v)
    m = {}
    for i, x in zip(d, v):
        m.setdefault(month[i], []).append(x.mean())
    q = np.array([np.mean(x) for x in m.values()])
    loss = a[a <= 0]
    return {"win": (a > 0).mean() * 100, "net": a.mean() * 100, "t": q.mean() / (q.std(ddof=1) / len(q) ** .5) if len(q) > 2 else 0,
            "gain": a[a > 0].mean() * 100 if (a > 0).any() else 0, "loss": loss.mean() * 100 if len(loss) else 0, "p1": np.quantile(a, .01) * 100, "n": len(a), "days": len(d), "bad": (q < 0).mean() * 100}


def line(name, s):
    if s is None:
        return print(f"{name:<40} -")
    print(f"{name:<40} win {s['win']:5.1f} net {s['net']:+.2f} t {s['t']:+.1f} avgwin {s['gain']:+.1f} avgloss {s['loss']:+.1f} worst1% {s['p1']:+.0f} trades {s['n']} days {s['days']} losing months {s['bad']:.0f}%")


def main(D=None):
    t0 = time.time()
    if D is None:
        D = B.setup(*B.load())
    F, X, ok = D["F"], D["X"], D["ok"]
    c, T = F["c"], len(F["c"])
    cut, month = T - B.EXAM, [int(d) // 100 for d in c.index]
    ok = ok & np.isfinite(c.to_numpy())
    P = {}
    for h in (1, 5, 20):
        P[f"m{h}"] = B.forward(X, (c.shift(-h) / c - 1).to_numpy(), ok, h, "tree")
    Y = {}
    for n in (5, 10, 20):
        for tp in (.01, .02, .03, .05):
            for sl in (0, .03, .05, .10):
                Y[tp, sl, n] = outcome(F, tp, sl, n)
    for key in ((.01, 0, 10), (.02, 0, 20), (.02, .10, 10), (.03, .10, 20)):      # โมเดลที่เรียนเพื่อวิธีขายนั้นโดยตรง
        P["w%g/%g/%d" % (key[0] * 100, key[1] * 100, key[2])] = B.forward(X, Y[key], ok, key[2] + 1, "tree")
    print(f"days {T} exam from {c.index[cut]} trained {time.time() - t0:.0f}s")
    every = {i: np.flatnonzero(ok[i]) for i in range(B.WARM + 60, T) if ok[i].sum() > 30}
    S = {(m, k, g): B.picks(p, k, g) for m, p in P.items() for k in (3, 5, 10) for g in (0, .6, .8)}
    name = lambda y, s: "TP%g SL%s hold%d | %s" % (y[0] * 100, "%g" % (y[1] * 100) if y[1] else "none", y[2], "all stocks" if s is None else f"{s[0]} top{s[1]} gate{s[2]}")
    print("== practice, all liquid stocks, no model")
    for y in Y:
        line(name(y, None), stat(every, Y[y], B.WARM + 60, cut - y[2] - 1, month))
    R = [(y, s, r) for y in Y for s, z in S.items() if (r := stat(z, Y[y], B.WARM + 60, cut - y[2] - 1, month))]
    ex = lambda y, s: stat(every if s is None else S[s], Y[y], cut, T, month)
    hi = [r for r in R if r[2]["win"] >= 80]
    print(f"== {len(R)} strategies tried, practice win>=80: {len(hi)}, of those net>0: {sum(r[2]['net'] > 0 for r in hi)}, net>0 and t>2: {sum(r[2]['net'] > 0 and r[2]['t'] > 2 for r in hi)}")
    keep = [ex(y, s) for y, s, r in hi]
    keep = [(r, e) for r, e in zip(hi, keep) if e]
    good = [(r, e) for r, e in keep if r[2]["net"] > 0]
    print(f"   exam: of {len(keep)} still win>=80: {sum(e['win'] >= 80 for _, e in keep)}; of {len(good)} profitable in practice, still win>=80 and net>0: {sum(e['win'] >= 80 and e['net'] > 0 for _, e in good)}, exam mean net {np.mean([e['net'] for _, e in good]) if good else 0:+.2f}")
    for title, pool, key in (("highest win", R, lambda r: r[2]["win"]), ("win>=80, best t", hi, lambda r: r[2]["t"]), ("win>=80, best net", hi, lambda r: r[2]["net"]),
                             ("win>=70, best t", [r for r in R if r[2]["win"] >= 70], lambda r: r[2]["t"]), ("any win, best t", R, lambda r: r[2]["t"])):
        print("==", title)
        for y, s, r in sorted(pool, key=key, reverse=True)[:4]:
            line("P " + name(y, s), r)
            line("E " + name(y, s), ex(y, s))
            line("E " + name(y, None), ex(y, None))
    print(f"done {time.time() - t0:.0f}s")
