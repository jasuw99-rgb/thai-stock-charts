"""การบ้าน: ให้เกรดหุ้นทุกตัว คัดหุ้นเด่นรายธีม และหุ้นที่มีโอกาสเขียวในวันหรือสัปดาห์ถัดไป

"โอกาสเขียว" มาจาก logistic regression ที่เรียนจากราคาย้อนหลังราว 3 ปี แล้ววัดผลกับ 120 วันล่าสุดที่ไม่ได้ใช้เรียน
ตัวเลขความแม่นแสดงบนหน้าเว็บทุกครั้ง รวมถึงผลจริงของการบ้านรอบก่อนๆ
ส่วนนี้ใช้แค่ราคาและวอลุ่ม
เกรดใช้หลักการลงทุน: คุณภาพกิจการ การเติบโต มูลค่า ฐานะการเงิน ปันผล และเทรนด์ราคา
"""
import datetime as dt

import numpy as np
import pandas as pd

TEST, PICKS = 120, 10
MIN_VALUE = 20e6     # มูลค่าซื้อขายเฉลี่ยต่อวันขั้นต่ำ (บาท) ของหุ้นที่คัด
THEMES = {
    "AI และดาต้าเซ็นเตอร์": "DELTA HANA CCET ADVANC GULF WHA AMATA INSET ITEL SYNEX",
    "อิเล็กทรอนิกส์": "DELTA HANA KCE CCET SVI SMT",
    "ธนาคาร": "KBANK SCB BBL KTB TTB TISCO KKP BAY TCAP CREDIT",
    "ไฟแนนซ์และประกัน": "KTC MTC SAWAD TIDLOR JMT BAM AEONTS THANI TLI BLA",
    "น้ำมันและก๊าซ": "PTT PTTEP TOP BCP OR SPRC IRPC BANPU PTG",
    "ไฟฟ้าและพลังงานสะอาด": "GULF GPSC BGRIM RATCH EGCO EA GUNKUL BCPG CKP BPP WHAUP TPIPP",
    "ท่องเที่ยว": "AOT MINT CENTEL ERW AAV BA SPA AWC SHR",
    "โรงพยาบาล": "BDMS BH BCH CHG PR9 RAM VIBHA THG EKH",
    "ค้าปลีก": "CPALL CPAXT CRC HMPRO GLOBAL DOHOME COM7 BJC MOSHI",
    "อาหารและเครื่องดื่ม": "CPF TU ITC GFPT BTG TFG AAI CBG OSP ICHI SAPPE",
    "นิคมอุตสาหกรรม": "WHA AMATA ROJNA PIN",
    "อสังหาริมทรัพย์": "AP SIRI SPALI LH QH ORI SC ASW CPN",
    "รับเหมาและวัสดุก่อสร้าง": "SCC SCCC CK STECON TASCO TOA",
    "ปิโตรเคมีและบรรจุภัณฑ์": "PTTGC IVL SCGP AJ",
    "ขนส่งและเดินเรือ": "BEM BTS PSL TTA RCL WICE SJWD",
    "สื่อสารและสื่อ": "ADVANC TRUE PLANB VGI MAJOR ONEE BEC",
}


def frames(charts):
    """{หุ้น: แท่งรายวัน} -> ตารางวัน x หุ้น ตัดวันหยุดที่ Yahoo เติมแท่งเปล่ามาให้"""
    cols = {k: {} for k in "ohlcv"}
    for s, bars in charts.items():
        a = np.array([b for b in bars if b[5] > 0], float)
        if len(a) < 60:
            continue
        for i, k in enumerate("ohlcv", 1):
            cols[k][s] = pd.Series(a[:, i], a[:, 0].astype(int))
    F = {k: pd.DataFrame(x).sort_index() for k, x in cols.items()}
    big = F["c"].mul(F["v"]).median().nlargest(100).index
    keep = F["v"][big].notna().mean(axis=1) > .5
    return {k: x[keep] for k, x in F.items()}


def indicators(F):
    c, h, l, v = F["c"], F["h"], F["l"], F["v"]
    I, prev = {}, c.shift()
    r1 = c / prev - 1
    up, dn = r1.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean(), (-r1).clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    I["rsi"] = 100 * up / (up + dn).replace(0, np.nan)
    I["e20"], I["e50"] = c.ewm(span=20, min_periods=20).mean(), c.ewm(span=50, min_periods=50).mean()
    I["s200"] = c.rolling(200, min_periods=150).mean()
    I["r1"], I["r5"], I["r20"], I["r60"] = r1, c / c.shift(5) - 1, c / c.shift(20) - 1, c / c.shift(60) - 1
    I["vr"] = v / v.shift().rolling(20, min_periods=10).mean()
    I["clv"] = ((c - l) / (h - l)).where(h > l, .5)
    I["atr"] = (np.maximum(h, prev) - np.minimum(l, prev)).rolling(14, min_periods=10).mean() / c
    I["hi"] = c / h.rolling(250, min_periods=60).max() - 1
    I["upf"] = (r1 > 0).where(r1.notna()).rolling(60, min_periods=40).mean()
    I["uv"] = v.where(r1 > 0, 0).rolling(20).sum() / v.where(r1 != 0, 0).rolling(20).sum()
    I["val"] = (c * v).rolling(20, min_periods=10).mean()
    return I


def features(F, I):
    c, m = F["c"], lambda s: pd.DataFrame(np.repeat(s.to_numpy()[:, None], F["c"].shape[1], 1), F["c"].index, F["c"].columns)
    X = [I["r1"], I["r5"], I["r20"], I["r60"], c / I["e20"] - 1, I["e20"] / I["e50"] - 1, I["rsi"], np.log(I["vr"].clip(.05, 20)),
         I["clv"], I["atr"], I["hi"], I["upf"], m(I["r1"].mean(axis=1)), m(I["r5"].mean(axis=1)), I["r1"].sub(I["r1"].mean(axis=1), axis=0).abs()]
    return np.stack([x.to_numpy(float) for x in X], -1)


def fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    prep = lambda A: np.c_[np.ones(len(A)), np.clip((A - mu) / sd, -4, 4)]
    Z, w = prep(X), np.zeros(X.shape[1] + 1)
    L = np.eye(len(w)) * 50
    L[0, 0] = 0
    for _ in range(12):
        p = 1 / (1 + np.exp(-Z @ w))
        w = w - np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + L, Z.T @ (p - y) + L @ w)
    return lambda A: 1 / (1 + np.exp(-prep(A) @ w))


def predict(F, I, X, h):
    """คืน (โอกาสเขียวของแต่ละตัววันล่าสุด, ผลทดสอบย้อนหลัง) เมื่อถือ h วันทำการ"""
    c = F["c"]
    fwd = (c.shift(-h) / c - 1).to_numpy()
    ok = np.isfinite(X).all(-1) & (I["val"] >= MIN_VALUE).to_numpy() & (c >= 1).to_numpy()
    T = len(c)
    known = ok & np.isfinite(fwd)
    cut = T - h - TEST
    tr = known.copy()
    tr[max(0, cut - h):] = False
    f, hit, base, ret, bret = fit(X[tr], (fwd[tr] > 0).astype(float)), [], [], [], []
    for i in range(cut, T - h):
        j = np.flatnonzero(known[i])
        if len(j) < 3 * PICKS:
            continue
        top = j[np.argsort(-f(X[i, j]))[:PICKS]]
        hit.append((fwd[i, top] > 0).mean())
        base.append((fwd[i, j] > 0).mean())
        ret.append(fwd[i, top].mean())
        bret.append(fwd[i, j].mean())
    if len(hit) < 30:
        raise ValueError(f"ข้อมูลไม่พอทดสอบย้อนหลัง ได้ {len(hit)} วัน")
    pc = lambda a: round(float(np.mean(a)) * 100, 2)
    test = {"days": len(hit), "hit": pc(hit), "base": pc(base), "ret": pc(ret), "bret": pc(bret)}
    f = fit(X[known], (fwd[known] > 0).astype(float))
    j = np.flatnonzero(ok[-1])
    return dict(zip(c.columns[j], f(X[-1, j]))), test


PARTS = [25, 20, 20, 15, 10, 10]     # คุณภาพ เติบโต มูลค่า ฐานะการเงิน ปันผล เทรนด์


def ramp(x, zero, full, pts):
    """คะแนนไล่ตามเส้นตรง: ค่า zero ได้ 0 ค่า full ได้เต็ม คืน (ได้, เต็ม)"""
    if x is None or not np.isfinite(x):
        return 0, 0
    return float(np.clip((x - zero) / (full - zero), 0, 1)) * pts, pts


def grades(F, I, fund):
    out, c = {}, F["c"].iloc[-1]
    e20, e50, s200, val = (I[k].iloc[-1] for k in ("e20", "e50", "s200", "val"))
    for s in c.index[c.notna()]:
        d = fund.get(s) or {}
        g = d.get
        pe, loss = g("pe"), (g("eps") is not None and g("eps") <= 0) or (g("roe") is not None and g("roe") <= 0)
        dy = g("dps", 0) / c[s] if d.get("ok") else None
        if dy is not None and dy > .25:      # ตัวเลขปันผลผิดปกติ ไม่นับ
            dy = None
        groups = [[ramp(g("roe"), 0, .15, 15), ramp(g("npm"), 0, .15, 10)],
                  [ramp(g("rg"), 0, .15, 10), ramp(g("eg"), 0, .20, 10)],
                  [(0, 12) if loss else ramp(pe, 30, 8, 12), ramp(g("pb"), 4, .8, 8)],
                  [(0, 0), (0, 0)] if g("fin") else [ramp(g("de"), 200, 30, 10), ramp(g("cr"), .8, 1.8, 5)],
                  [ramp(dy, 0, .05, 10)],
                  [(3. * (c[s] > e20[s]) + 3 * (e20[s] > e50[s]) + 4 * (c[s] > s200[s]), 10)]]
        parts = [round(sum(a for a, _ in x) / m * w) if (m := sum(b for _, b in x)) else None for x, w in zip(groups, PARTS)]
        have = [(p, w) for p, w in zip(parts, PARTS) if p is not None]
        enough = parts[0] is not None and parts[2] is not None and sum(w for _, w in have[:-1]) >= 55
        t = round(sum(p for p, _ in have) / sum(w for _, w in have) * 100) if enough else None
        k = "–" if t is None else "A" if t >= 70 else "B" if t >= 55 else "C" if t >= 40 else "D"
        pc = lambda x: None if x is None else round(float(x) * 100, 1)
        out[s] = [t, k, parts, int(not val[s] >= 5e6), [pc(g("roe")), pc(g("npm")), pc(g("rg")), pc(g("eg")), None if loss else pe, g("pb"), g("de"), pc(dy)], int(loss)]
    return out


def basics(g):
    roe, _, rg, eg, pe, pb, de, dy = g[4]
    o = [f"ROE {roe:.0f}%" if roe is not None else "", "ขาดทุน" if g[5] else f"P/E {pe:.1f}" if pe else "", f"ปันผล {dy:.1f}%" if dy else ""]
    return " · ".join(x for x in o if x) or "ข้อมูลงบไม่พอ"


def why(s, F, I):
    g, c, o = (lambda k: float(I[k][s].iloc[-1])), float(F["c"][s].iloc[-1]), []
    if g("vr") >= 1.5:
        o.append(f"วอลุ่ม {g('vr'):.1f} เท่าของปกติ")
    if g("hi") > -.03:
        o.append("ใกล้จุดสูงสุดรอบ 1 ปี")
    if c > g("e20") > g("e50"):
        o.append("ยืนเหนือ EMA 20 และ 50")
    elif c < g("e20") < g("e50"):
        o.append("ยังเป็นขาลง หวังแค่เด้ง")
    if g("rsi") <= 35:
        o.append(f"ลงมาลึก RSI {g('rsi'):.0f}")
    elif g("rsi") >= 70:
        o.append(f"ขึ้นมาแรง RSI {g('rsi'):.0f} ระวังพักตัว")
    if g("clv") >= .8:
        o.append("ปิดใกล้ราคาสูงสุดของวัน")
    if abs(g("r5")) >= .04:
        o.append(f"5 วัน {g('r5') * 100:+.1f}%")
    return o[:3] or [f"RSI {g('rsi'):.0f} 20 วัน {g('r20') * 100:+.1f}%"]


def themes(F, I, G):
    out, L = [], {k: I[k].iloc[-1] for k in ("r1", "r5", "r20", "val", "hi", "rsi")}
    c = F["c"].iloc[-1]
    sets = [(n, t.split()) for n, t in THEMES.items()]
    liquid = [s for s in G if L["val"][s] >= MIN_VALUE]
    low = F["l"].iloc[-120:].min()
    sets += [("ทำจุดสูงสุดใหม่", [s for s in liquid if L["hi"][s] > -.03]),
             ("พลิกฟื้น: เคยลงเกิน 50% แล้วเริ่มกลับตัว", [s for s in liquid if c[s] / F["h"][s].max() < .5 and c[s] > low[s] * 1.15 and c[s] > I["e50"][s].iloc[-1]])]
    pc = lambda s, k: round(float(L[k][s]) * 100, 2)
    for name, syms in sets:
        syms = [s for s in dict.fromkeys(syms) if s in G and np.isfinite(L["r20"][s])]
        if not syms:
            continue
        avg = lambda k: round(float(np.mean([L[k][s] for s in syms])) * 100, 2)
        top = sorted(syms, key=lambda s: (G[s][3], -(-1 if G[s][0] is None else G[s][0])))[:3]
        out.append({"n": name, "r1": avg("r1"), "r5": avg("r5"), "r20": avg("r20"), "k": len(syms),
                    "top": [{"s": s, "p": float(c[s]), "r5": pc(s, "r5"), "why": basics(G[s])} for s in top]})
    a, b = out[:-2], out[-2:]
    if len(out) < 2 or not b[0]["n"].startswith("ทำจุด"):
        special = [x for x in out if x["n"].startswith(("ทำจุด", "พลิกฟื้น"))]
        a, b = [x for x in out if x not in special], special
    return sorted(a, key=lambda x: -(x["r5"] + x["r20"] / 2)) + b


def settle(log, F):
    """เทียบการบ้านรอบก่อนกับราคาปิดจริง"""
    c, days = F["c"], list(F["c"].index)
    for e in log:
        if "r" in e or e["base"] not in days or days.index(e["base"]) + e["h"] >= len(days):
            continue
        i = days.index(e["base"])
        r = {s: float(c[s].iloc[i + e["h"]] / c[s].iloc[i] - 1) * 100 for s in e["syms"] if s in c}
        e["r"] = {s: round(x, 2) for s, x in r.items() if np.isfinite(x)}
        e["to"] = int(days[i + e["h"]])


def record(log, h):
    done = [e for e in log if e["h"] == h and e.get("r")]
    if not done:
        return None
    x = [v for e in done for v in e["r"].values()]
    return {"rounds": len(done), "n": len(x), "hit": sum(v > 0 for v in x), "last": {k: done[-1][k] for k in ("base", "to", "r")}}


def build(charts, old, now, fund, fund_new=False):
    """คืน (ข้อมูลการบ้าน, มีของใหม่ไหม)"""
    F = frames(charts)
    base = int(F["c"].index[-1])
    today = int(now.strftime("%Y%m%d"))
    closed = base < today or now.hour >= 17
    log, sunday = old.setdefault("log", []), now.weekday() == 6
    want = [("day", 1, closed), ("week", 5, sunday)]
    todo = [(k, h) for k, h, ok in want if ok and old.get(k, {}).get("base") != base]
    if not todo and not (fund_new and "base" in old):
        return old, False
    I = indicators(F)
    G = grades(F, I, fund)
    if not todo:      # งบมาใหม่ ปรับแค่เกรดกับหุ้นเด่น รายชื่อที่ทายไว้ไม่เปลี่ยน
        old["themes"], old["g"], old["base"] = themes(F, I, G), G, base
        return old, True
    X = features(F, I)
    settle(log, F)
    low, high = F["l"].iloc[-10:].min(), F["h"].iloc[-20:].max()
    for k, h in [("day", 1), ("week", 5)]:
        P, test = predict(F, I, X, h)
        print("ทดสอบย้อนหลัง", k, test)
        if (k, h) not in todo:
            continue
        top = sorted(P, key=lambda s: -P[s])[:PICKS]
        old[k] = {"base": base, "test": test, "picks": [{"s": s, "p": float(F["c"][s].iloc[-1]), "pr": round(float(P[s]) * 100), "why": why(s, F, I),
                                                         "lo": float(low[s]), "hi": float(high[s])} for s in top]}
        log.append({"base": base, "h": h, "syms": top})
    old["themes"], old["g"], old["base"] = themes(F, I, G), G, base
    old["log"] = log[-80:]
    for k, h in (("day", 1), ("week", 5)):
        if k in old:
            old[k]["live"] = record(old["log"], h)
    old["at"] = now.strftime("%d/%m/%Y %H:%M")
    return old, True
