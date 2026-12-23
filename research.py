"""ห้องทดลองสูตร: เทียบหลายสูตรกับราคาย้อนหลัง 10 ปี (สั่งรันเองใน Actions > research)

เลือกสูตรจากช่วง "ซ้อม" แล้วค่อยวัดกับช่วง "สอบ" 250 วันล่าสุดซึ่งไม่ถูกใช้เลือก
"""
import os
import sys
import time

import numpy as np

import homework as H
from brain import EXAM, WARM, forward, load, picks, score, wide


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
        if os.environ.get("STUDY") == "models":
            main()
        else:
            import exits
            exits.main() if os.environ.get("STUDY") == "exits" else exits.doubt()
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write("```\n" + log.getvalue() + "```\n")
