"""กราฟหุ้นไทยทุกตัว (SET และ mai) สำหรับหน้า index.html

GitHub Actions รันไฟล์นี้ทุกรอบ:
- ทุกรอบ      รายชื่อหุ้นทั้งตลาดและราคาล่าสุด (เรียก Yahoo ไม่กี่ครั้ง)
- วันละครั้ง   กราฟรายวันย้อนหลังทั้งหมดและกราฟรายชั่วโมงของทุกตัว
- ชั่วโมงละครั้งตอนตลาดเปิด  กราฟรายชั่วโมงของตัวที่ซื้อขายมากที่สุด
ถ้าโหลดไม่ทันในรอบเดียวจะหยุดเอง แล้วทำต่อในรอบถัดไป
"""
import datetime as dt
import json
import math
import os
import re
import shutil
import sys
import time

os.environ["TZ"] = "Asia/Bangkok"
if hasattr(time, "tzset"):
    time.tzset()

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, SITE = os.path.join(HERE, "cache"), os.path.join(HERE, "site")
CHART = os.path.join(DATA, "c")
BUDGET = 9 * 60      # วินาทีที่ยอมใช้โหลดกราฟต่อรอบ
FUND_BUDGET = 7 * 60  # วินาทีที่ยอมใช้โหลดงบต่อรอบ
CHUNK = 40
BUSY = 120           # จำนวนตัวที่อัปเดตรายชั่วโมงระหว่างวัน
INDEX = "^SET"
# หุ้นควบรวมที่ข้อมูลก่อนวันเข้าตลาดใหม่ใช้ต่อกันไม่ได้
RELISTED = {"BANPU": 20260804}
# ตัดหุ้น NVDR (-R) กระดานต่างประเทศ (-F) วอร์แรนต์ (-W) บุริมสิทธิ (-P) และ DR ของหุ้นนอก เช่น AAPL80X
SKIP = re.compile(r"(-(R|F|P|Q|W\d*)|^[A-Z]{2,}(80|19|01|13|23|24|03|06|41)X?)$")


def read(path, default):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def write(path, x):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(x, fh, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, path)


def num(x, n=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, n) if math.isfinite(x) else None


def fname(sym):
    return re.sub(r"[^A-Z0-9]", "_", sym) + ".json"


def quotes():
    """รายชื่อหุ้นทั้งตลาดพร้อมราคาล่าสุด"""
    import yfinance as yf
    q = yf.EquityQuery("and", [yf.EquityQuery("eq", ["region", "th"]), yf.EquityQuery("eq", ["exchange", "SET"])])
    out, off = {}, 0
    while off < 6000:
        r = yf.screen(q, offset=off, size=250, sortField="ticker", sortAsc=True) or {}
        page = r.get("quotes") or []
        for x in page:
            s = x.get("symbol", "")
            if not s.endswith(".BK") or x.get("quoteType", "EQUITY") != "EQUITY":
                continue
            s, p, ts = s[:-3], num(x.get("regularMarketPrice")), x.get("regularMarketTime")
            if SKIP.search(s) or not p or not ts:
                continue
            v = num(x.get("regularMarketVolume"), 0) or 0
            out[s] = {"s": s, "n": x.get("longName") or x.get("shortName") or s, "p": p,
                      "g": num(x.get("regularMarketChangePercent"), 2), "o": num(x.get("regularMarketOpen")),
                      "h": num(x.get("regularMarketDayHigh")), "l": num(x.get("regularMarketDayLow")), "v": v,
                      "d": int(dt.datetime.fromtimestamp(ts).strftime("%Y%m%d"))}
        off += 250
        if not page or off >= (r.get("total") or 0):
            break
    return out


def yahoo(sym):
    return sym + ".BK"


def bars(df, ticker, hourly):
    """ตารางจาก yfinance -> [[เวลา, o, h, l, c, v], ...]"""
    if df is None or df.empty or ticker not in set(df.columns.get_level_values(0)):
        return []
    x = df[ticker].dropna(subset=["Open", "High", "Low", "Close"])
    if hourly and x.index.tz is not None:
        x = x.tz_convert("Asia/Bangkok")
    f, out = "%Y%m%d%H%M" if hourly else "%Y%m%d", []
    for i, o, h, l, c, v in zip(x.index, x["Open"], x["High"], x["Low"], x["Close"], x["Volume"]):
        if c > 0 and l > 0:
            out.append([int(i.strftime(f)), num(o), num(h), num(l), num(c), 0 if math.isnan(v) else int(v)])
    return out


def group(b, key):
    out, last = [], None
    for x in b:
        k = key(x[0])
        if k != last:
            out.append(list(x))
            last = k
        else:
            y = out[-1]
            y[2], y[3], y[4], y[5] = max(y[2], x[2]), min(y[3], x[3]), x[4], y[5] + x[5]
    return out


def week(d):
    return dt.date(d // 10000, d // 100 % 100, d % 100).isocalendar()[:2]


def fetch(syms, hourly):
    import yfinance as yf
    df = yf.download([yahoo(s) for s in syms], period="6mo" if hourly else "max", interval="60m" if hourly else "1d",
                     group_by="ticker", auto_adjust=False, actions=False, progress=False, threads=8)
    return {s: b for s in syms if (b := bars(df, yahoo(s), hourly))}


def save(sym, day=None, hour=None):
    path = os.path.join(CHART, fname(sym))
    x = read(path, {})
    if day:
        start = RELISTED.get(sym)
        if start:
            day = [b for b in day if b[0] >= start and b[5] > 0]
        if not day:
            return
        x["d"], x["w"], x["m"] = day[-780:], group(day, week), group(day, lambda d: d // 100)
    if hour:
        x["h"] = hour
    write(path, x)


def close_day(now):
    """วันทำการล่าสุดที่ตลาดปิดแล้ว (ไม่รู้วันหยุดนักขัตฤกษ์ แค่ทำให้โหลดเกินมาบ้าง)"""
    d = now.date() if now.hour >= 17 else now.date() - dt.timedelta(1)
    while d.weekday() > 4:
        d -= dt.timedelta(1)
    return d.isoformat()


def run(todo, hourly, done, stamp, end):
    """โหลดทีละชุด คืนจำนวนที่ได้ หยุดเมื่อหมดเวลาหรือ Yahoo ไม่ตอบสองชุดติดกัน"""
    n = bad = 0
    for i in range(0, len(todo), CHUNK):
        if time.time() > end or bad > 1:
            print("พักไว้ก่อน เหลืออีก", len(todo) - i, "ตัว รอบหน้าทำต่อ")
            break
        part = todo[i:i + CHUNK]
        try:
            got = fetch(part, hourly)
            lost = [s for s in part if s not in got]
            if got and lost:      # บางตัวพลาดชั่วคราว ลองอีกครั้ง
                try:
                    got.update(fetch(lost, hourly))
                except Exception as e:
                    print("ลองซ้ำไม่ได้", len(lost), "ตัว:", type(e).__name__)
        except Exception as e:
            print("โหลดกราฟไม่ได้:", type(e).__name__, e)
            got = {}
        bad = 0 if got else bad + 1
        for s, b in got.items():
            save(s, **{"hour" if hourly else "day": b})
            done[s] = stamp
        if got:      # ตัวที่ Yahoo ไม่มีข้อมูล ไม่ต้องถามซ้ำทั้งวัน
            for s in part:
                done.setdefault(s, stamp)
                if s not in got:
                    done[s] = stamp
        n += len(got)
        time.sleep(1)
    return n


def info(sym):
    """งบและตัวเลขสำคัญของหุ้นหนึ่งตัว ถ้าสรุปของ Yahoo ขาด คำนวณเองจากงบ"""
    import yfinance as yf
    tk, i = yf.Ticker(yahoo(sym)), {}
    try:
        i = tk.info or {}
    except Exception:
        pass
    keys = {"roe": "returnOnEquity", "npm": "profitMargins", "rg": "revenueGrowth", "eg": "earningsGrowth", "pe": "trailingPE",
            "pb": "priceToBook", "de": "debtToEquity", "cr": "currentRatio", "eps": "trailingEps", "dps": "trailingAnnualDividendRate"}
    d = {k: v for k, n in keys.items() if (v := num(i.get(n))) is not None}
    if i.get("sector") == "Financial Services":
        d["fin"] = 1
    if "roe" not in d or "rg" not in d:
        try:
            for k, v in statements(tk, num(i.get("currentPrice") or i.get("regularMarketPrice"))).items():
                d.setdefault(k, v)
        except Exception:
            pass
    if d:
        d["ok"] = 1
    return d


def statements(tk, price):
    def row(df, *names):
        for n in names:
            if df is not None and n in df.index:
                return [float(x) for x in df.loc[n].sort_index(ascending=False).dropna()]
        return []
    grow = lambda q, y: next((a[0] / a[k] - 1 for a, k in ((q, 4), (y, 1)) if len(a) > k and a[k] > 0), None)
    q, y, b = tk.quarterly_income_stmt, tk.income_stmt, tk.balance_sheet
    rq, ry, nq, ny = row(q, "Total Revenue"), row(y, "Total Revenue"), row(q, "Net Income"), row(y, "Net Income")
    eq, sh, debt = row(b, "Stockholders Equity", "Common Stock Equity"), row(b, "Ordinary Shares Number", "Share Issued"), row(b, "Total Debt")
    out = {"rg": grow(rq, ry), "eg": grow(nq, ny)}
    if ny and ry and ry[0] > 0:
        out["npm"] = ny[0] / ry[0]
    if eq and eq[0] > 0:
        out["roe"] = ny[0] / eq[0] if ny else None
        out["de"] = debt[0] / eq[0] * 100 if debt else None
        if sh and price:
            out["pb"] = price * sh[0] / eq[0]
    if ny and sh and sh[0] > 0:
        out["eps"] = ny[0] / sh[0]
        if price and ny[0] > 0:
            out["pe"] = price * sh[0] / ny[0]
    return {k: v for k, x in out.items() if (v := num(x)) is not None}


def fundamentals(order, now):
    """งบเปลี่ยนไม่บ่อย จึงโหลดใหม่ทุก 7 วัน ตัวที่ไม่ได้ข้อมูลลองใหม่วันถัดไป"""
    from concurrent.futures import ThreadPoolExecutor
    path = os.path.join(DATA, "fund.json")
    fund, t0 = read(path, {}), time.time()
    if now.weekday() < 5 and 10 <= now.hour < 17:
        return fund, 0
    old = lambda s: t0 - fund.get(s, {}).get("at", 0) > (7 if fund.get(s, {}).get("ok") else .8) * 86400
    todo, got = [s for s in order if s != INDEX and old(s)], 0
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(todo), 40):
            if time.time() - t0 > FUND_BUDGET:
                print("งบเหลืออีก", len(todo) - i, "ตัว รอบหน้าทำต่อ")
                break
            part = todo[i:i + 40]
            new = dict(zip(part, pool.map(info, part)))
            ok = sum(1 for d in new.values() if d)
            if not ok:
                print("Yahoo ไม่ส่งงบ พักไว้ก่อน")
                break
            for s, d in new.items():
                if d or s not in fund:
                    fund[s] = {**d, "at": round(t0)}
            got += ok
    if got:
        write(path, fund)
    print("งบการเงิน", sum(1 for d in fund.values() if d.get("ok")), "ตัว รอบนี้โหลด", got)
    return fund, got


def main():
    os.makedirs(CHART, exist_ok=True)
    os.makedirs(SITE, exist_ok=True)
    shutil.copy(os.path.join(HERE, "index.html"), os.path.join(SITE, "index.html"))
    now, end = dt.datetime.now(), time.time() + BUDGET
    memo = read(os.path.join(DATA, "memo.json"), {})
    old = read(os.path.join(DATA, "list.json"), {"stocks": []})
    try:
        q = quotes()
    except Exception as e:
        print("โหลดรายชื่อหุ้นไม่ได้:", type(e).__name__, e)
        q = {}
    before = {x["s"]: x for x in old["stocks"]}
    fresh = len(q) >= max(100, len(before) * .7)
    if not fresh:        # ได้ไม่ครบ ใช้รายชื่อเดิมแล้วทับเฉพาะตัวที่ได้มา
        q = {**before, **q}
    if not q:
        sys.exit("ยังไม่มีรายชื่อหุ้นเลย หยุดไว้ก่อน หน้าเว็บเดิมยังอยู่")
    q.setdefault(INDEX, {"s": INDEX, "n": "ดัชนี SET"})
    order = sorted(q, key=lambda s: -((q[s].get("p") or 0) * (q[s].get("v") or 0)) if s != INDEX else -1e18)

    stamp, day, hour = close_day(now), memo.setdefault("day", {}), memo.setdefault("hour", {})
    have = {s: read(os.path.join(CHART, fname(s)), {}).keys() for s in order}
    n = run([s for s in order if day.get(s) != stamp or "d" not in have[s]], False, day, stamp, end)
    n += run([s for s in order if hour.get(s, "")[:10] < stamp or "h" not in have[s]], True, hour, stamp + "x", end)
    if now.weekday() < 5 and 10 <= now.hour < 17 and time.time() - memo.get("busy", 0) > 55 * 60:
        k = run(order[:BUSY], True, hour, stamp + "x", end)
        if k:
            memo["busy"] = time.time()
        n += k

    stocks = []
    for s in order:
        x, path = q[s], os.path.join(CHART, fname(s))
        if not os.path.exists(path):
            x["e"] = 1      # ยังไม่มีกราฟ
        else:
            x.pop("e", None)
        if s == INDEX or not x.get("p"):
            d = read(path, {}).get("d")
            if d:
                b = d[-1]
                x.update(p=b[4], o=b[1], h=b[2], l=b[3], v=b[5], d=b[0],
                         g=num((b[4] / d[-2][4] - 1) * 100, 2) if len(d) > 1 else None)
        if x.get("p"):
            stocks.append(x)
    lst = {"updated": now.strftime("%d/%m/%Y %H:%M") if fresh else old.get("updated"), "stocks": stocks}
    write(os.path.join(DATA, "list.json"), lst)
    write(os.path.join(DATA, "memo.json"), memo)
    hw_path = os.path.join(DATA, "homework.json")
    hw = read(hw_path, {})
    try:
        import homework
        charts = {s: d for s in order if s != INDEX and (d := read(os.path.join(CHART, fname(s)), {}).get("d"))}
        hw, new = homework.build(charts, hw, now, *fundamentals(order, now), deep=lambda: __import__("brain").prepare(now))
        if new:
            write(hw_path, hw)
            n += 1
    except Exception:       # การบ้านพังต้องไม่ทำให้กราฟหยุดอัปเดต
        import traceback
        traceback.print_exc()
    out = os.path.join(SITE, "data")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(CHART, os.path.join(out, "c"))
    shutil.copy(os.path.join(DATA, "list.json"), out)
    write(os.path.join(out, "homework.json"), {k: v for k, v in read(hw_path, {}).items() if k != "log"})
    print("หุ้นทั้งตลาด", len(stocks), "ตัว มีกราฟ", sum(1 for x in stocks if "e" not in x), "ตัว รอบนี้โหลดกราฟ", n, "ชุดข้อมูล")
    if n and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.write("save=true\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
