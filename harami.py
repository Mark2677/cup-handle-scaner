"""
Daily Harami scanner (bullish / bearish) — S&P 500 + Nasdaq-100.
Runs in GitHub Actions at 23:10 Israel time on US trading days.
Writes docs/harami/index.html (Hebrew dashboard) and docs/harami/data/<date>.json.

Bullish harami (today):
  mother (yesterday) : red candle, body >= MOTHER_ATR x ATR(14)
  baby   (today)     : green candle, body completely inside the mother's body
  context            : mother close below EMA20 and below the close 5 bars earlier (after a decline)
Bearish harami: mirror image (green mother after a rise, red baby inside it).
Confirmed (today) : a harami formed yesterday and today's close broke the mother's high
                    (bullish) / low (bearish) — the classic confirmation.
Info only         : RSI(14) extreme, Bollinger %B, harami cross (doji baby), volume.
Prices are split-adjusted, not dividend-adjusted (matches TradingView / Finviz).
"""
import json
import os
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ema_cross import download
from presweep import get_universe, wilder_atr
from scanner import SECTOR_HE, rsi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "docs", "harami")

P = dict(
    mother_atr=1.0,     # mother body >= 1 ATR(14)
    trend_ema=20,       # context: mother close below (bull) / above (bear) EMA20
    trend_bars=5,       # ... and below / above the close 5 bars before the mother
    doji=0.1,           # harami cross: baby body <= 10% of its range
    rsi_lo=35, rsi_hi=65,
)
KINDS = ("bull", "bear", "bull_conf", "bear_conf")


def harami_at(i, o, c, atr, ema):
    """'bull' / 'bear' if bars i-1 (mother) and i (baby) form a harami with context, else None."""
    mo, mc, bo, bc = o[i - 1], c[i - 1], o[i], c[i]
    mbody = abs(mc - mo)
    if mbody < P["mother_atr"] * atr[i - 1]:
        return None
    lo, hi = min(mo, mc), max(mo, mc)
    if not (lo <= min(bo, bc) and max(bo, bc) <= hi) or abs(bc - bo) >= mbody:
        return None
    k = i - 1 - P["trend_bars"]
    if mc < mo and bc > bo and mc < ema[i - 1] and mc < c[k]:
        return "bull"
    if mc > mo and bc < bo and mc > ema[i - 1] and mc > c[k]:
        return "bear"
    return None


def run():
    uni, source = get_universe()
    data = download(uni["yf"].tolist())
    if not data:
        sys.exit("No data downloaded")
    last = max(df.index[-1] for df in data.values()).date()
    now_ny = datetime.now(ZoneInfo("America/New_York"))
    if os.environ.get("FORCE") != "1" and last != now_ny.date():
        print(f"Latest bar {last} != today {now_ny.date()} (holiday / no session). Skipping.")
        return
    if last == now_ny.date() and now_ny.hour < 16:          # manual run during the session:
        data = {t: df[df.index.date < last] for t, df in data.items()}   # use the last CLOSED candle
        last = max(df.index[-1] for df in data.values() if len(df)).date()
        print(f"Session still open: using the close of {last}")
    asof = last.strftime("%Y-%m-%d")

    results, stale = [], 0
    for _, row in uni.iterrows():
        df = data.get(row["yf"])
        if df is None:
            continue
        if df.index[-1].date() != last or len(df) < 210:
            stale += 1
            continue
        o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        if np.isnan(o[-3:]).any():
            continue
        atr = wilder_atr(h, l, c)
        cs = pd.Series(c)
        ema = cs.ewm(span=P["trend_ema"], adjust=False).mean().to_numpy()
        n = len(c)
        kind, m = None, None                                  # m = index of the mother candle
        today = harami_at(n - 1, o, c, atr, ema)
        if today:
            kind, m = today, n - 2
        else:
            prev = harami_at(n - 2, o, c, atr, ema)
            if prev == "bull" and c[-1] > h[n - 3]:
                kind, m = "bull_conf", n - 3
            elif prev == "bear" and c[-1] < l[n - 3]:
                kind, m = "bear_conf", n - 3
        if not kind:
            continue
        b = m + 1                                             # baby candle
        close = c[-1]
        a_now = float(atr[-1])
        mid = cs.rolling(20).mean().to_numpy()
        sd = cs.rolling(20).std(ddof=0).to_numpy()
        pctb = (close - (mid[-1] - 2 * sd[-1])) / (4 * sd[-1]) * 100 if sd[-1] else None
        r14 = float(rsi(df["Close"], 14).iloc[-1])
        v = df["Volume"].to_numpy(float)
        vol50 = float(v[-51:-1].mean())
        bull = kind.startswith("bull")
        brange = h[b] - l[b]
        ema_ = lambda n_: round(float(cs.ewm(span=n_, adjust=False).mean().iloc[-1]), 2)  # noqa: E731
        sma = lambda n_: float(cs.rolling(n_).mean().iloc[-1]) if len(cs) >= n_ else None  # noqa: E731
        s50, s200, s150, s20 = sma(50), sma(200), sma(150), sma(20)
        trig, stop = (h[m], l[m]) if bull else (l[m], h[m])
        view = n - 45
        rnd = lambda arr: [round(float(x), 2) for x in arr]  # noqa: E731
        results.append(dict(
            sym=row["sym"], name=row["name"], kind=kind, idx=row["idx"],
            sector=SECTOR_HE.get(row["sector"], row["sector"]) or "—",
            close=round(float(close), 2), chg=round((close / c[-2] - 1) * 100, 2),
            m_body_atr=round(abs(c[m] - o[m]) / atr[m], 2),
            ratio=round(abs(c[b] - o[b]) / abs(c[m] - o[m]) * 100, 0),
            cross=bool(brange > 0 and abs(c[b] - o[b]) <= P["doji"] * brange),
            m_high=round(float(h[m]), 2), m_low=round(float(l[m]), 2),
            trigger=round(float(trig), 2), stop=round(float(stop), 2),
            to_trig=round((trig / close - 1) * 100, 2), to_stop=round((stop / close - 1) * 100, 2),
            atr=round(a_now, 2), atr_pct=round(a_now / close * 100, 2),
            rsi14=round(r14, 1),
            rsi_ext=bool(r14 <= P["rsi_lo"]) if bull else bool(r14 >= P["rsi_hi"]),
            pctb=round(float(pctb), 1) if pctb is not None else None,
            drop5=round((c[m] / c[m - P["trend_bars"]] - 1) * 100, 2),
            vol_ratio=round(v[-1] / vol50, 2) if vol50 else None,
            rsi35_ema10=round(float(rsi(df["Close"], 35).ewm(span=10, adjust=False).mean().iloc[-1]), 1),
            ema20=ema_(20), ema30=ema_(30), ema50=ema_(50), ema200=ema_(200),
            sma20=round(s20, 2) if s20 else None, sma150=round(s150, 2) if s150 else None,
            above50=bool(s50 and close > s50), above200=bool(s200 and close > s200),
            chart=dict(o=rnd(o[view:]), h=rnd(h[view:]), l=rnd(l[view:]), c=rnd(c[view:]),
                       e20=rnd(ema[view:]), m=int(m - view)),
        ))
    order = {k: i for i, k in enumerate(KINDS)}
    results.sort(key=lambda x: (order[x["kind"]], not x["rsi_ext"], -x["m_body_atr"]))
    payload = dict(
        asof=asof, generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        intraday=False,
        scanned=len(data) - stale, universe=len(uni), stale=stale, source=source,
        params=P, results=results,
    )
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    with open(os.path.join(OUT, "data", f"{asof}.json"), "w") as f:
        json.dump(payload, f, ensure_ascii=False)
    hist = []
    for fn in sorted(os.listdir(os.path.join(OUT, "data")), reverse=True)[:60]:
        if fn.endswith(".json"):
            with open(os.path.join(OUT, "data", fn)) as f:
                p = json.load(f)
            hist.append(dict(date=p["asof"], **{k: [r["sym"] for r in p["results"] if r["kind"] == k] for k in KINDS}))
    payload["history"] = hist
    with open(os.path.join(HERE, "template_harami.html"), encoding="utf-8") as f:
        tpl = f.read()
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(tpl.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False)))
    print(f"{asof}: " + ", ".join(f"{k} {sum(r['kind'] == k for r in results)}" for k in KINDS))


if __name__ == "__main__":
    run()
