"""
Daily scanner (S&P 500 + Nasdaq-100): RSI(35) crosses its EMA(10) signal line — the cross day only.
Runs in GitHub Actions at 23:10 Israel time on US trading days.
Writes docs/rsicross/index.html (Hebrew dashboard) and docs/rsicross/data/<date>.json.

UP   : RSI35 > EMA10(RSI35) at today's close and RSI35 <= EMA10(RSI35) at yesterday's close.
DOWN : RSI35 < EMA10(RSI35) at today's close and RSI35 >= EMA10(RSI35) at yesterday's close.
RSI is Wilder's (as in TradingView); the signal is an EMA(10) of the RSI values.
Prices are split-adjusted, not dividend-adjusted (matches TradingView / Finviz).
"""
import json
import os
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from ema_cross import download
from presweep import fetch_fund, get_universe, load_fund
from scanner import SECTOR_HE, rsi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "docs", "rsicross")

EMA_FAST, EMA_SLOW = 30, 50
RSI_LEN, RSI_SIG = 35, 10
MIN_VOL = 1_000_000      # 50-day average volume (shares)
MIN_MCAP = 10e9          # market cap (USD), from Yahoo, cached 7 days
APPROACH = float(os.environ.get("APPROACH", "0"))   # 0 = only real crosses; >0 also lists "about to cross" (RSI points)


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
    asof = last.strftime("%Y-%m-%d")

    results, stale, low_vol = [], 0, 0
    for _, row in uni.iterrows():
        df = data.get(row["yf"])
        if df is None:
            continue
        if df.index[-1].date() != last or len(df) < 120:
            stale += 1
            continue
        c, v = df["Close"], df["Volume"].astype(float)
        e30 = c.ewm(span=EMA_FAST, adjust=False).mean()
        e50 = c.ewm(span=EMA_SLOW, adjust=False).mean()
        r35 = rsi(c, RSI_LEN)
        sig = r35.ewm(span=RSI_SIG, adjust=False).mean()
        t0, t1 = e30.iloc[-1] - e50.iloc[-1], e30.iloc[-2] - e50.iloc[-2]
        g0, g1 = r35.iloc[-1] - sig.iloc[-1], r35.iloc[-2] - sig.iloc[-2]
        if any(np.isnan(x) for x in (t0, t1, g0, g1)):
            continue
        rsi_state = None
        if g0 > 0 >= g1:
            kind = "long"                            # RSI35 crossed above its EMA10 today
        elif g0 < 0 <= g1:
            kind = "short"                           # RSI35 crossed below its EMA10 today
        else:
            kind = None
        ema_cross = False
        if not kind:
            continue
        vol_avg = float(v.iloc[-51:-1].mean())
        if vol_avg < MIN_VOL:
            low_vol += 1
            continue
        close = float(c.iloc[-1])
        ema = lambda n: round(float(c.ewm(span=n, adjust=False).mean().iloc[-1]), 2)  # noqa: E731
        sma = lambda n: float(c.rolling(n).mean().iloc[-1]) if len(c) >= n else None  # noqa: E731
        s50, s200, s150, s20 = sma(50), sma(200), sma(150), sma(20)
        vol50 = float(v.iloc[-51:-1].mean())
        # how long RSI35 was on the other side of its EMA10 before today's cross
        side = np.sign((r35 - sig).dropna().to_numpy())
        k = len(side) - 1
        while k >= 0 and side[k] == side[-1]:
            k -= 1
        trend_days = len(side) - 1 - k
        k2 = k                                        # length of the previous (opposite) regime
        while k2 >= 0 and side[k2] == side[k]:
            k2 -= 1
        prior_days = k - k2
        rnd = lambda a: [round(float(x), 2) for x in a]  # noqa: E731
        e20s = c.ewm(span=20, adjust=False).mean()
        results.append(dict(
            sym=row["sym"], yf=row["yf"], name=row["name"], kind=kind, idx=row["idx"], vol50=int(vol_avg),
            sector=SECTOR_HE.get(row["sector"], row["sector"]) or "—",
            ema_cross=bool(ema_cross), rsi_state=rsi_state,
            close=round(close, 2), chg=round((close / float(c.iloc[-2]) - 1) * 100, 2),
            ema30=round(float(e30.iloc[-1]), 2), ema50_t=round(float(e50.iloc[-1]), 2),
            trend_gap=round(t0 / float(e50.iloc[-1]) * 100, 2), trend_days=int(trend_days), prior_days=int(prior_days),
            rsi35=round(float(r35.iloc[-1]), 2), rsi35_sig=round(float(sig.iloc[-1]), 2),
            rsi35_chg=round(float(r35.iloc[-1] - r35.iloc[-2]), 2),
            rsi_gap=round(float(g0), 2),
            vol_ratio=round(float(v.iloc[-1]) / vol50, 2) if vol50 else None,
            rsi14=round(float(rsi(c, 14).iloc[-1]), 1),
            ema20=ema(20), ema30e=ema(30), ema50=ema(50), ema200=ema(200),
            rsi35_ema10=round(float(sig.iloc[-1]), 1),
            sma20=round(s20, 2) if s20 else None, sma150=round(s150, 2) if s150 else None,
            above50=bool(s50 and close > s50), above200=bool(s200 and close > s200),
            chart=dict(c=rnd(c.iloc[-90:]), e30=rnd(e20s.iloc[-90:]), e50=rnd(e50.iloc[-90:]),
                       r=rnd(r35.iloc[-90:]), s=rnd(sig.iloc[-90:])),
        ))
    cache = fetch_fund([r["yf"] for r in results], load_fund())
    kept, small = [], 0
    for r in results:
        mc = cache.get(r["yf"], {}).get("mcap")
        if mc is None or mc < MIN_MCAP:
            small += 1
            continue
        r["mcap"] = mc
        del r["yf"]
        kept.append(r)
    funnel = dict(crosses=len(results) + low_vol, low_vol=low_vol, small=small, kept=len(kept))
    results = kept
    results.sort(key=lambda x: (-x["prior_days"], -(x["vol_ratio"] or 0)))
    payload = dict(
        asof=asof, generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        intraday=bool(last == now_ny.date() and now_ny.hour < 16),
        scanned=len(data) - stale, universe=len(uni), stale=stale, source=source,
        params=dict(ema_fast=EMA_FAST, ema_slow=EMA_SLOW, rsi_len=RSI_LEN, rsi_sig=RSI_SIG,
                    approach=APPROACH),
        results=results, funnel=funnel, min_vol=MIN_VOL, min_mcap=MIN_MCAP,
    )
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    with open(os.path.join(OUT, "data", f"{asof}.json"), "w") as f:
        json.dump(payload, f, ensure_ascii=False)
    hist = []
    for fn in sorted(os.listdir(os.path.join(OUT, "data")), reverse=True)[:60]:
        if fn.endswith(".json"):
            with open(os.path.join(OUT, "data", fn)) as f:
                p = json.load(f)
            hist.append(dict(date=p["asof"],
                             long=[r["sym"] for r in p["results"] if r["kind"] == "long"],
                             short=[r["sym"] for r in p["results"] if r["kind"] == "short"]))
    payload["history"] = hist
    with open(os.path.join(HERE, "template_rsicross.html"), encoding="utf-8") as f:
        tpl = f.read()
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(tpl.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False)))
    print(f"{asof}: RSI35/EMA10 {sum(r['kind'] == 'long' for r in results)} cross up, "
          f"{sum(r['kind'] == 'short' for r in results)} cross down")


if __name__ == "__main__":
    run()
