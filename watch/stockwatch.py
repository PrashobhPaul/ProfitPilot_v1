#!/usr/bin/env python3
"""
Stock watch over a sample portfolio — once per market day, after the 15:30 IST close.

Covers every holding in the portfolio (not just the ~48 stocks the InvestIQ store scores).
Read-only: never trades, never sends messages. Runs in GitHub Actions
(.github/workflows/stock-watch.yml) after each NSE close; writes
reports/<session>.md and reports/latest.md for the daily chat check to read.

The portfolio is sample_portfolio.csv next to this script (demo data). A
WATCH_HOLDINGS_CSV environment variable, if set, replaces it.

Data, in order of preference
  1. Yahoo daily history (1y) for every ticker, every run — yfinance when it
     is installed (Actions), plain HTTP otherwise. Gives today's close, a real
     52-week high, 50/200-day averages and RSI, independent of the store.
  2. InvestIQ central store (raw.githubusercontent.com/PrashobhPaul/
     safe-stock-system): quotes.json (closing price for ~590 NSE symbols),
     predictions.json (stop / target / RSI / 52w for scored picks + avoid list),
     news_cache.json (headlines tagged with tickers + sentiment).
     Each run appends that day's close to the local history, so indicators
     sharpen on their own as days accumulate.

Output: only what changed today (signal changes + one-off events), one line
each. Nothing when nothing changed. Weekly review on the week's last session.

Usage:  python3 stockwatch.py              # normal run, saves state
        python3 stockwatch.py --dry-run    # evaluate, don't save state
        python3 stockwatch.py --weekly     # force the weekly review section
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HOLDINGS = os.path.join(HERE, "sample_portfolio.csv")
STATE = os.path.join(HERE, "state.json")
REPORTS = os.path.join(HERE, "reports")
STORE = "https://raw.githubusercontent.com/PrashobhPaul/safe-stock-system/main"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}.NS?range=1y&interval=1d"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

# ---- tunables (InvestIQ thresholds where they exist) -----------------------
PEAK_NEAR_HIGH_PCT = 2.0      # InvestIQ peakSignal: within 2% of 52w high ...
PEAK_RSI = 75                 # ... with RSI >= 75
TARGET_RSI = 72               # target hit + RSI >= 72 -> peak
TRAIL_PCT = 10.0              # drop from running closing high (only once in profit)
BIG_MOVE_PCT = 5.0            # one-day move that always gets a line
BROKEN_PNL_PCT = -20.0        # heavy drawdown for the "broken" test
CUT_LOSS_PCT = -8.0           # InvestIQ rule 7 — weekly review only
NEWS_HOURS = 72
MAX_HISTORY = 260             # ~1 trading year

# NSE equity holidays (from the InvestIQ app). Extend each year; the run also
# detects closed days on its own when the store has no new session.
NSE_HOLIDAYS = {
    "2026-01-26", "2026-02-17", "2026-03-03", "2026-03-20", "2026-04-03",
    "2026-04-14", "2026-05-01", "2026-05-27", "2026-08-15", "2026-08-26",
    "2026-10-02", "2026-10-21", "2026-11-02", "2026-11-25", "2026-12-25",
}
NIFTY_100 = {  # large caps, from InvestIQ src/lib/marketCap.ts (+ ETERNAL rename)
    "RELIANCE", "TCS", "HDFCBANK", "BHARTIARTL", "ICICIBANK", "INFY", "SBIN", "LT",
    "M&M", "NTPC", "GAIL", "TATAPOWER", "RECLTD", "NHPC", "TRENT", "ZOMATO", "ETERNAL",
    "PFC", "IRFC", "KOTAKBANK", "AXISBANK", "ITC", "HINDUNILVR", "MARUTI", "TITAN",
}
WEAK_WORDS = ("below", "bear", "weak", "breakdown", "death", "falling", "negative",
              "sell", "downtrend", "lower low", "distribution")
SEVERITY = {"STOP": 0, "AVOID": 1, "BROKEN": 2, "TRAIL_STOP": 3, "BOOK_PROFIT": 4,
            "TRIM": 5, "HOLD": 9}


# ---- helpers ----------------------------------------------------------------
def fetch_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def is_trading_day(d: dt.date) -> bool:
    return d.weekday() < 5 and d.isoformat() not in NSE_HOLIDAYS


def prev_trading_day(d: dt.date) -> dt.date:
    d -= dt.timedelta(days=1)
    while not is_trading_day(d):
        d -= dt.timedelta(days=1)
    return d


def session_for(generated_at: str) -> dt.date:
    """The NSE session a store snapshot reflects (store labels can run ahead)."""
    t = dt.datetime.fromisoformat(generated_at).astimezone(IST)
    d = t.date()
    if is_trading_day(d) and t.time() >= dt.time(15, 30):
        return d
    return prev_trading_day(d)


def sma(xs, n):
    return sum(xs[-n:]) / n if len(xs) >= n else None


def rsi14(xs):
    if len(xs) < 15:
        return None
    gains = losses = 0.0
    for a, b in zip(xs[-15:-1], xs[-14:]):
        ch = b - a
        gains += max(ch, 0)
        losses += max(-ch, 0)
    if losses == 0:
        return 100.0
    rs = (gains / 14) / (losses / 14)
    return 100 - 100 / (1 + rs)


def load_holdings():
    rows = []
    raw = os.environ.get("WATCH_HOLDINGS_CSV", "").strip()
    if raw:
        import io
        f = io.StringIO(raw)
    else:
        f = open(HOLDINGS, newline="")
    with f:
        for r in csv.DictReader(f):
            rows.append({
                "name": r["name"], "shares": int(r["shares"]) if r.get("shares") else None,
                "sym": r["nse_symbol"].strip().upper(),
                "avg": float(r["avg_buy_price_est"]) if r.get("avg_buy_price_est") else None,
            })
    return rows


def load_state():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {"meta": {}, "stocks": {}}


def save_state(state):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE)


def yahoo_batch(syms):
    """{sym: [[date, close], ...]} for 1y via yfinance in one request, or {}."""
    try:
        import yfinance as yf
    except Exception:
        return {}
    out = {}
    try:
        tick = {f"{s}.NS": s for s in syms}
        df = yf.download(list(tick), period="1y", interval="1d", group_by="ticker",
                         auto_adjust=False, progress=False, threads=True)
        for t, s in tick.items():
            try:
                col = df[t]["Close"] if len(tick) > 1 else df["Close"]
                rows = [[d.date().isoformat(), round(float(c), 2)]
                        for d, c in col.dropna().items()]
                if rows:
                    out[s] = rows
            except Exception:
                continue
    except Exception:
        return {}
    return out


def drop_live_bar(rows):
    """Drop today's bar if the market has not closed yet (it is intraday)."""
    now = dt.datetime.now(IST)
    if rows and rows[-1][0] == now.date().isoformat() and now.time() < dt.time(15, 40):
        return rows[:-1]
    return rows


def try_yahoo(sym: str):
    """[(date, close)] for 1y, or None if Yahoo is unreachable."""
    try:
        d = fetch_json(YAHOO.format(sym=sym.replace("&", "%26")), timeout=8)
        res = d["chart"]["result"][0]
        ts, cl = res["timestamp"], res["indicators"]["quote"][0]["close"]
        out = []
        for t, c in zip(ts, cl):
            if c is not None:
                out.append([dt.datetime.fromtimestamp(t, IST).date().isoformat(), round(c, 2)])
        return out or None
    except Exception:
        return None


# ---- evaluation -------------------------------------------------------------
def evaluate(h, st, q, pick, avoid, news):
    """Return (signal, reason, events[]) for one holding."""
    sym, avg = h["sym"], h["avg"]
    closes = [c for _, c in st["closes"]]
    price = q["price"]
    day = q.get("change_pct") or 0.0
    pnl = (price / avg - 1) * 100 if avg else None
    hist = len(closes)
    hi52 = max(closes[-250:]) if hist else price
    s50, s200, rsi = sma(closes, 50), sma(closes, 200), rsi14(closes)
    ind = (pick or {}).get("indicators") or {}
    p_rsi = ind.get("rsi") if ind.get("rsi") is not None else rsi
    p_w52 = ind.get("week52_pct")
    events = []

    if abs(day) >= BIG_MOVE_PCT:
        events.append(f"moved {day:+.1f}% today to ₹{price:,.2f}")
    # store's ticker tagging is loose; require the stock to be named in the title
    key = h["name"].split()[0].split("(")[0].lower()
    bad = [n for n in news if sym in (n.get("matched_tickers") or [])
           and (n.get("sentiment_score") or 0) < 0
           and (sym.lower() in n.get("title", "").lower() or (len(key) > 3 and key in n.get("title", "").lower()))]
    if bad:
        events.append(f"negative news: \"{bad[0]['title'][:90]}\"")
    prev_hi = st.get("high_close")
    # new 52-week closing high: needs ~a year of history (Yahoo) to mean anything
    prior = closes[-251:-1] if closes and closes[-1] == price else closes[-250:]
    if hist >= 200 and prior and price > max(prior) and pnl is not None and pnl > 0:
        events.append(f"new 52-week closing high ₹{price:,.2f}")

    # 1. stop-loss from the store (scored stocks)
    if pick and pick.get("stop_loss") and price <= pick["stop_loss"]:
        return "STOP", f"closed ₹{price:,.2f} at/below InvestIQ stop ₹{pick['stop_loss']:,.2f}", events
    # 2. avoid list — only when the reason actually describes weakness
    if avoid and any(w in (avoid.get("reason") or "").lower() for w in WEAK_WORDS):
        return "AVOID", f"on InvestIQ avoid list: {avoid['reason']}", events
    # 3. broken stock vs normal dip
    if pnl is not None and pnl <= BROKEN_PNL_PCT:
        if s200 and s50 and price < s200 and s50 < s200:
            return "BROKEN", f"{pnl:.0f}% down and below falling 200-day average", events
        if bad and day <= -3:
            return "BROKEN", f"{pnl:.0f}% down, fell {day:.1f}% today on negative news", events
    # 4. peak — lock in profit
    if pnl is not None and pnl > 0 and p_rsi is not None:
        near = (abs(p_w52) <= PEAK_NEAR_HIGH_PCT) if p_w52 is not None else (
            hist >= 200 and price >= hi52 * (1 - PEAK_NEAR_HIGH_PCT / 100))
        if near and p_rsi >= PEAK_RSI:
            return "BOOK_PROFIT", f"at 52-week high with RSI {p_rsi:.0f}, up {pnl:.0f}%", events
        if pick and pick.get("target_price") and price >= pick["target_price"] and p_rsi >= TARGET_RSI:
            return "BOOK_PROFIT", f"target ₹{pick['target_price']:,.0f} hit, RSI {p_rsi:.0f}", events
    # 5. trailing stop — only protects gains already made
    run_hi = max(prev_hi or price, price)
    if avg and run_hi > avg and price <= run_hi * (1 - TRAIL_PCT / 100):
        give = (run_hi - price) / run_hi * 100
        return "TRAIL_STOP", f"{give:.0f}% off its closing high ₹{run_hi:,.2f}, still {pnl:+.0f}%", events
    # 6. target hit without overbought RSI -> trim
    if pick and pick.get("target_price") and price >= pick["target_price"]:
        share = "20–30%" if sym in NIFTY_100 else "30–50%"
        return "TRIM", f"target ₹{pick['target_price']:,.0f} hit, trim {share}", events
    return "HOLD", "", events


def weekly_review(rows):
    lines = ["", "Weekly review: weakest holdings"]
    weak = sorted([r for r in rows if r["pnl"] is not None], key=lambda r: r["pnl"])[:10]
    for r in weak:
        trend = "" if r["below200"] is None else (", below 200-day avg" if r["below200"] else ", above 200-day avg")
        flag = " · cut-loss candidate" if r["pnl"] <= CUT_LOSS_PCT and not r["scored"] else ""
        lines.append(f"- {r['name']}: {r['pnl']:+.1f}%{trend}{flag}")
    return lines


def write_latest(session, text, status):
    now = dt.datetime.now(IST).isoformat(timespec="seconds")
    body = text if text else "Nothing to report."
    with open(os.path.join(REPORTS, "latest.md"), "w") as f:
        f.write(f"Session: {session}\nGenerated: {now}\nStatus: {status}\n\n{body}\n")


def main(argv):
    dry = "--dry-run" in argv
    force_weekly = "--weekly" in argv
    os.makedirs(REPORTS, exist_ok=True)

    quotes = fetch_json(f"{STORE}/quotes.json")
    preds = fetch_json(f"{STORE}/predictions.json")
    try:
        news_all = fetch_json(f"{STORE}/news_cache.json").get("items", [])
    except Exception:
        news_all = []
    store_session = session_for(quotes["generated_at"])
    cutoff = dt.datetime.now(dt.timezone.utc).timestamp() - NEWS_HOURS * 3600
    news = [n for n in news_all if (n.get("published_ts") or 0) >= cutoff]

    state = load_state()
    meta = state.setdefault("meta", {})
    first_run = not state.get("stocks")
    qmap = quotes.get("quotes", {})
    picks = {p["symbol"]: p for p in preds.get("top_picks", [])}
    avoid = {a["symbol"]: a for a in preds.get("avoid", [])}
    if not os.environ.get("WATCH_HOLDINGS_CSV", "").strip() and not os.path.exists(HOLDINGS):
        msg = "No portfolio file found, so nothing was checked."
        print(msg)
        if not dry:
            write_latest(store_session, msg, "no holdings")
        return 1
    holdings = load_holdings()
    syms = [h["sym"] for h in holdings if h["sym"] and h["sym"] != "?"]

    # Yahoo history for every holding: batch first, then per-ticker HTTP
    yahoo = {s: drop_live_bar(r) for s, r in yahoo_batch(syms).items()}
    misses = 0
    for s in syms:
        if s in yahoo or misses >= 3:
            continue
        r = try_yahoo(s)
        if r:
            yahoo[s] = drop_live_bar(r)
        else:
            misses += 1
    yahoo = {s: r for s, r in yahoo.items() if r}
    yahoo_ok = bool(yahoo)

    # The session is the newest close we can see: Yahoo when reachable, else the store
    session = store_session
    if yahoo_ok:
        last = max(dt.date.fromisoformat(r[-1][0]) for r in yahoo.values())
        session = max(session, last)
    # A session counts as done only once every holding had its close. A retry
    # later the same day processes just the holdings that were still missing
    # and adds their lines to the session's report.
    retry = meta.get("last_session") == session.isoformat() and not dry
    if retry and "session_done" not in meta:
        # saved before retries existed: done = holdings whose saved closes reach this session
        meta["session_done"] = [s for s in syms
                                if (state["stocks"].get(s) or {}).get("closes")
                                and state["stocks"][s]["closes"][-1][0] == session.isoformat()]
    done = set(meta.get("session_done") or []) if retry else set()
    if retry and all(s in done for s in syms):
        print(f"No new session since {session} (market closed or no fresh prices). Nothing to report.")
        return 0

    failed, stale, unknown = [], [], []
    changes = [tuple(c) for c in meta.get("session_changes", [])] if retry else []
    review_rows = list(meta.get("session_review", [])) if retry else []
    counts = {}
    for h in holdings:
        sym = h["sym"]
        if not sym or sym == "?":
            unknown.append(h["name"])
            continue
        if sym in done:
            continue
        st = state["stocks"].setdefault(sym, {"closes": [], "high_close": None,
                                             "signal": None, "since": None, "source": None})
        yh = yahoo.get(sym)
        if yh and yh[-1][0] == session.isoformat():
            prev = yh[-2][1] if len(yh) > 1 else None
            q = {"price": yh[-1][1],
                 "change_pct": round((yh[-1][1] / prev - 1) * 100, 2) if prev else 0.0}
            st["closes"], st["source"] = yh[-MAX_HISTORY:], "yahoo"
        elif store_session == session and (qmap.get(sym) or {}).get("price"):
            q = qmap[sym]
            if not st["closes"] or st["closes"][-1][0] < session.isoformat():
                st["closes"].append([session.isoformat(), q["price"]])
            elif st["closes"][-1][0] == session.isoformat():
                st["closes"][-1][1] = q["price"]
            st["closes"] = st["closes"][-MAX_HISTORY:]
            st["source"] = "store"
        elif yh or qmap.get(sym):
            stale.append(sym)  # no close for this session yet: retry later
            continue
        else:
            failed.append(sym)  # no price anywhere yet: also retried later
            continue
        done.add(sym)

        sig, why, events = evaluate(h, st, q, picks.get(sym), avoid.get(sym), news)
        st["high_close"] = max(st["high_close"] or 0, q["price"])
        counts[sig] = counts.get(sig, 0) + 1
        prev = st.get("signal")
        if sig != prev:
            if not (first_run and sig == "HOLD"):
                was = f" (was {prev})" if prev else ""
                changes.append((SEVERITY.get(sig, 9), f"- {h['name']}: {sig}{was} — {why or 'back to normal'}"))
            st["signal"], st["since"] = sig, session.isoformat()
        for e in events:
            changes.append((8, f"- {h['name']}: {e}"))
        closes = [c for _, c in st["closes"]]
        s200 = sma(closes, 200)
        review_rows.append({"name": h["name"],
                            "pnl": (q["price"] / h["avg"] - 1) * 100 if h["avg"] else None,
                            "below200": (q["price"] < s200) if s200 else None,
                            "scored": sym in picks})

    # store sanity: avoid entries whose reason reads bullish
    odd = [f"{a['symbol']} ('{a.get('reason')}')" for s, a in avoid.items()
           if any(h["sym"] == s for h in holdings)
           and not any(w in (a.get("reason") or "").lower() for w in WEAK_WORDS)]

    out = []
    head = "baseline" if first_run else "changes"
    if changes:
        out.append(f"Stock watch {session} — {len(changes)} {head}")
        out += [line for _, line in sorted(changes, key=lambda x: x[0])]
    is_week_end = session.weekday() == 4 or not is_trading_day(session + dt.timedelta(days=1)) and \
        not is_trading_day(session + dt.timedelta(days=2))
    if force_weekly or is_week_end or first_run:
        out += weekly_review(review_rows)
    notes = []
    standing = first_run or force_weekly or is_week_end  # repeat standing notes weekly only
    if unknown and standing:
        notes.append(f"not watched (name unknown): {', '.join(unknown)}")
    if failed:
        notes.append(f"no price found: {', '.join(failed)}")
    if stale:
        notes.append(f"no close for {session} yet: {', '.join(stale)}")
    if odd and standing:
        notes.append(f"ignored bullish-reason avoid entries: {', '.join(odd)}")
    if first_run:
        hist_src = f"Yahoo 1y for {len(yahoo)}/{len(syms)}" if yahoo_ok else "store only, building from today"
        notes.append(f"history: {hist_src}; signals today: " +
                     ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if out and notes:
        out += ["", "Notes: " + "; ".join(notes)]
    elif notes and first_run:
        out = ["Notes: " + "; ".join(notes)]

    text = "\n".join(out)
    if text:
        print(text)
    if not dry:
        meta.update(last_session=session.isoformat(),
                    last_run=dt.datetime.now(IST).isoformat(timespec="seconds"),
                    history_source="yahoo" if yahoo_ok else "store",
                    session_done=sorted(done), session_changes=[list(c) for c in changes],
                    session_review=review_rows)
        save_state(state)
        with open(os.path.join(REPORTS, f"{session}.md"), "w") as f:
            f.write(text + "\n" if text else "No changes.\n")
        write_latest(session, text, "ok" if done else "no prices")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
