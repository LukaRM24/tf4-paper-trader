"""
TF4-VTR-CHAMP — Zero-Cost Cloud Paper Trading Engine ($1,000 Ledger + Live Alpaca Mirror)
=========================================================================================
100% FREE on GitHub Actions + GitHub Pages ($0/month, laptop can stay OFF forever!).

Upgrade Highlights:
  1. Hourly Live Updates during US market hours (09:35–16:30 NY): refreshes live prices,
     unrealized P&L, live VIX/VIX3M, and live Alpaca Paper balance on index.html!
  2. Strict Daily-Close Signal Discipline: intraday runs NEVER fire midday noise — new
     TF4-VTR-CHAMP entries/exits strictly evaluate completed NY closes (>= 16:10 NY)!
  3. Live Server-Side Alpaca GTC 3xADR Stop-Loss Orders: arms resting GTC stop orders
     directly on Alpaca's exchange servers so stops are watched every millisecond 24/7!
  4. Reg-T Overnight Margin Guard (1.85x total cap) + Flip-Safe Reconciliation.
"""
import argparse
import html as html_lib
import json
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(PAPER_DIR, "paper_state.json")
TRADES_CSV = os.path.join(PAPER_DIR, "paper_trades.csv")
EQUITY_CSV = os.path.join(PAPER_DIR, "paper_equity.csv")
INTRADAY_CSV = os.path.join(PAPER_DIR, "paper_intraday.csv")
DASH_HTML = os.path.join(PAPER_DIR, "paper_dashboard.html")
INDEX_HTML = os.path.join(PAPER_DIR, "index.html")

YAHOO_SYMBOLS = {
    "VIX": "^VIX", "VIX3M": "^VIX3M",
    "SPY": "SPY", "QQQ": "QQQ",
    "GC": "GC=F", "SI": "SI=F",
    "GLD": "GLD", "SLV": "SLV",
    "TLT": "TLT",
}
# Ledger & 24/5 Metals: GOLD/SILVER track true 24/5 COMEX Futures (GC=F, SI=F);
# Equities (SPX/NSX) stay tied to US session ETFs (SPY, QQQ).
ASSET_TO_PROXY = {"SPX": "SPY", "NSX": "QQQ", "GOLD": "GC", "SILVER": "SI"}
ALPACA_PROXY = {"SPX": "SPY", "NSX": "QQQ", "GOLD": "GLD", "SILVER": "SLV"}
DISPLAY_TICKER = {"SPX": "SPY·US", "NSX": "QQQ·US", "GOLD": "GC=F·24/5", "SILVER": "SI=F·24/5"}
METALS_245 = ("GOLD", "SILVER")
MIN_NOTIONAL = {"SPX": 50.0, "NSX": 50.0, "GOLD": 20.0, "SILVER": 20.0}

ONE_WAY_COST = 0.00025   # 1.5 bps comm + 1.0 bps spread
STOP_SLIP = 0.00015      # extra 1.5 bps stop slippage
ANN_ROLL = 0.005         # 0.5%/yr institutional roll drag
NY_TZ = ZoneInfo("America/New_York")
TR_TZ = ZoneInfo("Europe/Istanbul")


def fetch_yahoo_daily(symbol: str, range_str: str = "2y") -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range={range_str}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    res = data["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    dt = pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
    df = pd.DataFrame({"o": q["open"], "h": q["high"], "l": q["low"], "c": q["close"]}, index=dt)
    return df[~df.index.duplicated(keep="last")].dropna()


def fetch_yahoo_live_quote_meta(symbol: str, fallback_px: float) -> tuple[float, float, float, int]:
    """Fetch true live 24/5 (or regular-session) quote + recent 5m high/low + regularMarketTime."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=5m&range=2d&includePrePost=false"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        res = data["chart"]["result"][0]
        meta = res.get("meta", {})
        rmp = meta.get("regularMarketPrice")
        rmt = int(meta.get("regularMarketTime") or 0)
        q = res["indicators"]["quote"][0]
        closes = [float(x) for x in q.get("close", []) if x is not None]
        highs = [float(x) for x in q.get("high", [])[-12:] if x is not None]
        lows = [float(x) for x in q.get("low", [])[-12:] if x is not None]
        px = float(rmp) if rmp is not None else (closes[-1] if closes else fallback_px)
        hi = max(highs + [px]) if highs else px
        lo = min(lows + [px]) if lows else px
        return px, hi, lo, rmt
    except Exception:
        return fallback_px, fallback_px, fallback_px, 0


def fetch_yahoo_live_quote(symbol: str, fallback_px: float) -> tuple[float, float, float]:
    px, hi, lo, _ = fetch_yahoo_live_quote_meta(symbol, fallback_px)
    return px, hi, lo


def _is_us_vix3m_live(now_ny: datetime, vix_ts: int, vix3m_ts: int) -> bool:
    """True only when US regular options hours (09:30–16:15 NY) are active AND ^VIX/^VIX3M print together."""
    if now_ny.weekday() >= 5:
        return False
    hm = (now_ny.hour, now_ny.minute)
    if not ((9, 30) <= hm <= (16, 15)):
        return False
    if vix_ts <= 0 or vix3m_ts <= 0:
        return False
    # Guard against US holidays / stale VIX3M feed: both quotes must be within 20 min of each other & fresh today
    if abs(vix_ts - vix3m_ts) > 1200:
        return False
    v3_ny = datetime.fromtimestamp(vix3m_ts, tz=timezone.utc).astimezone(NY_TZ)
    return v3_ny.date() == now_ny.date()


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "strategy": "TF4-VTR-CHAMP (Trial N=11)",
        "start_capital": 1000.0,
        "cash": 1000.0,
        "equity": 1000.0,
        "peak_equity": 1000.0,
        "last_date": None,
        "cur_state": {"SPX": 0, "NSX": 0, "GOLD": 0, "SILVER": 0},
        "positions": {},
        "total_trades": 0,
        "wins": 0,
        "realized_pnl": 0.0,
        "total_fees": 0.0,
        "history_events": [],
    }


def save_state(st: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)


def append_trade_csv(tr: dict):
    cols = ["trade_id", "asset", "proxy", "side", "entry_date", "exit_date", "entry_px", "exit_px",
            "qty", "notional", "gross_pnl", "fees", "roll", "net_pnl", "roi_pct", "exit_reason", "exit_detail"]
    tr_out = dict(tr)
    tr_out.setdefault("exit_detail", "")
    if os.path.exists(TRADES_CSV):
        df = pd.read_csv(TRADES_CSV)
        if "exit_detail" not in df.columns:
            df["exit_detail"] = ""
        df = pd.concat([df, pd.DataFrame([tr_out])], ignore_index=True)
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        df[cols].to_csv(TRADES_CSV, index=False)
    else:
        pd.DataFrame([tr_out])[cols].to_csv(TRADES_CSV, index=False)


def _explain_tf4_regime_exit(
    asset: str, prev_side: int, new_side: int, entry_reason: str, new_reason: str,
    px: float, s50: float, s200: float, m5: float, m20: float, nsx20: float,
    vr: float, vix_val: float, v20_val: float, tlt_20d: float, regime: str,
    gross: float, fees_tot: float, roll: float, net: float
) -> str:
    prev_lbl = "LONG" if prev_side > 0 else "SHORT"
    new_lbl = "LONG" if new_side > 0 else ("SHORT" if new_side < 0 else "FLAT")
    d200_pct = (px / s200 - 1.0) * 100.0 if s200 > 0 else 0.0
    d50_pct = (px / s50 - 1.0) * 100.0 if s50 > 0 else 0.0
    causes = []
    if asset in ("SPX", "NSX"):
        if prev_side == -1 and new_side == 0:
            if vr < 0.90:
                causes.append(f"VIX/3M fell to {vr:.4f} < 0.90 (DEEP_CONTANGO)")
            else:
                if px > s200:
                    causes.append(f"Price reclaimed 200d SMA (${px:.2f} > ${s200:.2f}, {d200_pct:+.2f}%)")
                if vr < 1.00 and vix_val <= v20_val:
                    causes.append(f"VIX cooled <= 20d MA ({vix_val:.2f} <= {v20_val:.2f}, {vix_val - v20_val:+.2f})")
                if asset == "NSX" and tlt_20d >= -0.02:
                    causes.append(f"TLT 20d recovered to {tlt_20d*100:+.2f}% (>= -2.0% rate-shock gate)")
        elif prev_side == 1 and new_side == 0:
            if vr >= 0.90:
                causes.append(f"VIX/3M = {vr:.4f} ({regime}, out of DEEP_CONTANGO)")
            if m5 >= -0.020:
                causes.append(f"5d ret = {m5*100:+.2f}% (no longer < -2.0% flush/spring)")
        else:
            causes.append(f"Signal reversed directly to {new_lbl} ({new_reason}) at VIX/3M {vr:.4f} ({regime})")
    else:
        if vr < 0.90:
            causes.append(
                f"VIX/3M dropped to {vr:.4f} < 0.90 (DEEP_CONTANGO); vs 50d SMA {d50_pct:+.2f}%, 20d {m20*100:+.2f}% vs NSX {nsx20*100:+.2f}%, 5d {m5*100:+.2f}%"
            )
        elif vr >= 1.00 and asset == "SILVER":
            causes.append(f"VIX/3M hit {vr:.4f} >= 1.00 (PANIC_BACKWARDATION -> SILVER flips SHORT)")
        else:
            causes.append(f"Regime/signal flipped to {new_lbl} ({new_reason}) at VIX/3M {vr:.4f} ({regime})")
    cause_txt = "; ".join(causes) if causes else f"Target state changed to {new_lbl} ({new_reason})"
    if asset in ("SPX", "NSX"):
        snap = (
            f"VIX/3M={vr:.4f} ({regime}), VIX={vix_val:.2f} vs 20MA={v20_val:.2f}, "
            f"Px=${px:.2f} vs 200d=${s200:.2f} ({d200_pct:+.2f}%), 5d={m5*100:+.2f}%, TLT20d={tlt_20d*100:+.2f}%"
        )
    else:
        snap = (
            f"VIX/3M={vr:.4f} ({regime}), Px=${px:.2f} vs 50d=${s50:.2f} ({d50_pct:+.2f}%), "
            f"20d={m20*100:+.2f}% vs NSX={nsx20*100:+.2f}%, 5d={m5*100:+.2f}%"
        )
    return (
        f"Flip: {prev_lbl} -> {new_lbl} ({new_reason}) | "
        f"Cause: {cause_txt} | "
        f"Entry Setup: {entry_reason} | "
        f"Close Snapshot: {snap} | "
        f"P&L: Gross ${gross:+.2f}, Fees -${fees_tot:.2f}, Roll -${roll:.2f}, Net ${net:+.2f}"
    )


def _next_tf4_decision_dt(now_utc: datetime, last_date: str | None) -> tuple[str, str]:
    now_ny = now_utc.astimezone(NY_TZ)
    d = now_ny.date()
    cand = datetime(d.year, d.month, d.day, 16, 35, 0, tzinfo=NY_TZ)
    already_done_today = bool(last_date and last_date == d.strftime("%Y-%m-%d"))
    if d.weekday() >= 5 or cand <= now_ny or already_done_today:
        d = d + timedelta(days=1)
        while d.weekday() >= 5:
            d = d + timedelta(days=1)
        cand = datetime(d.year, d.month, d.day, 16, 35, 0, tzinfo=NY_TZ)
    cand_utc = cand.astimezone(timezone.utc)
    cand_trt = cand.astimezone(TR_TZ)
    return cand_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), cand_trt.strftime("%a %H:%M TRT")


def _format_exit_detail_bubble(title: str, detail_str: str, fallback_str: str) -> str:
    raw = str(detail_str).strip() if (detail_str is not None and str(detail_str).strip() and str(detail_str).strip().lower() != "nan") else fallback_str
    parts = [p.strip() for p in raw.split("|") if p.strip()]
    lines_html = ""
    for p in parts:
        if ":" in p:
            k, v = p.split(":", 1)
            lines_html += f"<div class='xr-line'><span class='xr-k'>{html_lib.escape(k.strip())}:</span> <span class='xr-v'>{html_lib.escape(v.strip())}</span></div>"
        else:
            lines_html += f"<div class='xr-line'>{html_lib.escape(p)}</div>"
    return (
        f"<div class='xr-bubble'>"
        f"<div class='xr-hdr'><span>ⓘ Exit Breakdown — <b>{html_lib.escape(title)}</b></span>"
        f"<button type='button' class='xr-close' onclick='closeExitInfo(this)'>✕</button></div>"
        f"{lines_html}</div>"
    )


def append_equity_csv(row: dict):
    cols = ["date", "equity", "cash", "upnl", "drawdown_pct", "gross_lev", "vix", "vix3m", "vix_ratio", "regime"]
    if os.path.exists(EQUITY_CSV):
        df = pd.read_csv(EQUITY_CSV)
        df = df[df["date"] != row["date"]]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df[cols].to_csv(EQUITY_CSV, index=False)


def alpaca_req(method: str, path: str, body=None):
    key = os.environ.get("ALPACA_API_KEY", "").strip()
    sec = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    if not key or not sec:
        return 0, None
    base = "https://paper-api.alpaca.markets/v2"
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "Content-Type": "application/json"}
    data = json.dumps(body).encode("utf-8") if body is not None else None
    r = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            txt = resp.read().decode("utf-8")
            return resp.status, (json.loads(txt) if txt else {})
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def sync_alpaca_paper(asset: str, side_int: int, target_lev: float, px_now: float, stop_px: float, ledger_eq: float):
    """
    Reconcile Alpaca Paper position + arm live server-side GTC 3xADR stop-loss order!
    Uses a $10,000 base allocation (exact 10x your $1,000 ledger, capped at actual Alpaca equity)
    so ETF shorting meets the $2,000 Reg-T floor without using $100,000.
    """
    sym = ALPACA_PROXY[asset]
    ac_code, ac_data = alpaca_req("GET", "/account")
    if ac_code != 200 or not isinstance(ac_data, dict):
        return f"Alpaca auth/account error: HTTP {ac_code}", None
    alp_eq = float(ac_data.get("equity", 0.0))
    # Cap Alpaca trading capital to 10x your $1k ledger (~$10,000 start) instead of $100,000!
    trade_eq = min(alp_eq, max(2500.0, ledger_eq * 10.0))

    p_code, p_data = alpaca_req("GET", f"/positions/{sym}")
    cur_qty = 0
    if p_code == 200 and isinstance(p_data, dict):
        q_abs = int(round(abs(float(p_data.get("qty", 0.0)))))
        cur_qty = -q_abs if p_data.get("side") == "short" else q_abs

    o_code, o_list = alpaca_req("GET", f"/orders?status=open&symbols={sym}")
    open_orders = o_list if (o_code == 200 and isinstance(o_list, list)) else []
    existing_stops = [o for o in open_orders if o.get("type") == "stop"]
    pending_entries = [o for o in open_orders if o.get("type") == "market"]

    alp_lev = min(target_lev, 1.5) if side_int != 0 else 0.0
    target_qty = int(round((trade_eq * alp_lev) / max(px_now, 1.0))) * side_int if side_int != 0 else 0

    def _has_queued_close() -> bool:
        if cur_qty == 0:
            return False
        close_side = "buy" if cur_qty < 0 else "sell"
        return any(
            str(o.get("side", "")).lower() == close_side
            and int(round(abs(float(o.get("qty", 0.0) or 0.0)))) == abs(cur_qty)
            for o in pending_entries
        )

    # 1. Target is FLAT -> cancel all orders & close any open position (avoid overnight re-cancel churn!)
    if target_qty == 0:
        if cur_qty != 0 and _has_queued_close():
            return f"Alpaca {sym}: Close order already queued for open bell ({cur_qty} sh -> FLAT)", ac_data
        for od in open_orders:
            alpaca_req("DELETE", f"/orders/{od['id']}")
        if cur_qty != 0:
            c_code, _ = alpaca_req("DELETE", f"/positions/{sym}")
            return f"Alpaca {sym}: CLOSING {cur_qty} sh -> FLAT (HTTP {c_code})", ac_data
        return f"Alpaca {sym}: FLAT (0 sh)", ac_data

    # 2. Crossing zero (Long <-> Short flip) -> cancel orders & close old leg first
    if cur_qty != 0 and ((cur_qty > 0 and target_qty < 0) or (cur_qty < 0 and target_qty > 0)):
        if _has_queued_close():
            return f"Alpaca {sym}: Flip step 1 close already queued ({cur_qty} sh); next run after fill opens {target_qty} sh", ac_data
        for od in open_orders:
            alpaca_req("DELETE", f"/orders/{od['id']}")
        c_code, _ = alpaca_req("DELETE", f"/positions/{sym}")
        return f"Alpaca {sym}: Flip step 1 — closing {cur_qty} sh (HTTP {c_code}); next run opens {target_qty} sh", ac_data

    # 3. Position already open in the right direction (within 5% share tolerance) -> verify resting GTC Stop!
    if cur_qty != 0 and abs(cur_qty - target_qty) <= max(1, int(abs(target_qty) * 0.05)):
        stop_side = "sell" if cur_qty > 0 else "buy"
        desired_sp = round(stop_px, 2)
        has_valid_stop = any(
            abs(float(o.get("stop_price", 0.0)) - desired_sp) / max(desired_sp, 1.0) < 0.015
            and int(round(float(o.get("qty", 0.0)))) == abs(cur_qty)
            for o in existing_stops
        )
        if has_valid_stop:
            return f"Alpaca {sym}: Holding {cur_qty} sh · GTC Stop LIVE @ ${desired_sp:.2f}", ac_data
        # Replace stale/missing stop with exact GTC server-side stop!
        for od in existing_stops:
            alpaca_req("DELETE", f"/orders/{od['id']}")
        sc, sr = alpaca_req("POST", "/orders", {
            "symbol": sym, "qty": str(abs(cur_qty)), "side": stop_side,
            "type": "stop", "time_in_force": "gtc", "stop_price": f"{desired_sp:.2f}",
        })
        return f"Alpaca {sym}: Holding {cur_qty} sh · Armed GTC Stop @ ${desired_sp:.2f} (HTTP {sc})", ac_data

    # 4. If a market entry is already queued (e.g. after-hours pending open), don't duplicate
    if pending_entries:
        return f"Alpaca {sym}: Entry order already queued for open bell ({len(pending_entries)} open)", ac_data

    # 5. Open / adjust position -> use OTO (One-Triggers-Other) to attach stop atomically on fresh entry!
    for od in open_orders:
        alpaca_req("DELETE", f"/orders/{od['id']}")
    delta = target_qty - cur_qty
    side_str = "buy" if delta > 0 else "sell"
    desired_sp = round(stop_px, 2)

    if cur_qty == 0 and desired_sp > 0:
        code, resp = alpaca_req("POST", "/orders", {
            "symbol": sym, "qty": str(abs(delta)), "side": side_str,
            "type": "market", "time_in_force": "day",
            "order_class": "oto", "stop_loss": {"stop_price": f"{desired_sp:.2f}"},
        })
        if code < 300:
            return f"Alpaca {sym} OTO {side_str.upper()} {abs(delta)} sh + Stop @ ${desired_sp:.2f}: HTTP {code}", ac_data

    # Fallback / trim market order + immediately arm GTC stop after 2s fill pause
    code, resp = alpaca_req("POST", "/orders", {
        "symbol": sym, "qty": str(abs(delta)), "side": side_str,
        "type": "market", "time_in_force": "day",
    })
    if code >= 300:
        return f"Alpaca {sym} {side_str.upper()} {abs(delta)} sh FAILED: HTTP {code} {str(resp)[:140]}", ac_data
    stop_note = ""
    if desired_sp > 0 and target_qty != 0:
        time.sleep(2)
        stop_side = "sell" if target_qty > 0 else "buy"
        sc, _ = alpaca_req("POST", "/orders", {
            "symbol": sym, "qty": str(abs(target_qty)), "side": stop_side,
            "type": "stop", "time_in_force": "gtc", "stop_price": f"{desired_sp:.2f}",
        })
        stop_note = f" + GTC Stop @ ${desired_sp:.2f} (HTTP {sc})"
    return f"Alpaca {sym} {side_str.upper()} {abs(delta)} sh -> {target_qty} sh @ {alp_lev:.2f}x ($10k base): HTTP {code}{stop_note}", ac_data


def fetch_alpaca_snapshot(sync_msgs: dict, ac_data: dict) -> dict:
    """Fetch read-only live Alpaca positions & open GTC stop orders for dashboard/state persistence."""
    ts_trt = datetime.now(timezone.utc).astimezone(TR_TZ).strftime("%Y-%m-%d %H:%M TRT")
    snap = {
        "updated_trt": ts_trt,
        "equity": float(ac_data.get("equity", 0.0)),
        "last_equity": float(ac_data.get("last_equity", ac_data.get("equity", 0.0))),
        "buying_power": float(ac_data.get("buying_power", 0.0)),
        "positions": {},
        "stops": {},
        "pending_orders": {},
        "sync_msgs": dict(sync_msgs),
    }
    p_code, p_list = alpaca_req("GET", "/positions")
    if p_code == 200 and isinstance(p_list, list):
        for p in p_list:
            sym = str(p.get("symbol", "")).upper()
            if sym not in ("SPY", "QQQ", "GLD", "SLV"):
                continue
            q_abs = int(round(abs(float(p.get("qty", 0.0)))))
            is_short = str(p.get("side", "")).lower() == "short"
            snap["positions"][sym] = {
                "qty": -q_abs if is_short else q_abs,
                "side": "SHORT" if is_short else "LONG",
                "avg_entry": round(float(p.get("avg_entry_price", 0.0)), 4),
                "px": round(float(p.get("current_price", 0.0)), 4),
                "mkt_val": round(abs(float(p.get("market_value", 0.0))), 2),
                "upnl": round(float(p.get("unrealized_pl", 0.0)), 2),
                "upnl_pct": round(float(p.get("unrealized_plpc", 0.0)) * 100.0, 2),
            }
    o_code, o_list = alpaca_req("GET", "/orders?status=open&nested=true")
    if o_code == 200 and isinstance(o_list, list):
        def _record_order(od):
            sym = str(od.get("symbol", "")).upper()
            if sym not in ("SPY", "QQQ", "GLD", "SLV"):
                return
            otype = str(od.get("type", "")).lower()
            status = str(od.get("status", "")).lower()
            if otype == "stop" and od.get("stop_price") is not None:
                snap["stops"][sym] = {
                    "qty": int(round(abs(float(od.get("qty", 0.0) or 0.0)))),
                    "side": str(od.get("side", "")).lower(),
                    "stop_px": round(float(od.get("stop_price", 0.0)), 2),
                    "status": status,
                }
            elif otype in ("market", "limit"):
                snap["pending_orders"].setdefault(sym, []).append({
                    "type": otype,
                    "side": str(od.get("side", "")).lower(),
                    "qty": int(round(abs(float(od.get("qty", 0.0) or 0.0)))),
                    "status": status,
                })
            for leg in (od.get("legs") or []):
                if isinstance(leg, dict):
                    _record_order(leg)
        for od in o_list:
            if isinstance(od, dict):
                _record_order(od)
    return snap


def send_discord_alert(msg: str):
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        return
    try:
        data = json.dumps({"content": msg[:1900]}).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "User-Agent": "TF4-Paper/1.0"})
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def append_intraday_csv(ts_trt: str, equity: float, vix_ratio: float):
    cols = ["ts_trt", "equity", "vix_ratio"]
    eq_r = round(equity, 2)
    vr_r = round(vix_ratio, 4)
    if os.path.exists(INTRADAY_CSV):
        df = pd.read_csv(INTRADAY_CSV)
        # Avoid spamming identical flat bars when all markets are closed (e.g., weekends)
        if len(df) >= 2:
            last_eq = round(float(df["equity"].iloc[-1]), 2)
            last_vr = round(float(df["vix_ratio"].iloc[-1]), 4)
            prev_eq = round(float(df["equity"].iloc[-2]), 2)
            prev_vr = round(float(df["vix_ratio"].iloc[-2]), 4)
            if last_eq == eq_r and last_vr == vr_r and prev_eq == eq_r and prev_vr == vr_r:
                df.iloc[-1, df.columns.get_loc("ts_trt")] = ts_trt
                df[cols].to_csv(INTRADAY_CSV, index=False)
                return
        df = pd.concat([df, pd.DataFrame([{"ts_trt": ts_trt, "equity": eq_r, "vix_ratio": vr_r}])], ignore_index=True)
        df = df.tail(300)
    else:
        df = pd.DataFrame([
            {"ts_trt": "2026-11-30 19:26 TRT", "equity": 1000.00, "vix_ratio": 0.9816},
            {"ts_trt": ts_trt, "equity": eq_r, "vix_ratio": vr_r},
        ])
    df[cols].to_csv(INTRADAY_CSV, index=False)


def build_live_justifications(aligned, vix_s, vix3m_s, vix20_s, tlt20_s, last_i: int, live_px_map: dict = None, live_vix_val: float = None, live_vix3m_val: float = None) -> dict:
    """Compute exact live condition checklist & plain-English justification for all 4 sleeves."""
    live_px_map = live_px_map or {}
    vix_val = float(live_vix_val) if live_vix_val is not None else float(vix_s.iloc[last_i])
    vix3m_val = float(live_vix3m_val) if live_vix3m_val is not None else float(vix3m_s.iloc[last_i])
    vr = vix_val / vix3m_val
    v20_val = float(vix20_s.iloc[last_i])
    tlt_20d = float(tlt20_s.iloc[last_i])
    qqq_c = aligned["QQQ"]["c"]
    nsx20 = float(qqq_c.iloc[last_i] / qqq_c.iloc[last_i - 20] - 1.0)

    out = {}
    for asset, proxy in ASSET_TO_PROXY.items():
        df_a = aligned[proxy].iloc[: last_i + 1]
        c = df_a["c"]
        px = float(live_px_map.get(asset, c.iloc[-1]))
        s50 = float(c.rolling(50, min_periods=50).mean().iloc[-1])
        s200 = float(c.rolling(200, min_periods=100).mean().iloc[-1])
        adr5 = float(np.clip(((df_a["h"] - df_a["l"]) / c).rolling(5, min_periods=5).mean().iloc[-1], 0.005, 0.12))
        m5 = float(px / c.iloc[-6] - 1.0)
        m20 = float(px / c.iloc[-21] - 1.0)
        gt50 = px > s50
        gt200 = px > s200

        if asset in ("SPX", "NSX"):
            if vr < 0.90:
                sig = "LONG"
                just = f"Deep Contango (VIX/3M {vr:.3f} < 0.90): positive-gamma equity drift."
                nxt = "Exits to FLAT if VIX/3M rises >= 0.90."
            elif vr < 1.00:
                if (not gt200) and (vix_val > v20_val):
                    if asset == "SPX" or tlt_20d < -0.02:
                        sig = "SHORT"
                        just = f"Hedge-Stress Bear: below 200d SMA (${s200:.1f}) & VIX ({vix_val:.1f}) > 20MA ({v20_val:.1f})."
                        nxt = "Exits if VIX drops < 20MA, price reclaims 200d SMA, or VIX/3M < 0.90."
                    else:
                        sig = "FLAT"
                        just = f"Below 200d SMA & rising VIX, but NSX short requires TLT 20d < -2.0% (now {tlt_20d*100:+.2f}%)."
                        nxt = "Shorts if TLT 20d drops < -2.0%; Longs if VIX/3M < 0.90."
                elif gt200 and m5 < -0.02:
                    sig = "LONG"
                    just = f"Hedge-Stress Bull Pullback Flush: above 200d SMA & 5d drop {m5*100:+.2f}% < -2.0%."
                    nxt = "Exits when 5d flush recovers (>= -2.0%) or VIX/3M shifts."
                else:
                    sig = "FLAT"
                    parts = []
                    if gt200:
                        parts.append(f"above 200d SMA (${s200:.1f} → no Bear Short)")
                    else:
                        parts.append(f"below 200d SMA (${s200:.1f}), but VIX ({vix_val:.1f}) < 20MA ({v20_val:.1f}) so fear is cooling (no Short)")
                    parts.append(f"5d ret is {m5*100:+.2f}% (needs < -2.0% for flush Long)")
                    just = f"Hedge-Stress ({vr:.3f}): equity capital rotated to Metals. " + "; ".join(parts) + "."
                    nxt = "Goes LONG if VIX/3M < 0.90 (or 5d < -2.0% > 200d); goes SHORT if < 200d & VIX > 20MA."
            else:
                if m5 < -0.02:
                    sig = "LONG"
                    just = f"Panic Backwardation ({vr:.3f} >= 1.00) Capitulation Spring: 5d ret {m5*100:+.2f}% < -2.0%."
                    nxt = "Exits when 5d flush recovers or 3xADR stop hits."
                elif (not gt200) and (asset == "SPX" or tlt_20d < -0.02):
                    sig = "SHORT"
                    just = f"Panic Structural Bear: below 200d SMA (${s200:.1f}) without -2% oversold flush."
                    nxt = "Exits if VIX/3M < 1.00 & VIX < 20MA, or flips Long on -2% flush."
                else:
                    sig = "FLAT"
                    just = f"Panic ({vr:.3f}) waiting: above 200d SMA & 5d ret {m5*100:+.2f}% (not < -2.0%)."
                    nxt = "Longs on 5d < -2.0% flush; Shorts if breaks < 200d SMA."
        else:
            if vr < 0.90:
                if (not gt50) and (m20 < nsx20):
                    sig = "SHORT"
                    just = f"Deep Contango ({vr:.3f} < 0.90): lagging metal (< 50d SMA ${s50:.1f} & 20d {m20*100:+.1f}% < NSX {nsx20*100:+.1f}%)."
                    nxt = "Exits/Flips LONG immediately if VIX/3M >= 0.90."
                elif asset == "GOLD" and m5 > 0.025 and m20 < nsx20:
                    sig = "SHORT"
                    just = f"Deep Contango GOLD Complacent Blow-Off: 5d spike {m5*100:+.2f}% > +2.5% while trailing NSX."
                    nxt = "Exits when 5d spike fades or VIX/3M >= 0.90."
                elif gt50 and m20 > nsx20 and m20 > 0.03:
                    sig = "LONG"
                    just = f"Deep Contango Secular Metal Leader: > 50d SMA & 20d {m20*100:+.1f}% beating NSX."
                    nxt = "Exits if drops < 50d SMA or trails NSX."
                else:
                    sig = "FLAT"
                    just = f"Deep Contango ({vr:.3f}) neutral: neither lagging short nor >+3% secular leader."
                    nxt = "Flips LONG immediately if VIX/3M >= 0.90."
            elif vr < 1.00:
                sig = "LONG"
                just = f"Hedge-Stress ({vr:.3f} in 0.90–1.00): Zero-Lag institutional bullion hedging surge (6.5% risk budget)."
                nxt = "Takes profit / exits immediately if VIX/3M closes < 0.90 (or SILVER flips SHORT if VIX/3M >= 1.00)."
            else:
                if asset == "SILVER":
                    sig = "SHORT"
                    just = f"Panic Backwardation ({vr:.3f} >= 1.00): Dash-for-cash industrial SILVER liquidation."
                    nxt = "Covers & flips LONG when VIX/3M cools below 1.00."
                else:
                    sig = "LONG"
                    just = f"Panic Backwardation ({vr:.3f} >= 1.00): Safe-haven GOLD bid."
                    nxt = "Holds through Stress & Panic; takes profit when VIX/3M drops < 0.90."

        # Build exact per-setup GO / NO condition checklists across all 3 regimes
        in_contango = vr < 0.90
        in_stress = (0.90 <= vr < 1.00)
        in_panic = vr >= 1.00
        vix_gt20 = vix_val > v20_val
        tlt_shock = tlt_20d < -0.02
        flush_5d = m5 < -0.02

        if asset in ("SPX", "NSX"):
            s_bear_checks = [
                ("0.90<=VIX/3M<1.00", in_stress),
                (f"Px<200d (${s200:.1f})", not gt200),
                (f"VIX({vix_val:.1f})>20MA({v20_val:.1f})", vix_gt20),
            ]
            p_bear_checks = [
                ("VIX/3M>=1.00", in_panic),
                (f"5d({m5*100:+.1f}%)>=-2%", not flush_5d),
                (f"Px<200d (${s200:.1f})", not gt200),
            ]
            if asset == "NSX":
                s_bear_checks.append((f"TLT20d({tlt_20d*100:+.1f}%)<-2%", tlt_shock))
                p_bear_checks.append((f"TLT20d({tlt_20d*100:+.1f}%)<-2%", tlt_shock))
            setups = [
                ("Contango", "LONG", "Equity Drift", [(f"VIX/3M({vr:.3f})<0.90", in_contango)]),
                ("Stress", "SHORT", "Bear Short", s_bear_checks),
                ("Stress", "LONG", "Bull Flush", [
                    ("0.90<=VIX/3M<1.00", in_stress),
                    (f"Px>200d (${s200:.1f})", gt200),
                    (f"5d({m5*100:+.1f}%)<-2%", flush_5d),
                ]),
                ("Panic", "LONG", "Capitulation Spring", [
                    ("VIX/3M>=1.00", in_panic),
                    (f"5d({m5*100:+.1f}%)<-2%", flush_5d),
                ]),
                ("Panic", "SHORT", "Panic Bear Short", p_bear_checks),
            ]
        else:
            setups = [
                ("Contango", "LONG", "Secular Leader", [
                    (f"VIX/3M({vr:.3f})<0.90", in_contango),
                    (f"Px>50d (${s50:.1f})", gt50),
                    (f"20d({m20*100:+.1f}%)>NSX({nsx20*100:+.1f}%)", m20 > nsx20),
                    ("20d>+3.0%", m20 > 0.03),
                ]),
                ("Contango", "SHORT", "Lagging Metal", [
                    (f"VIX/3M({vr:.3f})<0.90", in_contango),
                    (f"Px<50d (${s50:.1f})", not gt50),
                    (f"20d({m20*100:+.1f}%)<NSX({nsx20*100:+.1f}%)", m20 < nsx20),
                ]),
            ]
            if asset == "GOLD":
                setups.append(("Contango", "SHORT", "Blow-Off Short", [
                    (f"VIX/3M({vr:.3f})<0.90", in_contango),
                    (f"5d({m5*100:+.1f}%)>+2.5%", m5 > 0.025),
                    (f"20d<NSX", m20 < nsx20),
                ]))
                setups.append(("Stress/Panic", "LONG", "Safe-Haven Bullion", [
                    (f"VIX/3M({vr:.3f})>=0.90", vr >= 0.90),
                ]))
            else:
                setups.append(("Stress", "LONG", "Hedge-Stress Surge", [
                    ("0.90<=VIX/3M<1.00", in_stress),
                ]))
                setups.append(("Panic", "SHORT", "Dash-for-Cash Short", [
                    (f"VIX/3M({vr:.3f})>=1.00", in_panic),
                ]))

        out[asset] = {
            "proxy": proxy, "live_sig": sig, "justification": just, "next_trigger": nxt,
            "metrics": f"Px ${px:.2f} · 5d {m5*100:+.2f}% · 20d {m20*100:+.2f}% · {'>' if gt50 else '<'}50d (${s50:.1f}) · {'>' if gt200 else '<'}200d (${s200:.1f})",
            "px": px, "s50": s50, "s200": s200, "adr5_pct": adr5 * 100.0,
            "dist50_pct": (px / s50 - 1.0) * 100.0, "dist200_pct": (px / s200 - 1.0) * 100.0,
            "m5_pct": m5 * 100.0, "m20_pct": m20 * 100.0, "gt50": gt50, "gt200": gt200,
            "vix": vix_val, "vix20": v20_val, "vix3m": vix3m_val, "vr": vr,
            "tlt20_pct": tlt_20d * 100.0, "nsx20_pct": nsx20 * 100.0,
            "setups": setups,
        }
    return out


def _update_tf4_brake(st: dict, eq: float, ts_lbl: str, events: list) -> float:
    """TF4 Brake: -20% from anchor peak -> 0.55x until +10% bounce off local trough, then re-anchor."""
    anchor = max(float(st.get("anchor_peak", st.get("peak_equity", eq))), 1.0)
    brake_on = bool(st.get("brake_on", False))
    trough = float(st.get("trough_eq", eq))

    if brake_on:
        if eq < trough:
            trough = eq
        if eq >= trough * 1.10 - 1e-9:
            brake_on = False
            anchor = eq
            events.append(f"[{ts_lbl}] BRAKE RELEASED (+10% off trough ${trough:,.2f} -> ${eq:,.2f}) | Size 1.00x, Re-anchored")
    if not brake_on:
        if eq > anchor:
            anchor = eq
        if (eq / anchor - 1.0) <= -0.20 + 1e-9:
            brake_on = True
            trough = eq
            events.append(f"[{ts_lbl}] BRAKE ARMED (-20% from anchor ${anchor:,.2f} -> ${eq:,.2f}) | Size 0.55x until +10% trough bounce")

    st["anchor_peak"] = anchor
    st["brake_on"] = brake_on
    st["trough_eq"] = trough
    return 0.55 if brake_on else 1.00


def _build_tf4_trade_charts(st: dict, tr_df: pd.DataFrame, feeds: dict = None, live_px_map: dict = None) -> dict:
    """Build TradingView Lightweight Charts OHLC + Entry/Exit marker payloads for all 4 TF4 assets."""
    out = {}
    if not feeds:
        return out
    live_px_map = live_px_map or {}
    for asset in ("GOLD", "SILVER", "SPX", "NSX"):
        proxy = ASSET_TO_PROXY[asset]
        df = feeds.get(proxy)
        if df is None or len(df) == 0:
            continue
        sub = df.tail(65)
        candles = []
        date_list = []
        for idx, r in sub.iterrows():
            ds = pd.Timestamp(idx).strftime("%Y-%m-%d")
            o, h, l, c = float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"])
            if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
                continue
            candles.append({"time": ds, "open": round(o, 4), "high": round(h, 4), "low": round(l, 4), "close": round(c, 4)})
            date_list.append(ds)
        if not candles:
            continue
        # Reflect live quote on the latest bar so candle close matches Market Watch
        lpx = live_px_map.get(asset)
        if lpx is not None and np.isfinite(lpx) and float(lpx) > 0:
            lp = round(float(lpx), 4)
            candles[-1]["close"] = lp
            candles[-1]["high"] = max(candles[-1]["high"], lp)
            candles[-1]["low"] = min(candles[-1]["low"], lp)

        date_set = set(date_list)
        def _snap_date(raw_d: str) -> str:
            d10 = str(raw_d or "")[:10]
            if d10 in date_set:
                return d10
            for cand in date_list:
                if cand >= d10:
                    return cand
            return date_list[-1]

        markers = []
        closed_cnt = 0
        net_real = 0.0
        if len(tr_df) > 0 and "asset" in tr_df.columns:
            adf = tr_df[tr_df["asset"] == asset]
            for _, tr in adf.iterrows():
                closed_cnt += 1
                side = str(tr["side"]).upper()
                is_long = (side == "LONG")
                ent_t = _snap_date(tr["entry_date"])
                ex_t = _snap_date(tr["exit_date"])
                ent_px = float(tr["entry_px"])
                ex_px = float(tr["exit_px"])
                npnl = float(tr["net_pnl"])
                net_real += npnl
                markers.append({
                    "time": ent_t,
                    "position": "belowBar" if is_long else "aboveBar",
                    "color": "#22c55e" if is_long else "#ef4444",
                    "shape": "arrowUp" if is_long else "arrowDown",
                    "text": f"{'BUY' if is_long else 'SHORT'} {ent_px:.2f}",
                    "_ord": 0,
                })
                markers.append({
                    "time": ex_t,
                    "position": "aboveBar" if is_long else "belowBar",
                    "color": "#4ade80" if npnl >= 0 else "#f87171",
                    "shape": "circle",
                    "text": f"EXIT {npnl:+.2f}$ ({ex_px:.2f})",
                    "_ord": 1,
                })

        pos = st.get("positions", {}).get(asset)
        lines = []
        open_info = None
        if pos:
            is_long = int(pos["side"]) > 0
            ent_t = _snap_date(pos["entry_date"])
            ent_px = float(pos["entry_px"])
            stp_px = float(pos["stop_px"])
            upnl = float(pos.get("last_upnl", 0.0))
            markers.append({
                "time": ent_t,
                "position": "belowBar" if is_long else "aboveBar",
                "color": "#38bdf8" if is_long else "#f43f5e",
                "shape": "arrowUp" if is_long else "arrowDown",
                "text": f"OPEN {'BUY' if is_long else 'SHORT'} {ent_px:.2f}",
                "_ord": 2,
            })
            lines.append({"price": round(ent_px, 4), "color": "#38bdf8", "style": 2, "title": f"ENTRY {'LONG' if is_long else 'SHORT'}"})
            lines.append({"price": round(stp_px, 4), "color": "#ef4444", "style": 2, "title": "SL 3xADR"})
            open_info = {
                "side": "LONG" if is_long else "SHORT",
                "entry": round(ent_px, 4),
                "stop": round(stp_px, 4),
                "upnl": round(upnl, 2),
                "entry_date": str(pos["entry_date"]),
            }

        markers.sort(key=lambda m: (m["time"], m["_ord"]))
        for m in markers:
            m.pop("_ord", None)

        out[asset] = {
            "asset": asset,
            "ticker": DISPLAY_TICKER[asset],
            "precision": 2,
            "minMove": 0.01,
            "candles": candles,
            "markers": markers,
            "lines": lines,
            "open": open_info,
            "closed_cnt": closed_cnt,
            "net_real": round(net_real, 2),
        }
    return out


def build_dashboard(st: dict, macro: dict, alpaca_summary: dict = None, live_diag: dict = None, alpaca_mirror: dict = None, feeds: dict = None, live_px_map: dict = None):
    eq_df = pd.read_csv(EQUITY_CSV) if os.path.exists(EQUITY_CSV) else pd.DataFrame()
    intra_df = pd.read_csv(INTRADAY_CSV) if os.path.exists(INTRADAY_CSV) else pd.DataFrame()
    tr_df = pd.read_csv(TRADES_CSV) if os.path.exists(TRADES_CSV) else pd.DataFrame()
    live_diag = live_diag or {}

    deployed_notional = sum(float(p["notional"]) for p in st["positions"].values())
    gross_lev_now = sum(float(p["lev"]) for p in st["positions"].values())
    max_buying_power_1k = max(0.0, st["equity"] * 8.0)
    free_margin_1k = max(0.0, max_buying_power_1k - deployed_notional)
    used_margin_1k = deployed_notional * 0.125
    idle_cash_1k = max(0.0, st["cash"] - used_margin_1k)
    margin_lvl_pct = (st["equity"] / used_margin_1k * 100.0) if used_margin_1k > 0.01 else 9999.0

    # --- Market Watch Left Sidebar Rows ---
    mw_rows = ""
    for a in ("GOLD", "SILVER", "SPX", "NSX"):
        p = st["positions"].get(a)
        d = live_diag.get(a, {})
        px_str = f"{p.get('last_px', p['entry_px']):.2f}" if p else (d.get("metrics", "").split("·")[0].replace("Px ", "").strip() or "—")
        if p:
            badge = "<span class='tag-buy'>BUY</span>" if p["side"] > 0 else "<span class='tag-sell'>SELL</span>"
        else:
            badge = "<span class='tag-flat'>FLAT</span>"
        m5_s = "—"
        for part in d.get("metrics", "").split("·"):
            if "5d " in part:
                m5_s = part.replace("5d ", "").strip()
        m5_col = "#008000" if m5_s.startswith("+") else ("#c00000" if m5_s.startswith("-") else "#555")
        mw_rows += (
            f"<tr class='mw-click' onclick=\"setChartMode('{a}')\" title='Click to open {a} ({DISPLAY_TICKER[a]}) TradingView Candlestick Trade Chart'>"
            f"<td><b>{a}</b> <span class='muted'>({DISPLAY_TICKER[a]})</span></td>"
            f"<td class='num'><b>{px_str}</b></td><td class='num' style='color:{m5_col}'>{m5_s}</td><td>{badge}</td></tr>"
        )

    # --- MT5 Trade Tab (Open Positions) & Signals/TP/SL Tab ---
    trade_rows = ""
    risk_rows = ""
    total_upnl = 0.0
    total_sl_risk = 0.0
    tkt = 1001
    for a in ("GOLD", "SILVER", "SPX", "NSX"):
        p = st["positions"].get(a)
        d = live_diag.get(a, {})
        nxt_esc = html_lib.escape(str(d.get("next_trigger", "Exits on VIX/VIX3M regime flip")))
        if p:
            s_lbl = "buy" if p["side"] > 0 else "sell"
            s_cls = "tag-buy" if p["side"] > 0 else "tag-sell"
            upnl = float(p.get("last_upnl", 0.0))
            total_upnl += upnl
            u_col = "#008000" if upnl >= 0 else "#c00000"
            sl_usd_1k = abs(p["entry_px"] - p["stop_px"]) * p["qty"]
            total_sl_risk += sl_usd_1k
            sl_pct = abs(p["entry_px"] - p["stop_px"]) / p["entry_px"] * 100.0
            roll_p = float(p.get("roll_accrued", 0.0))
            trade_rows += (
                f"<tr><td><b>{a}</b> ({DISPLAY_TICKER[a]})</td><td class='num'>{tkt}</td><td>{p['entry_date']}</td>"
                f"<td><span class='{s_cls}'>{s_lbl}</span></td><td class='num'>{p['lev']:.2f}x (${p['notional']:,.0f})</td>"
                f"<td class='num'>{p['entry_px']:.2f}</td><td class='num' style='color:#b45309'><b>{p['stop_px']:.2f}</b></td>"
                f"<td class='num' style='color:#0f766e'>Regime TP</td><td class='num'><b>{p.get('last_px', p['entry_px']):.2f}</b></td>"
                f"<td class='num'>-${roll_p:.2f}</td><td class='num' style='color:{u_col};font-weight:700'>{upnl:+,.2f}</td></tr>"
            )
            risk_rows += (
                f"<tr><td><b>{a}</b> ({DISPLAY_TICKER[a]})</td><td><span class='{s_cls}'>{s_lbl.upper()}</span></td>"
                f"<td class='num'>{p['entry_px']:.2f} → <b>{p.get('last_px', p['entry_px']):.2f}</b></td>"
                f"<td class='num' style='color:#c00000'><b>-${sl_usd_1k:,.2f}</b> <span class='muted'>(@ {p['stop_px']:.2f}, -{sl_pct:.1f}%)</span>"
                f"<div class='muted' style='font-size:10px'>Alpaca $10k scale ({ALPACA_PROXY[a]}): -${sl_usd_1k*10:,.0f}</div></td>"
                f"<td class='num' style='color:#008000'><b>Uncapped Regime TP</b> <span class='muted'>(Now: ${upnl:+,.2f})</span>"
                f"<div class='muted' style='font-size:10px'>+1R: +${sl_usd_1k:,.2f} · +2R: +${sl_usd_1k*2:,.2f} ($10k: +${sl_usd_1k*10:,.0f} / +${sl_usd_1k*20:,.0f})</div></td>"
                f"<td>{nxt_esc}</td></tr>"
            )
            tkt += 1
        else:
            risk_rows += (
                f"<tr><td><b>{a}</b> ({DISPLAY_TICKER[a]})</td><td><span class='tag-flat'>FLAT</span></td>"
                f"<td class='num'>—</td><td class='num muted'>$0.00</td><td class='num muted'>$0.00</td>"
                f"<td class='muted'>{nxt_esc}</td></tr>"
            )

    if not trade_rows:
        trade_rows = "<tr><td colspan='11' style='text-align:center;color:#666;padding:12px'>No open positions.</td></tr>"

    sig_rows = ""
    for a in ("SPX", "NSX", "GOLD", "SILVER"):
        d = live_diag.get(a, {})
        cur_p = st["positions"].get(a)
        active_lbl = ("BUY" if cur_p["side"] > 0 else "SELL") if cur_p else "FLAT"
        ac_cls = "tag-buy" if active_lbl == "BUY" else ("tag-sell" if active_lbl == "SELL" else "tag-flat")
        lv_sig = d.get("live_sig", "FLAT")
        lv_cls = "tag-buy" if lv_sig == "LONG" else ("tag-sell" if lv_sig == "SHORT" else "tag-flat")
        just_esc = html_lib.escape(str(d.get("justification", "—")))
        met_esc = html_lib.escape(str(d.get("metrics", "")))
        nxt_esc = html_lib.escape(str(d.get("next_trigger", "—")))
        sig_rows += (
            f"<tr><td><b>{a}</b> ({DISPLAY_TICKER[a]})</td>"
            f"<td><span class='{ac_cls}'>{active_lbl}</span></td>"
            f"<td><span class='{lv_cls}'>{lv_sig}</span></td>"
            f"<td>{just_esc}<div class='muted' style='font-size:10px;margin-top:2px;font-family:Consolas,monospace'>{met_esc}</div></td>"
            f"<td class='muted'>{nxt_esc}</td></tr>"
        )

    # --- Regime Conditions Banner + Per-Asset GO / NO Signal Scoreboard ---
    vr_cur = float(macro.get("vix_ratio", 0.95))
    reg_cards_data = [
        (
            "DEEP_CONTANGO", "Sunny Skies · DEEP CONTANGO (VIX/3M &lt; 0.90)", vr_cur < 0.90, "#008000", "#ecfdf5",
            "SPX/NSX: LONG Equity Drift · GOLD/SILVER: LONG if &gt;50d &amp; 20d&gt;NSX &amp; &gt;+3%; SHORT if &lt;50d &amp; 20d&lt;NSX (GOLD also Shorts 5d&gt;+2.5% blow-off)."
        ),
        (
            "HEDGE_STRESS", "Storm · HEDGE STRESS (0.90 &lt;= VIX/3M &lt; 1.00)", 0.90 <= vr_cur < 1.00, "#b45309", "#fffbeb",
            "GOLD/SILVER: LONG Surge (6.5% risk) · SPX/NSX: FLAT unless Bear Short (&lt;200d &amp; VIX&gt;20MA [+TLT&lt;-2% NSX]) or Bull Flush Long (&gt;200d &amp; 5d&lt;-2%)."
        ),
        (
            "PANIC_BACKWARDATION", "Hurricane · PANIC BACKWARDATION (VIX/3M &gt;= 1.00)", vr_cur >= 1.00, "#c00000", "#fef2f2",
            "GOLD: LONG Safe-Haven · SILVER: SHORT Dash-for-Cash · SPX/NSX: LONG Spring if 5d&lt;-2%, else SHORT Bear if &lt;200d (+TLT&lt;-2% NSX)."
        ),
    ]
    regime_cards_html = "<div style='display:grid;grid-template-columns:repeat(3,1fr);gap:6px;padding:6px 8px;background:#eceae0;border-bottom:1px solid #999'>"
    for _, title, is_act, col, bg, desc in reg_cards_data:
        bdr = f"2px solid {col}" if is_act else "1px solid #bbb"
        card_bg = bg if is_act else "#f8f8f5"
        badge = f"<span style='background:{col};color:#fff;padding:1px 5px;font-size:9px;font-weight:700;margin-left:6px'>ACTIVE LIVE</span>" if is_act else "<span style='background:#ccc;color:#444;padding:1px 5px;font-size:9px;font-weight:700;margin-left:6px'>STANDBY</span>"
        regime_cards_html += (
            f"<div style='border:{bdr};background:{card_bg};padding:5px 7px;font-size:10px;line-height:1.35'>"
            f"<div style='font-weight:700;color:{col if is_act else '#444'};margin-bottom:2px'>{title}{badge}</div>"
            f"<div style='color:#222'>{desc}</div></div>"
        )
    regime_cards_html += "</div>"

    sig_matrix_rows = ""
    for a in ("SPX", "NSX", "GOLD", "SILVER"):
        d = live_diag.get(a, {})
        setups = d.get("setups", [])
        n_go_setups = sum(1 for _, _, _, chks in setups if all(ok for _, ok in chks))
        n_no_setups = len(setups) - n_go_setups
        total_conds = sum(len(chks) for _, _, _, chks in setups)
        go_conds = sum(sum(1 for _, ok in chks if ok) for _, _, _, chks in setups)
        no_conds = total_conds - go_conds
        summary_badge = (
            f"<span class='tag-buy'>{n_go_setups} GO</span> / <span class='tag-flat'>{n_no_setups} NO</span>"
            f"<div class='muted' style='font-size:10px;margin-top:2px'>Checks: <b style='color:#008000'>{go_conds} GO</b> · <b style='color:#c00000'>{no_conds} NO</b></div>"
        )
        setup_lines = []
        for reg_lbl, dir_lbl, name_lbl, chks in setups:
            c_go = sum(1 for _, ok in chks if ok)
            c_tot = len(chks)
            all_ok = (c_go == c_tot)
            dir_cls = "tag-buy" if dir_lbl == "LONG" else "tag-sell"
            tally_col = "#008000" if all_ok else ("#b45309" if c_go > 0 else "#888")
            status_pill = (
                f"<span style='background:#008000;color:#fff;padding:0 4px;font-weight:700;font-size:9px'>GO ({c_go}/{c_tot})</span>"
                if all_ok else
                f"<span style='background:#e5e5e5;color:{tally_col};border:1px solid #bbb;padding:0 4px;font-weight:700;font-size:9px'>NO ({c_go}/{c_tot})</span>"
            )
            pills = " ".join(
                f"<span style='display:inline-block;padding:0 4px;margin:1px 2px 1px 0;font-size:9.5px;font-family:Consolas,monospace;"
                f"border:1px solid {'#16a34a' if ok else '#dc2626'};background:{'#dcfce7' if ok else '#fee2e2'};color:{'#166534' if ok else '#991b1b'}'>"
                f"{'GO' if ok else 'NO'}: {html_lib.escape(lbl)}</span>"
                for lbl, ok in chks
            )
            row_bg = "background:#f0fdf4;border-left:3px solid #16a34a;padding:2px 4px;margin-bottom:3px" if all_ok else "padding:1px 4px;margin-bottom:2px"
            setup_lines.append(
                f"<div style='{row_bg}'>{status_pill} <b>[{reg_lbl}]</b> <span class='{dir_cls}'>{dir_lbl}</span> <b>{html_lib.escape(name_lbl)}</b>: {pills}</div>"
            )
        lv_sig = d.get("live_sig", "FLAT")
        lv_cls = "tag-buy" if lv_sig == "LONG" else ("tag-sell" if lv_sig == "SHORT" else "tag-flat")
        sig_matrix_rows += (
            f"<tr><td style='vertical-align:top'><b>{a}</b><div class='muted' style='font-size:10px'>{DISPLAY_TICKER[a]}</div>"
            f"<div style='margin-top:3px'><span class='{lv_cls}'>{lv_sig}</span></div></td>"
            f"<td style='vertical-align:top;white-space:nowrap'>{summary_badge}</td>"
            f"<td style='vertical-align:top'>{''.join(setup_lines)}</td></tr>"
        )

    # --- MT5 Stats Tab (Indices vs 200d/50d SMA + Metals SMA + Macro Regime Gates) ---
    def _sma_bar(dist_pct: float) -> str:
        # Clean centered -15%..+15% visual gauge bar showing exact distance from 200d SMA
        cap = max(-15.0, min(15.0, dist_pct))
        w = abs(cap) / 15.0 * 50.0
        col = "#008000" if dist_pct >= 0 else "#c00000"
        left = 50.0 if dist_pct >= 0 else (50.0 - w)
        return (
            f"<div style='position:relative;width:110px;height:10px;background:#e5e5e5;border:1px solid #999;display:inline-block;vertical-align:middle;margin-right:6px'>"
            f"<div style='position:absolute;left:50%;top:0;bottom:0;width:1px;background:#555'></div>"
            f"<div style='position:absolute;left:{left:.1f}%;top:1px;bottom:1px;width:{max(w,1.5):.1f}%;background:{col}'></div>"
            f"</div>"
        )

    stats_idx_rows = ""
    stats_met_rows = ""
    d_ref = live_diag.get("SPX", {})
    vix_now = float(d_ref.get("vix", macro.get("vix", 0.0)))
    vix20_now = float(d_ref.get("vix20", 0.0))
    vix3m_now = float(d_ref.get("vix3m", macro.get("vix3m", 0.0)))
    vr_now = float(d_ref.get("vr", macro.get("vix_ratio", 0.0)))
    tlt20_now = float(d_ref.get("tlt20_pct", macro.get("tlt_20d", 0.0) * 100.0))
    vix_rising = vix_now > vix20_now
    tlt_shock = tlt20_now < -2.0

    for a in ("SPX", "NSX"):
        d = live_diag.get(a, {})
        if "px" not in d:
            continue
        px_v, s200_v, s50_v = d["px"], d["s200"], d["s50"]
        d200, d50 = d["dist200_pct"], d["dist50_pct"]
        diff200 = px_v - s200_v
        m5p, m20p, adrp = d["m5_pct"], d["m20_pct"], d["adr5_pct"]
        c200 = "#008000" if d200 >= 0 else "#c00000"
        c50 = "#008000" if d50 >= 0 else "#c00000"
        cm5 = "#008000" if m5p >= 0 else "#c00000"
        badge200 = "<span class='tag-buy'>ABOVE 200d</span>" if d200 >= 0 else "<span class='tag-sell'>BELOW 200d</span>"
        bear_ok = (d200 < 0) and vix_rising and (a == "SPX" or tlt_shock)
        flush_ok = (d200 >= 0) and (m5p < -2.0)
        gate_txt = (
            "<span class='tag-sell'>BEAR SHORT ARMED</span>" if bear_ok
            else ("<span class='tag-buy'>FLUSH LONG ARMED</span>" if flush_ok
                  else f"<span class='muted'>Short needs &lt;200d &amp; VIX&gt;20MA{'' if a=='SPX' else ' &amp; TLT&lt;-2%'}</span>")
        )
        stats_idx_rows += (
            f"<tr><td><b>{a}</b> <span class='muted'>({DISPLAY_TICKER[a]})</span></td>"
            f"<td class='num'><b>${px_v:,.2f}</b></td>"
            f"<td class='num'>${s200_v:,.2f}</td>"
            f"<td>{_sma_bar(d200)}<b style='color:{c200}'>{d200:+.2f}%</b> <span class='muted'>({diff200:+.2f})</span></td>"
            f"<td>{badge200}</td>"
            f"<td class='num'>${s50_v:,.2f} <span style='color:{c50}'>({d50:+.2f}%)</span></td>"
            f"<td class='num' style='color:{cm5}'><b>{m5p:+.2f}%</b></td>"
            f"<td class='num'>{adrp:.2f}% <span class='muted'>(3x={adrp*3:.1f}%)</span></td>"
            f"<td>{gate_txt}</td></tr>"
        )

    for a in ("GOLD", "SILVER"):
        d = live_diag.get(a, {})
        if "px" not in d:
            continue
        px_v, s200_v, s50_v = d["px"], d["s200"], d["s50"]
        d200, d50 = d["dist200_pct"], d["dist50_pct"]
        m5p, m20p, adrp, nsx20p = d["m5_pct"], d["m20_pct"], d["adr5_pct"], d["nsx20_pct"]
        c200 = "#008000" if d200 >= 0 else "#c00000"
        c50 = "#008000" if d50 >= 0 else "#c00000"
        rel_nsx = m20p - nsx20p
        crel = "#008000" if rel_nsx >= 0 else "#c00000"
        badge50 = "<span class='tag-buy'>ABOVE 50d</span>" if d50 >= 0 else "<span class='tag-sell'>BELOW 50d</span>"
        stats_met_rows += (
            f"<tr><td><b>{a}</b> <span class='muted'>({DISPLAY_TICKER[a]})</span></td>"
            f"<td class='num'><b>${px_v:,.2f}</b></td>"
            f"<td class='num'>${s50_v:,.2f} <span style='color:{c50}'>({d50:+.2f}%)</span></td>"
            f"<td>{badge50}</td>"
            f"<td class='num'>${s200_v:,.2f} <span style='color:{c200}'>({d200:+.2f}%)</span></td>"
            f"<td class='num'>{m5p:+.2f}%</td>"
            f"<td class='num'>{m20p:+.2f}% <span style='color:{crel}'>(vs NSX {rel_nsx:+.2f}%)</span></td>"
            f"<td class='num'>{adrp:.2f}% <span class='muted'>(3x={adrp*3:.1f}%)</span></td></tr>"
        )

    stats_macro_strip = (
        f"<div class='summary-bar' style='border-top:none;border-bottom:1px solid #999;background:#f3f1e6'>"
        f"<span>VIX: <b>{vix_now:.2f}</b> vs 20d MA: <b>{vix20_now:.2f}</b> "
        f"(<b style='color:{'#c00000' if vix_rising else '#008000'}'>{'RISING — Bear Short Gate OPEN' if vix_rising else 'COOLING — Bear Short Blocked'}</b>)</span>"
        f"<span>VIX/VIX3M: <b>{vr_now:.4f}</b> (3M={vix3m_now:.2f})</span>"
        f"<span>TLT 20d: <b style='color:{'#c00000' if tlt_shock else '#008000'}'>{tlt20_now:+.2f}%</b> "
        f"({'RATE SHOCK (&lt;-2%)' if tlt_shock else 'OK (&gt;=-2%)'})</span>"
        f"</div>"
    )

    tr_rows = ""
    if len(tr_df) > 0:
        for row_idx, (_, r) in enumerate(tr_df.tail(40).iloc[::-1].iterrows()):
            pc = "#008000" if r["net_pnl"] >= 0 else "#c00000"
            sc = "tag-buy" if r["side"] == "LONG" else "tag-sell"
            xr_raw = str(r.get("exit_reason", "exit"))
            xr_det = r["exit_detail"] if "exit_detail" in tr_df.columns else ""
            px_chg = ((float(r["exit_px"]) / max(float(r["entry_px"]), 1e-9)) - 1.0) * 100.0
            fb_det = (
                f"Rule: {xr_raw} ({r['side']} {r['asset']} closed {r['entry_date']} -> {r['exit_date']}) | "
                f"Price Move: ${float(r['entry_px']):.2f} -> ${float(r['exit_px']):.2f} ({px_chg:+.2f}%) | "
                f"P&L: Gross ${float(r['gross_pnl']):+.2f}, Fees -${float(r['fees']):.2f}, Roll -${float(r['roll']):.2f}, Net ${float(r['net_pnl']):+.2f}"
            )
            bubble_html = _format_exit_detail_bubble(f"#{int(r['trade_id'])} {r['asset']} · {xr_raw}", xr_det, fb_det)
            det_id = f"tf4_xr_{row_idx}"
            tr_rows += (
                f"<tr><td class='num'>#{int(r['trade_id'])}</td><td><b>{r['asset']}</b></td><td><span class='{sc}'>{r['side'].lower()}</span></td>"
                f"<td>{r['entry_date']}</td><td>{r['exit_date']}</td><td class='num'>{r['entry_px']:.2f}</td><td class='num'>{r['exit_px']:.2f}</td>"
                f"<td class='num' style='color:{pc};font-weight:700'>{r['net_pnl']:+,.2f} ({r['roi_pct']:+.2f}%)</td>"
                f"<td><button type='button' class='xr-btn' data-target='{det_id}' onclick='toggleExitInfo(this)' title='Click to inspect exact exit numbers'>{html_lib.escape(xr_raw)} <span class='xr-ico'>i</span></button></td></tr>"
                f"<tr id='{det_id}' class='xr-row'><td colspan='9' class='xr-cell'>{bubble_html}</td></tr>"
            )
    else:
        tr_rows = "<tr><td colspan='9' style='text-align:center;color:#666;padding:12px'>No closed deals in Account History yet — active trades are open in the Trade tab.</td></tr>"

    evs = st.get("history_events", [])
    journal_rows = ""
    if evs:
        for e in evs[-25:][::-1]:
            journal_rows += f"<tr><td style='font-family:Consolas,monospace;font-size:11px'>{e}</td></tr>"
    else:
        journal_rows = "<tr><td class='muted'>TF4-VTR-CHAMP EA initialized. Waiting for next daily close signal...</td></tr>"

    # --- Retro MT5 Lightweight Charts Payload (H1 Live + D1 Toggle, SVG Fallback) ---
    def _build_lwc_series(df_in: pd.DataFrame, is_daily: bool, ind_col: str, ind_default: float):
        eq_map, ind_map = {}, {}
        if len(df_in) == 0:
            return [], []
        t_col = "date" if (is_daily and "date" in df_in.columns) else ("ts_trt" if "ts_trt" in df_in.columns else "date")
        for _, row in df_in.iterrows():
            raw_t = str(row.get(t_col, "")).strip()
            if not raw_t:
                continue
            try:
                ev = round(float(row["equity"]), 2)
                iv = round(float(row[ind_col]) if (ind_col in df_in.columns and pd.notna(row[ind_col])) else float(ind_default), 4)
            except Exception:
                continue
            if is_daily:
                key = raw_t[:10]
            else:
                try:
                    dt_naive = datetime.strptime(raw_t.replace(" TRT", "").strip(), "%Y-%m-%d %H:%M")
                    key = int(dt_naive.replace(tzinfo=timezone.utc).timestamp())
                except Exception:
                    continue
            eq_map[key] = ev
            ind_map[key] = iv
        keys = sorted(eq_map.keys())
        return (
            [{"time": k, "value": eq_map[k]} for k in keys],
            [{"time": k, "value": ind_map[k]} for k in keys],
        )

    h1_eq_pts, h1_vr_pts = _build_lwc_series(intra_df, False, "vix_ratio", macro["vix_ratio"])
    d1_eq_pts, d1_vr_pts = _build_lwc_series(eq_df, True, "vix_ratio", macro["vix_ratio"])
    lwc_payload_json = json.dumps({
        "defaultMode": "H1" if len(h1_eq_pts) >= 2 else "D1",
        "H1": {"eq": h1_eq_pts, "ind": h1_vr_pts},
        "D1": {"eq": d1_eq_pts, "ind": d1_vr_pts},
        "nowVixRatio": round(float(macro["vix_ratio"]), 4),
    })
    trade_charts_json = json.dumps(_build_tf4_trade_charts(st, tr_df, feeds=feeds, live_px_map=live_px_map))

    # Classic SVG kept inside container as zero-flicker fallback if CDN is blocked
    plot_src = intra_df if len(intra_df) >= 2 else eq_df
    plot_mode = "H1 Live" if len(intra_df) >= 2 else "D1"
    svg_chart = "<div style='color:#00ff00;font-family:Consolas,monospace;padding:30px;text-align:center'>Waiting for chart bars...</div>"
    if len(plot_src) >= 2:
        vals = plot_src["equity"].to_numpy(dtype=float)
        vrs = plot_src["vix_ratio"].to_numpy(dtype=float) if "vix_ratio" in plot_src.columns else np.full(len(vals), macro["vix_ratio"])
        mn = min(float(np.min(vals)), 1000.0) - 2.0
        mx = max(float(np.max(vals)), 1000.0) + 2.0
        if mx - mn < 8.0:
            mid = 0.5 * (mx + mn)
            mn, mx = mid - 4.0, mid + 4.0
        W, H, pL, pR, pT = 920, 290, 12, 62, 22
        eqH, gapH, vixH, pB = 165, 16, 65, 22
        vTop = pT + eqH + gapH
        x_of = lambda i: pL + (i / (len(vals) - 1)) * (W - pL - pR)
        y_eq = lambda v: pT + (1.0 - (v - mn) / (mx - mn)) * eqH
        y_vr = lambda v: vTop + (1.0 - (max(0.75, min(1.20, v)) - 0.75) / 0.45) * vixH

        # Classic MT5 green dashed grid
        grid = ""
        for k in range(5):
            gv = mn + (k / 4.0) * (mx - mn)
            gy = y_eq(gv)
            grid += f"<line x1='{pL}' y1='{gy:.1f}' x2='{W-pR}' y2='{gy:.1f}' stroke='#1e361e' stroke-dasharray='2,3'/>"
            grid += f"<text x='{W-pR+5}' y='{gy+3:.1f}' fill='#9fb89f' font-size='10' font-family='Consolas,monospace'>{gv:,.2f}</text>"
        for k in range(6):
            gx = pL + (k / 5.0) * (W - pL - pR)
            grid += f"<line x1='{gx:.1f}' y1='{pT}' x2='{gx:.1f}' y2='{vTop+vixH}' stroke='#1a2e1a' stroke-dasharray='2,3'/>"

        y1k = y_eq(1000.0)
        pts_eq = " ".join(f"{x_of(i):.1f},{y_eq(v):.1f}" for i, v in enumerate(vals))
        pts_vr = " ".join(f"{x_of(i):.1f},{y_vr(v):.1f}" for i, v in enumerate(vrs))
        y090, y100 = y_vr(0.90), y_vr(1.00)
        t_col = "date" if "date" in plot_src.columns else "ts_trt"
        t0_s = str(plot_src[t_col].iloc[0])
        t1_s = str(plot_src[t_col].iloc[-1])

        svg_chart = (
            f"<svg viewBox='0 0 {W} {H}' style='width:100%;height:auto;display:block;background:#000000'>"
            f"{grid}"
            f"<line x1='{pL}' y1='{y1k:.1f}' x2='{W-pR}' y2='{y1k:.1f}' stroke='#008800' stroke-dasharray='5,3' stroke-width='1.1'/>"
            f"<rect x='{W-pR+2}' y='{y_eq(vals[-1])-7:.1f}' width='58' height='14' fill='#00a000'/>"
            f"<text x='{W-pR+5}' y='{y_eq(vals[-1])+3:.1f}' fill='#000' font-size='10' font-weight='700' font-family='Consolas,monospace'>{vals[-1]:,.2f}</text>"
            f"<polyline fill='none' stroke='#00ff00' stroke-width='2' points='{pts_eq}'/>"
            f"<circle cx='{x_of(len(vals)-1):.1f}' cy='{y_eq(vals[-1]):.1f}' r='3.5' fill='#00ff00'/>"
            f"<text x='{pL+4}' y='14' fill='#00ff00' font-size='11' font-family='Consolas,monospace'>TF4_EQUITY,{plot_mode}  Start:1000.00  High:{np.max(vals):,.2f}  Low:{np.min(vals):,.2f}  Now:{vals[-1]:,.2f}</text>"
            # Divider + VIX/VIX3M MT5 Indicator Sub-Window
            f"<line x1='{pL}' y1='{vTop-6}' x2='{W-pR}' y2='{vTop-6}' stroke='#555' stroke-width='1'/>"
            f"<line x1='{pL}' y1='{y090:.1f}' x2='{W-pR}' y2='{y090:.1f}' stroke='#d97706' stroke-dasharray='4,3' stroke-width='1'/>"
            f"<line x1='{pL}' y1='{y100:.1f}' x2='{W-pR}' y2='{y100:.1f}' stroke='#ef4444' stroke-dasharray='4,3' stroke-width='1'/>"
            f"<text x='{W-pR+5}' y='{y090+3:.1f}' fill='#f59e0b' font-size='9' font-family='Consolas,monospace'>0.90</text>"
            f"<text x='{W-pR+5}' y='{y100+3:.1f}' fill='#ef4444' font-size='9' font-family='Consolas,monospace'>1.00</text>"
            f"<polyline fill='none' stroke='#00e5ff' stroke-width='1.8' points='{pts_vr}'/>"
            f"<text x='{pL+4}' y='{vTop+10}' fill='#00e5ff' font-size='10' font-family='Consolas,monospace'>VIX/VIX3M(1) {macro['vix_ratio']:.4f}  [&lt;0.90 Contango | 0.90-1.00 Stress | &gt;=1.00 Panic]</text>"
            f"<text x='{pL+4}' y='{H-5}' fill='#9fb89f' font-size='10' font-family='Consolas,monospace'>{t0_s}</text>"
            f"<text x='{W-pR}' y='{H-5}' fill='#9fb89f' font-size='10' text-anchor='end' font-family='Consolas,monospace'>{t1_s}</text>"
            f"</svg>"
        )

    # --- Alpaca Broker Summary (Navigator Box + Per-Ticker Positions & GTC Stops + Toolbar Badge) ---
    alp_nav_html = "<div class='muted' style='padding:4px 0'>Not connected (Ledger mode)</div>"
    alp_tb_badge = ""
    alp_hdr_tag = "OFFLINE"
    mirror = alpaca_mirror if isinstance(alpaca_mirror, dict) else st.get("alpaca_mirror")
    acct_src = alpaca_summary if (alpaca_summary and alpaca_summary.get("equity")) else (mirror if (mirror and mirror.get("equity")) else None)
    if acct_src and acct_src.get("equity"):
        aeq = float(acct_src["equity"])
        alast = float(acct_src.get("last_equity", aeq))
        dpnl = aeq - alast
        dpct = (dpnl / alast * 100.0) if alast > 0 else 0.0
        dc = "#008000" if dpnl >= 0 else "#c00000"
        bp = float(acct_src.get("buying_power", 0.0))
        is_live_alp = bool(alpaca_summary and alpaca_summary.get("equity"))
        upd_short = str((mirror or {}).get("updated_trt", ""))[11:16]
        alp_hdr_tag = f"LIVE · {upd_short}" if (is_live_alp and upd_short) else ("LIVE" if is_live_alp else (f"SYNC {upd_short}" if upd_short else "CACHED"))

        # Compact per-ticker Alpaca positions & server-side GTC stops table
        alp_pos_map = (mirror or {}).get("positions", {}) if isinstance(mirror, dict) else {}
        alp_stp_map = (mirror or {}).get("stops", {}) if isinstance(mirror, dict) else {}
        alp_pnd_map = (mirror or {}).get("pending_orders", {}) if isinstance(mirror, dict) else {}
        alp_msg_map = (mirror or {}).get("sync_msgs", {}) if isinstance(mirror, dict) else {}

        alp_rows = ""
        sym_to_asset = {"GLD": "GOLD", "SLV": "SILVER", "SPY": "SPX", "QQQ": "NSX"}
        for sym in ("GLD", "SLV", "SPY", "QQQ"):
            pos_a = alp_pos_map.get(sym)
            stp_a = alp_stp_map.get(sym)
            pnd_a = alp_pnd_map.get(sym) or []
            smsg = alp_msg_map.get(sym_to_asset[sym], "")
            if pos_a and pos_a.get("qty", 0) != 0:
                q_s = int(pos_a["qty"])
                side_b = "<span class='b-buy' style='padding:0 3px;font-size:9px'>L</span>" if q_s > 0 else "<span class='b-sell' style='padding:0 3px;font-size:9px'>S</span>"
                mv_k = float(pos_a.get("mkt_val", 0.0))
                up = float(pos_a.get("upnl", 0.0))
                uc = "#008000" if up >= 0 else "#c00000"
                sh_txt = f"{q_s:+d} <span class='muted' style='font-size:9.5px'>(${mv_k/1000:.1f}k)</span>"
                up_txt = f"<b style='color:{uc}'>${up:+,.2f}</b>"
                if stp_a and float(stp_a.get("stop_px", 0.0)) > 0:
                    st_lbl = "held" if stp_a.get("status") == "held" else "GTC"
                    sl_txt = f"<span style='color:#008000;font-weight:700' title='Server-side {st_lbl} Stop ({stp_a.get('qty',0)} sh {stp_a.get('side','')})'>${float(stp_a['stop_px']):.2f}</span>"
                elif pnd_a:
                    sl_txt = "<span style='color:#b45309;font-weight:700'>QUEUED</span>"
                else:
                    sl_txt = "<span style='color:#c00000;font-weight:700'>NONE!</span>"
                tip = f"{sym}: {pos_a['side']} {abs(q_s)} sh @ ${float(pos_a.get('avg_entry',0)):.2f} -> ${float(pos_a.get('px',0)):.2f} (Mkt ${mv_k:,.0f}, {float(pos_a.get('upnl_pct',0)):+.2f}%)"
                if smsg:
                    tip += f" | {smsg}"
            elif pnd_a:
                o0 = pnd_a[0]
                side_b = "<span class='b-buy' style='padding:0 3px;font-size:9px'>Q</span>" if o0.get("side") == "buy" else "<span class='b-sell' style='padding:0 3px;font-size:9px'>Q</span>"
                sh_txt = f"<span style='color:#b45309;font-weight:700'>{o0.get('side','').upper()} {o0.get('qty',0)}</span>"
                up_txt = "<span class='muted'>open</span>"
                sl_txt = (f"<span style='color:#b45309;font-weight:700'>${float(stp_a['stop_px']):.2f}</span>"
                          if (stp_a and float(stp_a.get("stop_px", 0.0)) > 0) else "<span class='muted'>pending</span>")
                tip = f"{sym}: Queued {o0.get('side','').upper()} {o0.get('qty',0)} sh ({o0.get('status','')})" + (f" | {smsg}" if smsg else "")
            else:
                side_b = "<span class='b-flat' style='padding:0 3px;font-size:9px'>—</span>"
                sh_txt = "<span class='muted'>0 sh</span>"
                up_txt = "<span class='muted'>—</span>"
                sl_txt = "<span class='muted'>—</span>"
                tip = f"{sym}: Flat (0 sh)" + (f" | {smsg}" if smsg else "")
            alp_rows += (
                f"<tr title=\"{html_lib.escape(tip)}\">"
                f"<td><b>{sym}</b> {side_b}</td>"
                f"<td class='num'>{sh_txt}</td>"
                f"<td class='num'>{up_txt}</td>"
                f"<td class='num'>{sl_txt}</td>"
                f"</tr>"
            )

        alp_tbl_html = ""
        if mirror and (alp_pos_map or alp_pnd_map or alp_msg_map):
            alp_tbl_html = (
                "<div style='margin-top:6px;border-top:1px solid #d4d0c8;padding-top:4px'>"
                "<div style='display:flex;justify-content:space-between;font-size:10px;color:#444;margin-bottom:3px'>"
                "<b>Mirror Positions &amp; GTC Stops</b><span class='muted'>hover row</span></div>"
                "<table style='font-size:10.5px'><thead><tr>"
                "<th>ETF</th><th class='num'>Qty</th><th class='num'>uPnL</th><th class='num'>GTC SL</th>"
                "</tr></thead><tbody>" + alp_rows + "</tbody></table></div>"
            )
        else:
            alp_tbl_html = "<div class='muted' style='margin-top:5px;border-top:1px solid #d4d0c8;padding-top:4px;font-size:10px'>Per-ticker positions populate on next cloud Alpaca sync.</div>"

        alp_nav_html = (
            f"<div class='kv'><span>Alpaca Equity</span><b>${aeq:,.2f}</b></div>"
            f"<div class='kv'><span>Today P&amp;L</span><b style='color:{dc}'>${dpnl:+,.2f} ({dpct:+.2f}%)</b></div>"
            f"<div class='kv'><span>Buying Power</span><b>${bp:,.2f}</b></div>"
            f"<div class='kv'><span>Sizing Cap</span><b>$10,000 Base (GTC Stops ON)</b></div>"
            f"{alp_tbl_html}"
        )
        alp_tb_badge = f"<span class='tb-chip'>Alpaca: <b>${aeq:,.2f}</b> (<span style='color:{dc}'>{dpnl:+,.2f}</span>)</span>"

    tot_ret = (st["equity"] / st["start_capital"] - 1.0) * 100.0
    wr = (st["wins"] / st["total_trades"] * 100.0) if st["total_trades"] > 0 else 0.0
    dd = (st["equity"] / st["peak_equity"] - 1.0) * 100.0
    if st.get("brake_on", False):
        rel_px = float(st.get("trough_eq", st["equity"])) * 1.10
        brake_lbl = f"<b style='color:#c00000'>0.55x ON (Rel &ge; ${rel_px:,.0f})</b>"
    else:
        arm_px = float(st.get("anchor_peak", st["peak_equity"])) * 0.80
        brake_lbl = f"<b style='color:#008000'>1.00x (-20%/+10% @ ${arm_px:,.0f})</b>"
    reg_col = "#c00000" if macro["vix_ratio"] >= 1.0 else ("#b45309" if macro["vix_ratio"] >= 0.90 else "#008000")
    vix_sess_live = bool(macro.get("vix_session_live", False))
    vix_gth = macro.get("vix_gth")
    if vix_sess_live:
        vix_sess_tag = "<span style='background:#dcfce7;color:#166534;border:1px solid #86efac;padding:0 4px;font-size:9px;font-weight:700;margin-left:4px'>LIVE US</span>"
        vix_sess_tip = "Live synchronized US options session (^VIX and ^VIX3M both actively printing 09:30–16:15 NY)."
        gth_note = ""
    else:
        vix_sess_tag = "<span style='background:#f1f5f9;color:#475569;border:1px solid #cbd5e1;padding:0 4px;font-size:9px;font-weight:700;margin-left:4px'>US CLOSE · FLAT</span>"
        gth_str = f" Overnight GTH VIX is {float(vix_gth):.2f} (not mixed with stale VIX3M)." if (vix_gth is not None) else ""
        vix_sess_tip = f"Held flat at last synchronized US close ({macro['asof_date']}) while ^VIX3M is closed outside 09:30–16:15 NY.{gth_str}"
        gth_note = (f" <span class='muted' title='Overnight CBOE Global Trading Hours VIX quote (informational only; excluded from VIX/VIX3M while VIX3M is closed)'>(GTH {float(vix_gth):.2f})</span>"
                    if (vix_gth is not None and abs(float(vix_gth) - float(macro['vix'])) >= 0.05) else "")
    now_utc = datetime.now(timezone.utc)
    tr_now_str = now_utc.astimezone(TR_TZ).strftime("%Y-%m-%d %H:%M TRT")
    ny_now_str = now_utc.astimezone(NY_TZ).strftime("%H:%M NY")
    iso_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    next_dec_iso, next_dec_trt = _next_tf4_decision_dt(now_utc, st.get("last_date"))

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TF4-VTR-CHAMP — MetaTrader 5 Paper Terminal</title>
<script src="https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  *{{box-sizing:border-box}}
  body{{background:#3a6ea5;background-image:linear-gradient(135deg,#2b547e 0%,#1f3b5c 100%);color:#111;font-family:'Tahoma','Segoe UI',Arial,sans-serif;font-size:12px;margin:0;padding:10px}}
  .mt5-win{{max-width:1340px;margin:0 auto;background:#ece9d8;border:2px solid #003c74;box-shadow:0 10px 28px rgba(0,0,0,.45)}}
  .titlebar{{background:linear-gradient(90deg,#0a246a 0%,#3a6ea5 65%,#7ca6d8 100%);color:#fff;padding:5px 10px;display:flex;justify-content:space-between;align-items:center;font-weight:700;font-size:12px;gap:8px;flex-wrap:wrap}}
  .menubar{{background:#ece9d8;border-bottom:1px solid #aca899;padding:3px 8px;display:flex;gap:14px;font-size:11px;color:#222;flex-wrap:wrap}}
  .toolbar{{background:#f3f1e6;border-bottom:1px solid #aca899;padding:5px 8px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:11px}}
  .tb-btn{{background:#ece9d8;border:1px solid #808080;border-top-color:#fff;border-left-color:#fff;padding:2px 8px;font-weight:700;display:inline-flex;align-items:center;gap:5px}}
  .tb-chip{{background:#fff;border:1px inset #999;padding:2px 8px;font-family:Consolas,monospace;font-size:11px}}
  .workspace{{display:grid;grid-template-columns:285px 1fr;gap:4px;padding:4px;background:#808080}}
  .pane{{background:#ece9d8;border:1px solid #fff;border-right-color:#666;border-bottom-color:#666;display:flex;flex-direction:column;min-width:0}}
  .pane-hdr{{background:linear-gradient(180deg,#d8d4c4 0%,#bfb9a4 100%);border-bottom:1px solid #808080;padding:3px 7px;font-weight:700;font-size:11px;color:#111;display:flex;justify-content:space-between;align-items:center}}
  .pane-body{{background:#fff;flex:1;overflow-x:auto}}
  .nav-body{{background:#f8f7f2;padding:7px 9px;font-size:11px}}
  .kv{{display:flex;justify-content:space-between;padding:2px 0;border-bottom:1px dotted #d8d4c4;font-family:Consolas,monospace}}
  .kv span{{color:#444;font-family:Tahoma,sans-serif}}
  .toolbox{{margin:0 4px 4px 4px;background:#ece9d8;border:1px solid #fff;border-right-color:#666;border-bottom-color:#666}}
  .tb-pane{{display:none;background:#fff;overflow-x:auto;min-height:165px}} .tb-pane.active{{display:block}}
  .mt5-tabs{{background:#d8d4c4;border-top:1px solid #808080;display:flex;gap:2px;padding:3px 6px 0 6px;flex-wrap:wrap}}
  .mt5-tab{{background:#dcd8c8;border:1px solid #808080;border-bottom:none;padding:4px 12px;cursor:pointer;font-size:11px;font-weight:700;color:#333;border-radius:2px 2px 0 0}}
  .mt5-tab.active{{background:#fff;color:#0a246a;position:relative;top:1px;padding-bottom:5px}}
  table{{width:100%;border-collapse:collapse;font-size:11px}}
  th{{background:linear-gradient(180deg,#f5f4ee 0%,#dfdcd0 100%);border-right:1px solid #c5c2b4;border-bottom:1px solid #999;padding:4px 7px;text-align:left;color:#222;font-weight:700;white-space:nowrap}}
  td{{padding:4px 7px;border-bottom:1px solid #e6e4dc;border-right:1px solid #f0eee6;vertical-align:top}}
  tr:nth-child(even) td{{background:#f9f8f4}}
  tr:hover td{{background:#e8f1fb}}
  .num{{text-align:right;font-family:Consolas,monospace;white-space:nowrap}}
  .muted{{color:#666}}
  .tag-buy{{background:#e6f4ea;color:#007a00;border:1px solid #86c993;padding:1px 5px;font-weight:700;font-size:10px;text-transform:uppercase}}
  .tag-sell{{background:#fde8e8;color:#c00000;border:1px solid #e5989b;padding:1px 5px;font-weight:700;font-size:10px;text-transform:uppercase}}
  .tag-flat{{background:#eeeeee;color:#555;border:1px solid #bbb;padding:1px 5px;font-weight:700;font-size:10px;text-transform:uppercase}}
  .summary-bar{{background:#ece9d8;border-top:1px solid #999;padding:5px 8px;display:flex;flex-wrap:wrap;gap:14px;font-family:Consolas,monospace;font-size:11px;font-weight:700;color:#111}}
  .statusbar{{background:#ece9d8;border-top:1px solid #aca899;padding:3px 8px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:11px;color:#333}}
  .sb-cell{{border:1px inset #bbb;padding:1px 7px;background:#f4f3ec}}
  .win-switcher{{background:#1e293b;color:#cbd5e1;padding:4px 8px;display:flex;gap:6px;align-items:center;border-bottom:2px solid #0f172a;font-size:11px;flex-wrap:wrap}}
  .win-btn{{padding:4px 10px;border:1px solid #475569;background:#334155;color:#e2e8f0;text-decoration:none;font-weight:700;border-radius:2px}}
  .win-btn:hover{{background:#475569}}
  .win-btn.active{{background:#00ff00;color:#000;border-color:#00cc00}}
  .tf-btn{{background:#dcd8c8;border:1px solid #666;padding:1px 6px;font-size:10px;font-family:Consolas,monospace;font-weight:700;cursor:pointer;color:#111}}
  .tf-btn.active{{background:#000;color:#00ff00;border-color:#00a000}}
  .lwc-shell{{position:relative;background:#000;width:100%}}
  .lwc-hud{{position:absolute;top:4px;left:8px;z-index:5;pointer-events:none;font-family:Consolas,monospace;font-size:11px;color:#00ff00;text-shadow:0 0 3px #000}}
  .lwc-hud-sub{{position:absolute;top:4px;left:8px;z-index:5;pointer-events:none;font-family:Consolas,monospace;font-size:10px;color:#00e5ff;text-shadow:0 0 3px #000}}
  .next-dec-chip{{background:#fffbeb;border:1px solid #b45309;color:#111}}
  .xr-btn{{background:#f3f1e6;border:1px solid #999;border-radius:2px;padding:1px 6px;font-family:Consolas,monospace;font-size:10.5px;font-weight:700;color:#0a246a;cursor:pointer;display:inline-flex;align-items:center;gap:4px}}
  .xr-btn:hover,.xr-btn.open{{background:#e0ecff;border-color:#0a246a}}
  .xr-ico{{display:inline-flex;align-items:center;justify-content:center;width:13px;height:13px;border-radius:50%;background:#0a246a;color:#fff;font-family:Georgia,serif;font-style:italic;font-size:9px;font-weight:700;line-height:1}}
  .xr-row{{display:none}}
  .xr-row.open{{display:table-row}}
  .xr-cell{{background:#f6f4ec !important;padding:6px 10px 8px 10px !important;border-bottom:1px solid #b8b29e !important}}
  .xr-bubble{{position:relative;background:#fffef2;border:1px solid #b45309;border-left:4px solid #0a246a;border-radius:3px;padding:7px 10px;box-shadow:0 2px 6px rgba(0,0,0,.12);font-size:11px;line-height:1.45}}
  .xr-bubble::before{{content:'';position:absolute;top:-6px;right:48px;width:10px;height:10px;background:#fffef2;border-top:1px solid #b45309;border-left:1px solid #b45309;transform:rotate(45deg)}}
  .xr-hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px dotted #d6ccb2;padding-bottom:4px;margin-bottom:5px;color:#0a246a;font-size:11px}}
  .xr-close{{background:transparent;border:1px solid #ccc;color:#555;cursor:pointer;font-size:10px;padding:0 5px;border-radius:2px}}
  .xr-close:hover{{background:#fee2e2;color:#b91c1c;border-color:#fca5a5}}
  .xr-line{{margin:2px 0;font-family:Consolas,monospace;font-size:10.5px;color:#222}}
  .xr-k{{font-family:Tahoma,sans-serif;font-weight:700;color:#444}}
  .xr-v{{color:#111}}
  .mw-click{{cursor:pointer}}
  .mw-click:hover td{{background:#dbeafe!important}}
  .sym-sep{{display:inline-block;width:1px;height:13px;background:rgba(255,255,255,.35);margin:0 2px}}
  @media(max-width:860px){{.workspace{{grid-template-columns:1fr}}}}
</style></head><body>
<div class="mt5-win">
  <div class="win-switcher">
    <span style="font-weight:700;color:#94a3b8;margin-right:4px">TERMINAL WINDOWS:</span>
    <a class="win-btn active" href="index.html">Window 1: TF4-VTR-CHAMP · TradFi (Alpaca $10k)</a>
    <a class="win-btn" href="h22.html">Window 2: L8-H22_ZERO_RUIN · Crypto Perps 1H (Hyperliquid Testnet)</a>
  </div>
  <div class="titlebar">
    <div>▣ TF4-VTR-CHAMP — MetaTrader 5 Cloud Paper Terminal (Trial N=11)</div>
    <div style="font-family:Consolas,monospace;font-weight:400;font-size:11px">
      Türkiye: <b>{tr_now_str}</b> <span id="ageBadge" style="color:#a7f3d0;font-weight:700"></span> · ({ny_now_str})
    </div>
  </div>
  <div class="menubar">
    <span><u>F</u>ile</span><span><u>V</u>iew</span><span><u>I</u>nsert</span><span><u>C</u>harts</span><span><u>T</u>ools</span><span><u>W</u>indow</span><span><u>H</u>elp</span>
  </div>
  <div class="toolbar">
    <span class="tb-btn"><span style="color:#00a000">▶</span> Algo Trading: ON</span>
    <span class="tb-chip next-dec-chip" title="Daily TF4 signal &amp; regime evaluation runs after 16:10 NY US market close (autopilot tick @ 16:35 NY Mon–Fri). 24/5 COMEX Gold/Silver stops are checked every 30m.">⏱ Next Decision: <b id="nextDecCountdown" style="color:#b45309">--h --m --s</b> <span class="muted" style="font-size:10px">({next_dec_trt})</span></span>
    <span class="tb-chip" title="{html_lib.escape(vix_sess_tip)}">VIX/VIX3M: <b style="color:{reg_col}">{macro['vix_ratio']:.4f} ({macro['regime']})</b>{vix_sess_tag}</span>
    <span class="tb-chip">VIX: <b>{macro['vix']:.2f}</b>{gth_note} · 3M: <b>{macro['vix3m']:.2f}</b> · TLT 20d: <b>{macro['tlt_20d']*100:+.2f}%</b></span>
    <span class="tb-chip">Idle Cash: <b style="color:#0a246a">${idle_cash_1k:,.2f}</b> (Free Margin: <b>${free_margin_1k:,.0f}</b>)</span>
    {alp_tb_badge}
  </div>

  <div class="workspace">
    <!-- LEFT SIDEBAR: MT5 Market Watch + Navigator / Account -->
    <div style="display:flex;flex-direction:column;gap:4px">
      <div class="pane">
        <div class="pane-hdr"><span>Market Watch: {tr_now_str[11:16]} TRT</span><span>4 Symbols</span></div>
        <div class="pane-body">
          <table><thead><tr><th>Symbol</th><th class="num">Price</th><th class="num">5d %</th><th>Pos</th></tr></thead>
          <tbody>{mw_rows}</tbody></table>
        </div>
      </div>
      <div class="pane">
        <div class="pane-hdr"><span>Account &amp; Idle Cash ($1,000 Ledger)</span><span>8x Cap</span></div>
        <div class="nav-body">
          <div class="kv"><span>Balance (Cash)</span><b>${st['cash']:,.2f}</b></div>
          <div class="kv"><span>Equity</span><b style="color:{'#008000' if tot_ret>=0 else '#c00000'}">${st['equity']:,.2f} ({tot_ret:+.2f}%)</b></div>
          <div class="kv"><span>Idle Cash (Free)</span><b style="color:#0a246a">${idle_cash_1k:,.2f}</b></div>
          <div class="kv"><span>Free Buying Power</span><b>${free_margin_1k:,.0f} ({gross_lev_now:.2f}x / 8.0x)</b></div>
          <div class="kv"><span>Margin Level</span><b>{margin_lvl_pct:,.0f}%</b></div>
          <div class="kv"><span>Drawdown / Peak</span><b>{dd:.2f}% / ${st['peak_equity']:,.2f}</b></div>
          <div class="kv"><span>Brake (-20%→+10%)</span>{brake_lbl}</div>
          <div class="kv"><span>Closed Deals / WR</span><b>{st['total_trades']} ({wr:.1f}%)</b></div>
          <div class="kv"><span>Total Fees / Roll</span><b>-${st['total_fees']:.2f}</b></div>
        </div>
      </div>
      <div class="pane">
        <div class="pane-hdr"><span>Broker Mirror: Alpaca Paper</span><span>{alp_hdr_tag}</span></div>
        <div class="nav-body">{alp_nav_html}</div>
      </div>
    </div>

    <!-- RIGHT MAIN PANE: Retro MT5 Lightweight Charts + VIX/VIX3M + TradingView Candlestick Trade Charts -->
    <div class="pane">
      <div class="pane-hdr">
        <span id="chartTitleHdr">TF4_EQUITY, <span id="tfLbl">{plot_mode}</span> — Interactive Equity &amp; Trade Charts</span>
        <span style="display:flex;align-items:center;gap:3px;flex-wrap:wrap">
          <button id="btnModeEQ" class="tf-btn active" onclick="setChartMode('EQUITY')">Equity</button>
          <button id="btnModeGOLD" class="tf-btn" onclick="setChartMode('GOLD')">GOLD</button>
          <button id="btnModeSILVER" class="tf-btn" onclick="setChartMode('SILVER')">SILVER</button>
          <button id="btnModeSPX" class="tf-btn" onclick="setChartMode('SPX')">SPX</button>
          <button id="btnModeNSX" class="tf-btn" onclick="setChartMode('NSX')">NSX</button>
          <span class="sym-sep"></span>
          <button id="btnH1" class="tf-btn active" onclick="setChartTF('H1')">H1</button>
          <button id="btnD1" class="tf-btn" onclick="setChartTF('D1')">D1</button>
          <button class="tf-btn" onclick="resetChartZoom()">Fit</button>
          <span style="margin-left:5px;font-weight:400">Close: {st.get('last_date','—')}</span>
        </span>
      </div>
      <div class="pane-body" style="background:#000;padding:2px">
        <div id="lwcMainWrap" style="display:none">
          <div class="lwc-shell" style="border-bottom:1px solid #333">
            <div id="hudEq" class="lwc-hud"></div>
            <div id="lwcEq" style="width:100%;height:235px"></div>
          </div>
          <div class="lwc-shell">
            <div id="hudInd" class="lwc-hud-sub"></div>
            <div id="lwcInd" style="width:100%;height:110px"></div>
          </div>
        </div>
        <div id="lwcTradeWrap" style="display:none">
          <div class="lwc-shell">
            <div id="hudTrade" class="lwc-hud" style="color:#e2e8f0"></div>
            <div id="lwcTrade" style="width:100%;height:346px"></div>
          </div>
        </div>
        <div id="svgFallback">{svg_chart}</div>
      </div>
    </div>
  </div>

  <!-- BOTTOM DOCK: Classic MT5 Toolbox with Bottom Tabs -->
  <div class="toolbox">
    <div class="pane-hdr"><span>Toolbox — TF4-VTR-CHAMP Live Execution &amp; Risk</span><span>Total Stop Risk: -${total_sl_risk:,.2f} ($10k: -${total_sl_risk*10:,.0f})</span></div>

    <div id="tTrade" class="tb-pane active">
      <table>
        <thead><tr><th>Symbol</th><th class="num">Ticket</th><th>Time</th><th>Type</th><th class="num">Volume (Lev)</th><th class="num">Price</th><th class="num">S / L</th><th class="num">T / P</th><th class="num">Live Price</th><th class="num">Swap</th><th class="num">Profit ($)</th></tr></thead>
        <tbody>{trade_rows}</tbody>
      </table>
      <div class="summary-bar">
        <span>Balance: ${st['cash']:,.2f}</span>
        <span>Equity: ${st['equity']:,.2f}</span>
        <span>Idle Cash: ${idle_cash_1k:,.2f}</span>
        <span>Margin Used: ${used_margin_1k:,.2f}</span>
        <span>Free Margin: ${free_margin_1k:,.0f}</span>
        <span style="margin-left:auto;color:{'#008000' if total_upnl>=0 else '#c00000'}">Floating P/L: ${total_upnl:+,.2f}</span>
      </div>
    </div>

    <div id="tSignals" class="tb-pane">
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-bottom:1px solid #bbb">1. Regime Conditions Map (VIX/VIX3M Live = {macro['vix_ratio']:.4f} · {macro['regime']})</div>
      {regime_cards_html}
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-bottom:1px solid #bbb">2. Signal GO / NO-GO Checklist Per Asset (Exact Conditions Across Every Regime)</div>
      <table>
        <thead><tr><th>Asset</th><th>GO / NO Count</th><th>All Regime Setups &amp; Live Condition Checks</th></tr></thead>
        <tbody>{sig_matrix_rows}</tbody>
      </table>
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-top:1px solid #999;border-bottom:1px solid #bbb;margin-top:4px">3. Last Signal &amp; Live Justification (Why Each Asset Is Buy / Sell / Flat)</div>
      <table>
        <thead><tr><th>Symbol</th><th>Active Pos</th><th>Live Signal</th><th>Exact Justification &amp; Indicators</th><th>Next Flip / Exit Trigger</th></tr></thead>
        <tbody>{sig_rows}</tbody>
      </table>
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-top:1px solid #999;border-bottom:1px solid #bbb;margin-top:4px">4. Current Positions — Exact Stop-Loss ($) &amp; Take-Profit ($)</div>
      <table>
        <thead><tr><th>Symbol</th><th>Type</th><th class="num">Entry → Live</th><th class="num">Stop-Loss ($ Risk)</th><th class="num">Take-Profit ($ Value / Rule)</th><th>Auto-Exit Rule</th></tr></thead>
        <tbody>{risk_rows}</tbody>
      </table>
    </div>

    <div id="tStats" class="tb-pane">
      {stats_macro_strip}
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-bottom:1px solid #bbb">1. Equity Indices — Live Price vs 200d SMA &amp; 50d SMA (Structural Bear / Flush Gates)</div>
      <table>
        <thead><tr><th>Index</th><th class="num">Live Price</th><th class="num">200d SMA</th><th>Price vs 200d SMA</th><th>200d Trend</th><th class="num">50d SMA (%)</th><th class="num">5d Ret</th><th class="num">5d ADR (Stop)</th><th>Equity Gate Status</th></tr></thead>
        <tbody>{stats_idx_rows}</tbody>
      </table>
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-top:1px solid #999;border-bottom:1px solid #bbb;margin-top:4px">2. Precious Metals (24/5 COMEX) — Price vs 50d / 200d SMA &amp; NSX Relative Strength</div>
      <table>
        <thead><tr><th>Metal</th><th class="num">Live 24/5 Price</th><th class="num">50d SMA (%)</th><th>50d Trend</th><th class="num">200d SMA (%)</th><th class="num">5d Ret</th><th class="num">20d Ret (vs NSX)</th><th class="num">5d ADR (Stop)</th></tr></thead>
        <tbody>{stats_met_rows}</tbody>
      </table>
    </div>

    <div id="tHistory" class="tb-pane">
      <table>
        <thead><tr><th class="num">Deal</th><th>Symbol</th><th>Type</th><th>Open Date</th><th>Close Date</th><th class="num">Open Px</th><th class="num">Close Px</th><th class="num">Profit (ROI)</th><th>Exit Reason <span class="muted" style="font-weight:400">(click)</span></th></tr></thead>
        <tbody>{tr_rows}</tbody>
      </table>
    </div>

    <div id="tJournal" class="tb-pane">
      <table>
        <thead><tr><th>Execution &amp; Signal Journal (Newest First)</th></tr></thead>
        <tbody>{journal_rows}</tbody>
      </table>
    </div>

    <div class="mt5-tabs">
      <button class="mt5-tab active" onclick="mtTab('tTrade',this)">Trade ({len(st['positions'])})</button>
      <button class="mt5-tab" onclick="mtTab('tSignals',this)">Signals, Justification &amp; TP/SL ($)</button>
      <button class="mt5-tab" onclick="mtTab('tStats',this)">Stats (200d SMA)</button>
      <button class="mt5-tab" onclick="mtTab('tHistory',this)">History ({st['total_trades']})</button>
      <button class="mt5-tab" onclick="mtTab('tJournal',this)">Journal</button>
    </div>
  </div>

  <div class="statusbar">
    <span class="sb-cell">● Connected (Cloud Autopilot · cron-job.org)</span>
    <span class="sb-cell">Metals: 24/5 Live COMEX (GC=F, SI=F) · Equities: US Hours (SPY, QQQ) · Signal @ 00:35 TRT</span>
    <span class="sb-cell">Server-Side Alpaca GTC Stops: ARMED</span>
  </div>
</div>
<script>
function mtTab(id, btn){{
  document.querySelectorAll('.tb-pane').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.mt5-tab').forEach(b=>b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
function toggleExitInfo(btn){{
  const id = btn.getAttribute('data-target');
  const row = document.getElementById(id);
  if (!row) return;
  const opening = !row.classList.contains('open');
  row.classList.toggle('open', opening);
  btn.classList.toggle('open', opening);
}}
function closeExitInfo(btn){{
  const row = btn.closest('tr.xr-row');
  if (!row) return;
  row.classList.remove('open');
  const trig = document.querySelector(`.xr-btn[data-target="${{row.id}}"]`);
  if (trig) trig.classList.remove('open');
}}
(function(){{
  const updAge = () => {{
    const mins = Math.max(0, Math.floor((Date.now() - Date.parse("{iso_utc}")) / 60000));
    const txt = mins < 60 ? `(${{mins}}m ago)` : `(${{Math.floor(mins/60)}}h ${{mins%60}}m ago)`;
    const el = document.getElementById("ageBadge");
    if (el) el.textContent = txt;
  }};
  updAge();
  setInterval(updAge, 30000);

  const targetMs = Date.parse("{next_dec_iso}");
  const cdEl = document.getElementById("nextDecCountdown");
  const pad = n => String(n).padStart(2, '0');
  const tickDec = () => {{
    if (!cdEl || !Number.isFinite(targetMs)) return;
    const diff = Math.floor((targetMs - Date.now()) / 1000);
    if (diff > 0) {{
      const d = Math.floor(diff / 86400);
      const h = Math.floor((diff % 86400) / 3600);
      const m = Math.floor((diff % 3600) / 60);
      const s = diff % 60;
      cdEl.textContent = d > 0 ? `${{d}}d ${{pad(h)}}h ${{pad(m)}}m ${{pad(s)}}s` : (h > 0 ? `${{h}}h ${{pad(m)}}m ${{pad(s)}}s` : `${{m}}m ${{pad(s)}}s`);
    }} else if (diff > -900) {{
      cdEl.textContent = "Evaluating close...";
    }} else {{
      cdEl.textContent = "Due (refresh)";
    }}
  }};
  tickDec();
  setInterval(tickDec, 1000);
}})();

(function(){{
  const DATA = {lwc_payload_json};
  if (typeof LightweightCharts === 'undefined') return;
  const wrap = document.getElementById('lwcMainWrap');
  const fb = document.getElementById('svgFallback');
  const eqEl = document.getElementById('lwcEq');
  const indEl = document.getElementById('lwcInd');
  if (!wrap || !eqEl || !indEl) return;
  if ((DATA.H1.eq.length < 2) && (DATA.D1.eq.length < 2)) return;

  wrap.style.display = 'block';
  if (fb) fb.style.display = 'none';

  const baseOpts = (showTime) => ({{
    layout: {{ background: {{ type: 'solid', color: '#000000' }}, textColor: '#9fb89f', fontFamily: 'Consolas, monospace', fontSize: 10 }},
    grid: {{ vertLines: {{ color: '#1a2e1a', style: 1 }}, horzLines: {{ color: '#1e361e', style: 1 }} }},
    crosshair: {{ mode: 0, vertLine: {{ color: '#4ade80', width: 1, style: 2, labelBackgroundColor: '#00a000' }}, horzLine: {{ color: '#4ade80', width: 1, style: 2, labelBackgroundColor: '#00a000' }} }},
    rightPriceScale: {{ borderColor: '#2a4a2a', scaleMargins: {{ top: 0.14, bottom: 0.10 }} }},
    timeScale: {{ borderColor: '#2a4a2a', timeVisible: true, secondsVisible: false, visible: showTime }},
    handleScroll: true, handleScale: true,
  }});

  const eqChart = LightweightCharts.createChart(eqEl, baseOpts(false));
  const indChart = LightweightCharts.createChart(indEl, baseOpts(true));

  const eqSeries = eqChart.addAreaSeries({{
    lineColor: '#00ff00', lineWidth: 2,
    topColor: 'rgba(0, 255, 0, 0.16)', bottomColor: 'rgba(0, 255, 0, 0.00)',
    priceLineColor: '#00a000', crosshairMarkerVisible: true, crosshairMarkerRadius: 4,
    priceFormat: {{ type: 'price', precision: 2, minMove: 0.01 }},
  }});
  eqSeries.createPriceLine({{ price: 1000.0, color: '#008800', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'Start' }});

  const indSeries = indChart.addLineSeries({{
    color: '#00e5ff', lineWidth: 2, priceLineVisible: true,
    priceFormat: {{ type: 'price', precision: 4, minMove: 0.0001 }},
  }});
  indSeries.createPriceLine({{ price: 0.90, color: '#d97706', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'Stress' }});
  indSeries.createPriceLine({{ price: 1.00, color: '#ef4444', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'Panic' }});

  let syncing = false;
  eqChart.timeScale().subscribeVisibleLogicalRangeChange(r => {{
    if (syncing || !r) return; syncing = true; indChart.timeScale().setVisibleLogicalRange(r); syncing = false;
  }});
  indChart.timeScale().subscribeVisibleLogicalRangeChange(r => {{
    if (syncing || !r) return; syncing = true; eqChart.timeScale().setVisibleLogicalRange(r); syncing = false;
  }});

  let curTF = DATA.defaultMode;
  let curStats = {{ hi: 1000, lo: 1000, last: 1000, lastInd: DATA.nowVixRatio }};
  const fmtT = (t) => {{
    if (typeof t === 'string') return t;
    const d = new Date(t * 1000);
    return d.toISOString().slice(0, 16).replace('T', ' ') + ' TRT';
  }};
  const setHud = (eqVal, indVal, tLabel) => {{
    const lbl = curTF === 'H1' ? 'H1 Live' : 'D1';
    const ts = tLabel ? `  [${{tLabel}}]` : '';
    document.getElementById('hudEq').textContent =
      `TF4_EQUITY,${{lbl}}  Start:1000.00  High:${{curStats.hi.toFixed(2)}}  Low:${{curStats.lo.toFixed(2)}}  Eq:${{eqVal.toFixed(2)}}${{ts}}`;
    document.getElementById('hudInd').textContent =
      `VIX/VIX3M(1) ${{indVal.toFixed(4)}}  [<0.90 Contango | 0.90-1.00 Stress | >=1.00 Panic]`;
  }};

  let eqByT = new Map(), indByT = new Map();
  let syncingX = false;
  const syncCrosshair = (srcIsEq, param) => {{
    if (syncingX) return;
    if (!param || !param.time) {{
      setHud(curStats.last, curStats.lastInd, '');
      syncingX = true;
      (srcIsEq ? indChart : eqChart).clearCrosshairPosition();
      syncingX = false;
      return;
    }}
    const ev = eqByT.has(param.time) ? eqByT.get(param.time) : curStats.last;
    const iv = indByT.has(param.time) ? indByT.get(param.time) : curStats.lastInd;
    setHud(ev, iv, fmtT(param.time));
    syncingX = true;
    if (srcIsEq && indByT.has(param.time)) indChart.setCrosshairPosition(iv, param.time, indSeries);
    else if (!srcIsEq && eqByT.has(param.time)) eqChart.setCrosshairPosition(ev, param.time, eqSeries);
    syncingX = false;
  }};
  eqChart.subscribeCrosshairMove(p => syncCrosshair(true, p));
  indChart.subscribeCrosshairMove(p => syncCrosshair(false, p));

  window.setChartTF = function(tf) {{
    if (!DATA[tf] || DATA[tf].eq.length < 2) return;
    curTF = tf;
    eqByT = new Map(DATA[tf].eq.map(p => [p.time, p.value]));
    indByT = new Map(DATA[tf].ind.map(p => [p.time, p.value]));
    eqSeries.setData(DATA[tf].eq);
    indSeries.setData(DATA[tf].ind);
    const vals = DATA[tf].eq.map(p => p.value);
    const ivals = DATA[tf].ind.map(p => p.value);
    curStats = {{ hi: Math.max(...vals), lo: Math.min(...vals), last: vals[vals.length - 1], lastInd: ivals[ivals.length - 1] }};
    eqChart.timeScale().fitContent();
    indChart.timeScale().fitContent();
    setHud(curStats.last, curStats.lastInd, '');
    const tfLbl = document.getElementById('tfLbl');
    if (tfLbl) tfLbl.textContent = tf === 'H1' ? 'H1 Live' : 'D1';
    document.getElementById('btnH1').classList.toggle('active', tf === 'H1');
    document.getElementById('btnD1').classList.toggle('active', tf === 'D1');
  }};

  // --- TradingView Candlestick Trade Charts (Entries, Exits & Live Stop Lines) ---
  const TRADE_DATA = {trade_charts_json};
  const tradeWrap = document.getElementById('lwcTradeWrap');
  const tradeEl = document.getElementById('lwcTrade');
  const hudTrade = document.getElementById('hudTrade');
  let tradeChart = null, candleSeries = null, activeLines = [], curMode = 'EQUITY';
  let curTradeAsset = null, candleByT = new Map();

  function ensureTradeChart() {{
    if (tradeChart || !tradeEl) return;
    tradeChart = LightweightCharts.createChart(tradeEl, {{
      width: Math.max(tradeEl.clientWidth || wrap.clientWidth || 680, 320),
      height: 346,
      layout: {{ background: {{ type: 'solid', color: '#0d1117' }}, textColor: '#cbd5e1', fontFamily: 'Consolas, monospace', fontSize: 10.5 }},
      grid: {{ vertLines: {{ color: '#1e293b', style: 1 }}, horzLines: {{ color: '#1e293b', style: 1 }} }},
      crosshair: {{ mode: 0, vertLine: {{ color: '#64748b', style: 2, labelBackgroundColor: '#1e293b' }}, horzLine: {{ color: '#64748b', style: 2, labelBackgroundColor: '#1e293b' }} }},
      rightPriceScale: {{ borderColor: '#334155', scaleMargins: {{ top: 0.14, bottom: 0.12 }} }},
      timeScale: {{ borderColor: '#334155', timeVisible: false, rightOffset: 4 }},
    }});
    candleSeries = tradeChart.addCandlestickSeries({{
      upColor: '#26a69a', downColor: '#ef5350',
      borderUpColor: '#26a69a', borderDownColor: '#ef5350',
      wickUpColor: '#26a69a', wickDownColor: '#ef5350',
    }});
    tradeChart.subscribeCrosshairMove(param => {{
      if (!curTradeAsset || !TRADE_DATA[curTradeAsset]) return;
      const td = TRADE_DATA[curTradeAsset];
      const bar = (param && param.time && candleByT.has(param.time)) ? candleByT.get(param.time) : td.candles[td.candles.length - 1];
      renderTradeHud(td, bar);
    }});
  }}

  function renderTradeHud(td, bar) {{
    if (!hudTrade || !bar) return;
    const p = td.precision || 2;
    let posTxt = `FLAT · Closed:${{td.closed_cnt}} (${{td.net_real >= 0 ? '+' : ''}}$${{td.net_real.toFixed(2)}})`;
    if (td.open) {{
      const sgn = td.open.upnl >= 0 ? '+' : '';
      posTxt = `OPEN ${{td.open.side}} @ ${{td.open.entry.toFixed(p)}} | SL ${{td.open.stop.toFixed(p)}} | uPnL ${{sgn}}$${{td.open.upnl.toFixed(2)}}`;
    }}
    hudTrade.textContent = `${{td.asset}} (${{td.ticker}}) D1 [${{bar.time}}]  O:${{bar.open.toFixed(p)}} H:${{bar.high.toFixed(p)}} L:${{bar.low.toFixed(p)}} C:${{bar.close.toFixed(p)}}  |  ${{posTxt}}`;
  }}

  window.setChartMode = function(mode) {{
    curMode = mode;
    ['EQUITY', 'GOLD', 'SILVER', 'SPX', 'NSX'].forEach(m => {{
      const b = document.getElementById(m === 'EQUITY' ? 'btnModeEQ' : 'btnMode' + m);
      if (b) b.classList.toggle('active', m === mode);
    }});
    const isEq = (mode === 'EQUITY');
    document.getElementById('btnH1').style.display = isEq ? '' : 'none';
    document.getElementById('btnD1').style.display = isEq ? '' : 'none';
    const hdr = document.getElementById('chartTitleHdr');
    if (isEq) {{
      wrap.style.display = 'block';
      if (tradeWrap) tradeWrap.style.display = 'none';
      if (hdr) hdr.innerHTML = `TF4_EQUITY, <span id="tfLbl">${{curTF === 'H1' ? 'H1 Live' : 'D1'}}</span> — Interactive Equity &amp; Trade Charts`;
      eqChart.applyOptions({{ width: wrap.clientWidth }});
      indChart.applyOptions({{ width: wrap.clientWidth }});
      eqChart.timeScale().fitContent();
      indChart.timeScale().fitContent();
      return;
    }}
    const td = TRADE_DATA[mode];
    if (!td || !td.candles || td.candles.length < 2) return;
    wrap.style.display = 'none';
    if (tradeWrap) tradeWrap.style.display = 'block';
    ensureTradeChart();
    curTradeAsset = mode;
    candleByT = new Map(td.candles.map(c => [c.time, c]));
    candleSeries.applyOptions({{ priceFormat: {{ type: 'price', precision: td.precision || 2, minMove: td.minMove || 0.01 }} }});
    candleSeries.setData(td.candles);
    candleSeries.setMarkers(td.markers || []);
    for (const pl of activeLines) {{ try {{ candleSeries.removePriceLine(pl); }} catch(_) {{}} }}
    activeLines = [];
    for (const ln of (td.lines || [])) {{
      activeLines.push(candleSeries.createPriceLine({{
        price: ln.price, color: ln.color, lineWidth: 1, lineStyle: ln.style ?? 2,
        axisLabelVisible: true, title: ln.title,
      }}));
    }}
    if (hdr) hdr.textContent = `${{td.asset}} (${{td.ticker}}), D1 — TradingView Entries, Exits & Stop-Loss`;
    tradeChart.applyOptions({{ width: tradeWrap.clientWidth || wrap.clientWidth }});
    tradeChart.timeScale().fitContent();
    renderTradeHud(td, td.candles[td.candles.length - 1]);
  }};

  window.resetChartZoom = function() {{
    if (curMode === 'EQUITY') {{ eqChart.timeScale().fitContent(); indChart.timeScale().fitContent(); }}
    else if (tradeChart) {{ tradeChart.timeScale().fitContent(); }}
  }};

  new ResizeObserver(() => {{
    const w = (curMode === 'EQUITY' ? wrap.clientWidth : (tradeWrap ? tradeWrap.clientWidth : 0)) || wrap.clientWidth;
    if (w > 50) {{
      eqChart.applyOptions({{ width: w }});
      indChart.applyOptions({{ width: w }});
      if (tradeChart) tradeChart.applyOptions({{ width: w }});
    }}
  }}).observe(wrap.parentElement || wrap);

  setChartTF(curTF);
}})();
</script>
</body></html>"""
    for path in (DASH_HTML, INDEX_HTML):
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)


def run_paper_step(use_alpaca: bool = False):
    print("Fetching live Yahoo Finance feeds (^VIX, ^VIX3M, SPY, QQQ, GC=F [24/5], SI=F [24/5], GLD, SLV, TLT)...")
    feeds = {k: fetch_yahoo_daily(sym, "2y") for k, sym in YAHOO_SYMBOLS.items()}
    common_idx = feeds["SPY"].index
    for k in ("QQQ", "GC", "SI", "TLT", "VIX", "VIX3M"):
        common_idx = common_idx.intersection(feeds[k].index)
    common_idx = common_idx.sort_values()

    aligned = {k: feeds[k].reindex(common_idx).ffill() for k in feeds}
    vix_s = aligned["VIX"]["c"]
    vix3m_s = aligned["VIX3M"]["c"]
    vix20_s = vix_s.rolling(20, min_periods=20).mean()
    tlt20_s = aligned["TLT"]["c"] / aligned["TLT"]["c"].shift(20) - 1.0

    # Strict Daily-Close Discipline: only treat today's NY bar as CLOSED after 16:10 America/New_York!
    now_ny = datetime.now(NY_TZ)
    today_ny = pd.Timestamp(now_ny.strftime("%Y-%m-%d"))
    market_closed_today = (now_ny.hour > 16) or (now_ny.hour == 16 and now_ny.minute >= 10)

    closed_positions = [
        i for i, d in enumerate(common_idx)
        if (d < today_ny) or (d == today_ny and market_closed_today)
    ]

    st = load_state()
    last_dt = pd.Timestamp(st["last_date"]) if st["last_date"] else None
    # Anti-Yahoo-overnight-glitch guard: never regress to a stale date older than st["last_date"]
    if last_dt is not None and common_idx[-1] < last_dt:
        print(f"[SKIP] Yahoo returned stale daily feed ({common_idx[-1].strftime('%Y-%m-%d')} < {st['last_date']}). Preserving current state.")
        return

    all_events = []
    # Seamless one-time migration of open GOLD/SILVER positions from US-hours GLD/SLV to 24/5 COMEX GC=F/SI=F
    for asset, old_p, new_p in (("GOLD", "GLD", "GC"), ("SILVER", "SLV", "SI")):
        pos = st["positions"].get(asset)
        if pos and pos.get("proxy") == old_p:
            ent_dt = pd.Timestamp(pos["entry_date"])
            f_df = feeds[new_p]
            match_px = float(f_df.loc[ent_dt, "c"]) if ent_dt in f_df.index else float(f_df.loc[f_df.index <= ent_dt, "c"].iloc[-1])
            stop_pct = abs(pos["entry_px"] - pos["stop_px"]) / max(pos["entry_px"], 1e-6)
            pos["proxy"] = new_p
            pos["entry_px"] = match_px
            pos["qty"] = pos["notional"] / match_px
            pos["stop_px"] = match_px * (1.0 - stop_pct) if pos["side"] > 0 else match_px * (1.0 + stop_pct)
            all_events.append(f"[{now_ny.strftime('%Y-%m-%d')}] MIGRATED {asset} feed {old_p} -> {YAHOO_SYMBOLS[new_p]} (24/5) @ ${match_px:.2f} | Stop ${pos['stop_px']:.2f}")

    if last_dt is None:
        todo_positions = [closed_positions[-1]] if closed_positions else [len(common_idx) - 1]
    else:
        todo_positions = [i for i in closed_positions if common_idx[i] > last_dt]

    for idx_i in todo_positions:
        asof_dt = common_idx[idx_i]
        asof_str = asof_dt.strftime("%Y-%m-%d")
        prev_dt = pd.Timestamp(st["last_date"]) if st["last_date"] else asof_dt
        days_elapsed = max(0, (asof_dt - prev_dt).days)

        vr = float(vix_s.iloc[idx_i] / vix3m_s.iloc[idx_i])
        vix_val = float(vix_s.iloc[idx_i])
        vix3m_val = float(vix3m_s.iloc[idx_i])
        v20_val = float(vix20_s.iloc[idx_i])
        tlt_20d = float(tlt20_s.iloc[idx_i])
        qqq_c = aligned["QQQ"]["c"]
        nsx20 = float(qqq_c.iloc[idx_i] / qqq_c.iloc[idx_i - 20] - 1.0)
        regime = "DEEP_CONTANGO" if vr < 0.90 else ("HEDGE_STRESS" if vr < 1.00 else "PANIC_BACKWARDATION")

        # 1. Check intrabar stop & roll drag on completed day's H/L
        for asset in list(st["positions"].keys()):
            pos = st["positions"][asset]
            bar = aligned[pos["proxy"]].iloc[idx_i]
            stopped = (pos["side"] > 0 and float(bar["l"]) <= pos["stop_px"]) or (pos["side"] < 0 and float(bar["h"]) >= pos["stop_px"])
            if stopped:
                exit_px = pos["stop_px"]
                gross = pos["side"] * pos["qty"] * (exit_px - pos["entry_px"])
                fees = pos["notional"] * (ONE_WAY_COST + STOP_SLIP)
                roll_new = pos["notional"] * ANN_ROLL * (max(1, days_elapsed) / 365.0)
                roll_tot = pos.get("roll_accrued", 0.0) + roll_new
                net = gross - fees - roll_tot - pos["entry_fee"]
                st["cash"] += gross - fees - roll_new
                st["realized_pnl"] += net
                st["total_fees"] += fees + roll_new
                st["total_trades"] += 1
                if net > 0:
                    st["wins"] += 1
                stop_pct = abs(exit_px / max(pos["entry_px"], 1e-9) - 1.0) * 100.0
                breach_txt = f"Day Low ${float(bar['l']):.2f} <= Stop ${exit_px:.2f}" if pos["side"] > 0 else f"Day High ${float(bar['h']):.2f} >= Stop ${exit_px:.2f}"
                stop_det = (
                    f"Trigger: Daily 3xADR stop breached ({breach_txt}, {stop_pct:.2f}% from entry ${pos['entry_px']:.2f}) | "
                    f"Entry Setup: {pos.get('reason', '—')} | "
                    f"Macro: VIX/3M={vr:.4f} ({regime}), VIX={vix_val:.2f} | "
                    f"P&L: Gross ${gross:+.2f}, Fees -${fees + pos['entry_fee']:.2f}, Roll -${roll_tot:.2f}, Net ${net:+.2f}"
                )
                append_trade_csv({
                    "trade_id": st["total_trades"], "asset": asset, "proxy": pos["proxy"],
                    "side": "LONG" if pos["side"] > 0 else "SHORT",
                    "entry_date": pos["entry_date"], "exit_date": asof_str,
                    "entry_px": round(pos["entry_px"], 4), "exit_px": round(exit_px, 4),
                    "qty": round(pos["qty"], 6), "notional": round(pos["notional"], 2),
                    "gross_pnl": round(gross, 2), "fees": round(fees + pos["entry_fee"], 2),
                    "roll": round(roll_tot, 2), "net_pnl": round(net, 2),
                    "roi_pct": round((net / pos["notional"]) * 100.0, 2), "exit_reason": "3xADR_stop",
                    "exit_detail": stop_det,
                })
                del st["positions"][asset]
                all_events.append(f"[{asof_str}] STOP-OUT {asset} @ ${exit_px:.2f} (Net ${net:+.2f})")
            elif days_elapsed > 0:
                roll_step = pos["notional"] * ANN_ROLL * (days_elapsed / 365.0)
                st["cash"] -= roll_step
                pos["roll_accrued"] = pos.get("roll_accrued", 0.0) + roll_step
                st["total_fees"] += roll_step

        upnl_pre = 0.0
        for asset, pos in st["positions"].items():
            px = float(aligned[pos["proxy"]]["c"].iloc[idx_i])
            pos["last_px"] = px
            pos["last_upnl"] = pos["side"] * pos["qty"] * (px - pos["entry_px"])
            upnl_pre += pos["last_upnl"]
        st["equity"] = st["cash"] + upnl_pre
        st["peak_equity"] = max(st["peak_equity"], st["equity"])
        dd_mult = _update_tf4_brake(st, st["equity"], asof_str, all_events)

        # 2. Evaluate exact daily close TF4-VTR-CHAMP signals
        cur_gross_lev = sum(p["lev"] for p in st["positions"].values())
        for asset, proxy in ASSET_TO_PROXY.items():
            df = aligned[proxy].iloc[: idx_i + 1]
            c = df["c"]
            px = float(c.iloc[-1])
            adr = float(np.clip(((df["h"] - df["l"]) / c).rolling(5, min_periods=5).mean().iloc[-1], 0.005, 0.12))
            m5 = float(c.iloc[-1] / c.iloc[-6] - 1.0)
            m20 = float(c.iloc[-1] / c.iloc[-21] - 1.0)
            s50_val = float(c.rolling(50, min_periods=50).mean().iloc[-1])
            s200_val = float(c.rolling(200, min_periods=100).mean().iloc[-1])
            gt50 = bool(c.iloc[-1] > s50_val)
            gt200 = bool(c.iloc[-1] > s200_val)
            st_dist = 3.0 * adr

            des = 0
            rp = 0.055
            reason = "Neutral / Flat"
            if asset in ("SPX", "NSX"):
                if vr < 0.90:
                    des = 1; reason = "Contango Equity Drift"
                elif vr < 1.00:
                    if (not gt200) and (vix_val > v20_val):
                        if asset == "SPX":
                            des = -1; reason = "Stress Bear Short (<200d & VIX>20MA)"
                        elif tlt_20d < -0.02:
                            des = -1; reason = "Stress Rate-Shock NSX Short"
                    elif gt200 and (m5 < -0.020):
                        des = 1; rp = 0.065; reason = "Stress Bull Pullback Flush"
                else:
                    if m5 < -0.020:
                        des = 1; rp = 0.060; reason = "Panic Capitulation Spring"
                    elif (not gt200) and (asset == "SPX" or tlt_20d < -0.02):
                        des = -1; reason = "Panic Bear Short"
            else:
                if vr < 0.90:
                    if (not gt50) and (m20 < nsx20):
                        des = -1; reason = "Contango Lagging Metal Short"
                    elif asset == "GOLD" and (m5 > 0.025) and (m20 < nsx20):
                        des = -1; rp = 0.050; reason = "Contango GOLD Blow-Off Short"
                    elif gt50 and (m20 > nsx20) and (m20 > 0.03):
                        des = 1; reason = "Contango Secular Leader Long"
                elif vr < 1.00:
                    des = 1; rp = 0.065; reason = "Hedge-Stress Zero-Lag Metal Surge"
                else:
                    des = -1 if asset == "SILVER" else 1
                    reason = "Panic Dash-for-Cash SILVER Short" if asset == "SILVER" else "Panic Safe-Haven GOLD Long"

            prev_s = st["cur_state"].get(asset, 0)
            if asset in st["positions"] and (des == 0 or des != prev_s):
                pos = st["positions"][asset]
                gross = pos["side"] * pos["qty"] * (px - pos["entry_px"])
                exit_fee = pos["notional"] * ONE_WAY_COST
                roll = pos.get("roll_accrued", 0.0)
                net = gross - exit_fee - roll - pos["entry_fee"]
                st["cash"] += gross - exit_fee
                st["realized_pnl"] += net
                st["total_fees"] += exit_fee
                st["total_trades"] += 1
                if net > 0:
                    st["wins"] += 1
                reg_det = _explain_tf4_regime_exit(
                    asset, int(pos["side"]), int(des), str(pos.get("reason", "—")), reason,
                    px, s50_val, s200_val, m5, m20, nsx20, vr, vix_val, v20_val, tlt_20d, regime,
                    gross, exit_fee + pos["entry_fee"], roll, net,
                )
                append_trade_csv({
                    "trade_id": st["total_trades"], "asset": asset, "proxy": pos["proxy"],
                    "side": "LONG" if pos["side"] > 0 else "SHORT",
                    "entry_date": pos["entry_date"], "exit_date": asof_str,
                    "entry_px": round(pos["entry_px"], 4), "exit_px": round(px, 4),
                    "qty": round(pos["qty"], 6), "notional": round(pos["notional"], 2),
                    "gross_pnl": round(gross, 2), "fees": round(exit_fee + pos["entry_fee"], 2),
                    "roll": round(roll, 2), "net_pnl": round(net, 2),
                    "roi_pct": round((net / pos["notional"]) * 100.0, 2), "exit_reason": "regime_exit",
                    "exit_detail": reg_det,
                })
                cur_gross_lev -= pos["lev"]
                del st["positions"][asset]
                all_events.append(f"[{asof_str}] EXIT {asset} @ ${px:.2f} (Net ${net:+.2f})")

            if des != 0 and des != prev_s:
                lev = min(min(rp / st_dist, 4.0) * dd_mult, max(0.0, 8.0 - cur_gross_lev))
                notional = max(0.0, st["equity"]) * lev
                if notional >= MIN_NOTIONAL[asset]:
                    entry_fee = notional * ONE_WAY_COST
                    st["cash"] -= entry_fee
                    st["total_fees"] += entry_fee
                    qty = notional / px
                    stop_px = px * (1.0 - st_dist) if des > 0 else px * (1.0 + st_dist)
                    st["positions"][asset] = {
                        "proxy": proxy, "side": des, "entry_date": asof_str,
                        "entry_px": px, "last_px": px, "last_upnl": 0.0,
                        "stop_px": stop_px, "qty": qty, "notional": notional, "lev": lev,
                        "entry_fee": entry_fee, "roll_accrued": 0.0, "reason": reason,
                    }
                    cur_gross_lev += lev
                    all_events.append(f"[{asof_str}] OPEN {'LONG' if des>0 else 'SHORT'} {asset} ({proxy}) @ ${px:.2f} | ${notional:,.2f} ({lev:.2f}x) | Stop ${stop_px:.2f}")

            st["cur_state"][asset] = des

        upnl_tot = sum(p.get("last_upnl", 0.0) for p in st["positions"].values())
        st["equity"] = st["cash"] + upnl_tot
        st["peak_equity"] = max(st["peak_equity"], st["equity"])
        _update_tf4_brake(st, st["equity"], asof_str, all_events)
        st["last_date"] = asof_str
        append_equity_csv({
            "date": asof_str, "equity": round(st["equity"], 2), "cash": round(st["cash"], 2),
            "upnl": round(upnl_tot, 2), "drawdown_pct": round((st["equity"] / st["peak_equity"] - 1.0) * 100.0, 2),
            "gross_lev": round(sum(p["lev"] for p in st["positions"].values()), 3),
            "vix": round(vix_val, 2), "vix3m": round(vix3m_val, 2), "vix_ratio": round(vr, 4), "regime": regime,
        })

    # Live Mark-to-Market Refresh:
    # - GOLD & SILVER use TRUE 24/5 live COMEX futures quotes (GC=F, SI=F) + 24/5 intrabar stop monitoring!
    # - SPX & NSX stay tied to US session ETF quotes (SPY, QQQ).
    # - VIX/VIX3M only updates live during regular US options hours (09:30–16:15 NY) when BOTH ^VIX and ^VIX3M
    #   are actively printing together; outside US hours it stays cleanly FLAT at the last synchronized US close
    #   (preventing fake overnight PANIC spikes caused by live GTH ^VIX divided by yesterday's frozen ^VIX3M!).
    last_i = len(common_idx) - 1
    vix_close = float(vix_s.iloc[last_i])
    vix3m_close = float(vix3m_s.iloc[last_i])
    vix_q, _, _, vix_ts = fetch_yahoo_live_quote_meta("^VIX", vix_close)
    vix3m_q, _, _, vix3m_ts = fetch_yahoo_live_quote_meta("^VIX3M", vix3m_close)
    vix_session_live = _is_us_vix3m_live(now_ny, vix_ts, vix3m_ts)
    if vix_session_live:
        vix_live, vix3m_live = vix_q, vix3m_q
    else:
        vix_live, vix3m_live = vix_close, vix3m_close
    vr_live = vix_live / vix3m_live
    reg_live = "DEEP_CONTANGO" if vr_live < 0.90 else ("HEDGE_STRESS" if vr_live < 1.00 else "PANIC_BACKWARDATION")
    macro_live = {
        "asof_date": common_idx[last_i].strftime("%Y-%m-%d"),
        "vix": vix_live, "vix3m": vix3m_live,
        "vix_ratio": vr_live, "tlt_20d": float(tlt20_s.iloc[last_i]), "regime": reg_live,
        "vix_session_live": vix_session_live,
        "vix_gth": vix_q if not vix_session_live else None,
    }

    live_px_map = {}
    live_hl_map = {}
    for asset, proxy in ASSET_TO_PROXY.items():
        base_px = float(feeds[proxy]["c"].iloc[-1])
        if asset in METALS_245:
            lpx, lhi, llo = fetch_yahoo_live_quote(YAHOO_SYMBOLS[proxy], base_px)
        else:
            # Equities tied strictly to US market session
            lpx, lhi, llo = fetch_yahoo_live_quote(YAHOO_SYMBOLS[proxy], float(aligned[proxy]["c"].iloc[last_i]))
        live_px_map[asset] = lpx
        live_hl_map[asset] = (lhi, llo)

    # 24/5 Live Intrabar Stop-Loss Check for GOLD & SILVER (monitors Asia/London/NY continuously!)
    now_str = now_ny.strftime("%Y-%m-%d")
    for asset in list(st["positions"].keys()):
        if asset not in METALS_245:
            continue
        pos = st["positions"][asset]
        lhi, llo = live_hl_map[asset]
        stopped_live = (pos["side"] > 0 and llo <= pos["stop_px"]) or (pos["side"] < 0 and lhi >= pos["stop_px"])
        if stopped_live:
            exit_px = pos["stop_px"]
            gross = pos["side"] * pos["qty"] * (exit_px - pos["entry_px"])
            fees = pos["notional"] * (ONE_WAY_COST + STOP_SLIP)
            roll_tot = pos.get("roll_accrued", 0.0)
            net = gross - fees - roll_tot - pos["entry_fee"]
            st["cash"] += gross - fees
            st["realized_pnl"] += net
            st["total_fees"] += fees
            st["total_trades"] += 1
            if net > 0:
                st["wins"] += 1
            stop_pct = abs(exit_px / max(pos["entry_px"], 1e-9) - 1.0) * 100.0
            breach_txt = f"24/5 Low ${llo:.2f} <= Stop ${exit_px:.2f}" if pos["side"] > 0 else f"24/5 High ${lhi:.2f} >= Stop ${exit_px:.2f}"
            stop245_det = (
                f"Trigger: 24/5 COMEX live stop breached ({breach_txt}, {stop_pct:.2f}% from entry ${pos['entry_px']:.2f}) | "
                f"Entry Setup: {pos.get('reason', '—')} | "
                f"Macro: VIX/3M={vr_live:.4f} ({reg_live}), VIX={vix_live:.2f} | "
                f"P&L: Gross ${gross:+.2f}, Fees -${fees + pos['entry_fee']:.2f}, Roll -${roll_tot:.2f}, Net ${net:+.2f}"
            )
            append_trade_csv({
                "trade_id": st["total_trades"], "asset": asset, "proxy": pos["proxy"],
                "side": "LONG" if pos["side"] > 0 else "SHORT",
                "entry_date": pos["entry_date"], "exit_date": now_str,
                "entry_px": round(pos["entry_px"], 4), "exit_px": round(exit_px, 4),
                "qty": round(pos["qty"], 6), "notional": round(pos["notional"], 2),
                "gross_pnl": round(gross, 2), "fees": round(fees + pos["entry_fee"], 2),
                "roll": round(roll_tot, 2), "net_pnl": round(net, 2),
                "roi_pct": round((net / pos["notional"]) * 100.0, 2), "exit_reason": "24x5_3xADR_stop",
                "exit_detail": stop245_det,
            })
            del st["positions"][asset]
            all_events.append(f"[{now_str}] 24/5 STOP-OUT {asset} ({YAHOO_SYMBOLS[pos['proxy']]}) @ ${exit_px:.2f} (Net ${net:+.2f})")

    upnl_live = 0.0
    for asset, pos in st["positions"].items():
        px_live = live_px_map[asset]
        pos["last_px"] = px_live
        pos["last_upnl"] = pos["side"] * pos["qty"] * (px_live - pos["entry_px"])
        upnl_live += pos["last_upnl"]
    st["equity"] = st["cash"] + upnl_live
    st["peak_equity"] = max(st["peak_equity"], st["equity"])
    _update_tf4_brake(st, st["equity"], now_ny.strftime("%Y-%m-%d %H:%M NY"), all_events)

    if all_events:
        st["history_events"] = (st.get("history_events", []) + all_events)[-100:]
        send_discord_alert(f"**TF4-VTR-CHAMP Paper Update ({macro_live['asof_date']})**\nEq: `${st['equity']:,.2f}` | VIX/3M: `{vr_live:.4f}` ({reg_live})\n" + "\n".join(all_events))
    save_state(st)
    append_intraday_csv(datetime.now(timezone.utc).astimezone(TR_TZ).strftime("%Y-%m-%d %H:%M TRT"), st["equity"], vr_live)

    # Reconcile Alpaca Paper positions (US ETF mirror: SPY, QQQ, GLD, SLV) + live server-side GTC 3xADR stop orders!
    alpaca_acct = None
    alpaca_mirror = st.get("alpaca_mirror")
    if use_alpaca:
        print("Reconciling live positions & GTC server-side stops with Alpaca Paper API...")
        tot_lev = sum(p["lev"] for p in st["positions"].values())
        alp_scale = (1.85 / tot_lev) if tot_lev > 1.85 else 1.0
        alpaca_sync_msgs = {}
        for asset in ("SPX", "NSX", "GOLD", "SILVER"):
            alp_sym = ALPACA_PROXY[asset]
            alp_px = float(feeds[alp_sym]["c"].iloc[-1])
            p = st["positions"].get(asset)
            if p:
                # Map exact stop distance % from 24/5 futures onto Alpaca ETF symbol
                if asset in METALS_245:
                    ent_dt = pd.Timestamp(p["entry_date"])
                    e_df = feeds[alp_sym]
                    alp_ent = float(e_df.loc[ent_dt, "c"]) if ent_dt in e_df.index else float(e_df.loc[e_df.index <= ent_dt, "c"].iloc[-1])
                    stop_pct = abs(p["entry_px"] - p["stop_px"]) / max(p["entry_px"], 1e-6)
                    alp_stop = alp_ent * (1.0 - stop_pct) if p["side"] > 0 else alp_ent * (1.0 + stop_pct)
                else:
                    alp_stop = p["stop_px"]
                msg, acct = sync_alpaca_paper(asset, p["side"], p["lev"] * alp_scale, alp_px, alp_stop, st["equity"])
            else:
                msg, acct = sync_alpaca_paper(asset, 0, 0.0, alp_px, 0.0, st["equity"])
            alpaca_sync_msgs[asset] = msg
            if acct is not None:
                alpaca_acct = acct
            print(f"  {msg}")
        if alpaca_acct is not None:
            alpaca_mirror = fetch_alpaca_snapshot(alpaca_sync_msgs, alpaca_acct)
            st["alpaca_mirror"] = alpaca_mirror
            save_state(st)

    live_diag = build_live_justifications(
        aligned, vix_s, vix3m_s, vix20_s, tlt20_s, last_i,
        live_px_map=live_px_map, live_vix_val=vix_live, live_vix3m_val=vix3m_live,
    )
    build_dashboard(st, macro_live, alpaca_summary=alpaca_acct, live_diag=live_diag, alpaca_mirror=alpaca_mirror, feeds=feeds, live_px_map=live_px_map)
    mode_tag = "DAILY CLOSE SIGNAL" if todo_positions else "24/5 LIVE REFRESH"
    print(f"[{mode_tag}] NY={now_ny.strftime('%H:%M')} | GOLD(GC=F)=${live_px_map['GOLD']:.2f} SILVER(SI=F)=${live_px_map['SILVER']:.2f} | Ledger Eq=${st['equity']:,.2f} | Live VIX/3M={vr_live:.4f} ({reg_live})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpaca", action="store_true", help="Mirror orders & GTC stops to free Alpaca Paper API")
    args = ap.parse_args()
    run_paper_step(use_alpaca=args.alpaca)
