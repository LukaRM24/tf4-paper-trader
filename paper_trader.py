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
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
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
    "SPY": "SPY", "QQQ": "QQQ", "GLD": "GLD", "SLV": "SLV", "TLT": "TLT",
}
ASSET_TO_PROXY = {"SPX": "SPY", "NSX": "QQQ", "GOLD": "GLD", "SILVER": "SLV"}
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
            "qty", "notional", "gross_pnl", "fees", "roll", "net_pnl", "roi_pct", "exit_reason"]
    exists = os.path.exists(TRADES_CSV)
    pd.DataFrame([tr])[cols].to_csv(TRADES_CSV, mode="a", header=not exists, index=False)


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
    sym = ASSET_TO_PROXY[asset]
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

    # 1. Target is FLAT -> cancel all orders & close any open position
    if target_qty == 0:
        for od in open_orders:
            alpaca_req("DELETE", f"/orders/{od['id']}")
        if cur_qty != 0:
            c_code, _ = alpaca_req("DELETE", f"/positions/{sym}")
            return f"Alpaca {sym}: CLOSING {cur_qty} sh -> FLAT (HTTP {c_code})", ac_data
        return f"Alpaca {sym}: FLAT (0 sh)", ac_data

    # 2. Crossing zero (Long <-> Short flip) -> cancel orders & close old leg first
    if cur_qty != 0 and ((cur_qty > 0 and target_qty < 0) or (cur_qty < 0 and target_qty > 0)):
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
    if os.path.exists(INTRADAY_CSV):
        df = pd.read_csv(INTRADAY_CSV)
        df = pd.concat([df, pd.DataFrame([{"ts_trt": ts_trt, "equity": round(equity, 2), "vix_ratio": round(vix_ratio, 4)}])], ignore_index=True)
        df = df.tail(300)
    else:
        df = pd.DataFrame([
            {"ts_trt": "2026-11-30 19:26 TRT", "equity": 1000.00, "vix_ratio": 0.9816},
            {"ts_trt": ts_trt, "equity": round(equity, 2), "vix_ratio": round(vix_ratio, 4)},
        ])
    df[cols].to_csv(INTRADAY_CSV, index=False)


def build_live_justifications(aligned, vix_s, vix3m_s, vix20_s, tlt20_s, last_i: int) -> dict:
    """Compute exact live condition checklist & plain-English justification for all 4 sleeves."""
    vr = float(vix_s.iloc[last_i] / vix3m_s.iloc[last_i])
    vix_val = float(vix_s.iloc[last_i])
    v20_val = float(vix20_s.iloc[last_i])
    tlt_20d = float(tlt20_s.iloc[last_i])
    qqq_c = aligned["QQQ"]["c"]
    nsx20 = float(qqq_c.iloc[last_i] / qqq_c.iloc[last_i - 20] - 1.0)

    out = {}
    for asset, proxy in ASSET_TO_PROXY.items():
        c = aligned[proxy]["c"].iloc[: last_i + 1]
        px = float(c.iloc[-1])
        s50 = float(c.rolling(50, min_periods=50).mean().iloc[-1])
        s200 = float(c.rolling(200, min_periods=100).mean().iloc[-1])
        m5 = float(c.iloc[-1] / c.iloc[-6] - 1.0)
        m20 = float(c.iloc[-1] / c.iloc[-21] - 1.0)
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

        out[asset] = {
            "proxy": proxy, "live_sig": sig, "justification": just, "next_trigger": nxt,
            "metrics": f"Px ${px:.2f} · 5d {m5*100:+.2f}% · 20d {m20*100:+.2f}% · {'>' if gt50 else '<'}50d (${s50:.1f}) · {'>' if gt200 else '<'}200d (${s200:.1f})",
        }
    return out


def build_dashboard(st: dict, macro: dict, alpaca_summary: dict = None, live_diag: dict = None):
    eq_df = pd.read_csv(EQUITY_CSV) if os.path.exists(EQUITY_CSV) else pd.DataFrame()
    intra_df = pd.read_csv(INTRADAY_CSV) if os.path.exists(INTRADAY_CSV) else pd.DataFrame()
    tr_df = pd.read_csv(TRADES_CSV) if os.path.exists(TRADES_CSV) else pd.DataFrame()
    live_diag = live_diag or {}

    deployed_notional = sum(float(p["notional"]) for p in st["positions"].values())
    gross_lev_now = sum(float(p["lev"]) for p in st["positions"].values())
    max_buying_power_1k = max(0.0, st["equity"] * 8.0)
    free_margin_1k = max(0.0, max_buying_power_1k - deployed_notional)
    idle_cash_1k = max(0.0, st["cash"] - deployed_notional * 0.125)  # 12.5% initial margin (8x futures cap)

    pos_rows = ""
    risk_rows = ""
    for a in ("SPX", "NSX", "GOLD", "SILVER"):
        p = st["positions"].get(a)
        d = live_diag.get(a, {})
        if p:
            col = "#22c55e" if p["side"] > 0 else "#ef4444"
            s_lbl = "LONG" if p["side"] > 0 else "SHORT"
            upnl = p.get("last_upnl", 0.0)
            u_col = "#22c55e" if upnl >= 0 else "#ef4444"
            sl_usd_1k = abs(p["entry_px"] - p["stop_px"]) * p["qty"]
            sl_pct = abs(p["entry_px"] - p["stop_px"]) / p["entry_px"] * 100.0
            tp1r_1k = sl_usd_1k
            tp2r_1k = sl_usd_1k * 2.0
            pos_rows += (
                f"<tr><td><b>{a}</b> ({p['proxy']})</td><td style='color:{col};font-weight:700'>{s_lbl}</td>"
                f"<td>{p['entry_date']}</td><td>${p['entry_px']:.2f}</td><td>${p.get('last_px', p['entry_px']):.2f}</td>"
                f"<td style='color:#f59e0b'>${p['stop_px']:.2f}</td><td>${p['notional']:,.2f} ({p['lev']:.2f}x)</td>"
                f"<td style='color:{u_col};font-weight:700'>${upnl:+,.2f}</td><td style='color:#94a3b8'>{p['reason']}</td></tr>"
            )
            risk_rows += (
                f"<tr><td><b>{a}</b> ({p['proxy']})</td><td style='color:{col};font-weight:700'>{s_lbl}</td>"
                f"<td>${p['entry_px']:.2f} → <b>${p.get('last_px', p['entry_px']):.2f}</b></td>"
                f"<td style='color:#ef4444'><b>-${sl_usd_1k:,.2f}</b> <span style='color:#94a3b8'>(Stop ${p['stop_px']:.2f}, -{sl_pct:.1f}%)</span><br><span style='font-size:11px;color:#64748b'>Alpaca $10k scale: -${sl_usd_1k*10:,.0f}</span></td>"
                f"<td style='color:#22c55e'><b>Uncapped Regime TP</b> <span style='color:#94a3b8'>(Live: ${upnl:+,.2f})</span><br><span style='font-size:11px;color:#94a3b8'>+1R = +${tp1r_1k:,.2f} · +2R = +${tp2r_1k:,.2f} ($10k: +${tp1r_1k*10:,.0f} / +${tp2r_1k*10:,.0f})</span></td>"
                f"<td style='color:#cbd5e1;font-size:12px'>{d.get('next_trigger', 'Exits on VIX/VIX3M regime flip')}</td></tr>"
            )
        else:
            pos_rows += f"<tr><td><b>{a}</b> ({ASSET_TO_PROXY[a]})</td><td style='color:#64748b'>FLAT</td><td>—</td><td>—</td><td>—</td><td>—</td><td>$0.00</td><td>$0.00</td><td style='color:#64748b'>{d.get('justification', 'Waiting for regime signal')[:85]}</td></tr>"
            risk_rows += f"<tr><td><b>{a}</b> ({ASSET_TO_PROXY[a]})</td><td style='color:#64748b'>FLAT</td><td>—</td><td style='color:#64748b'>$0.00 risk</td><td style='color:#64748b'>$0.00</td><td style='color:#94a3b8;font-size:12px'>{d.get('next_trigger', '—')}</td></tr>"

    sig_rows = ""
    for a in ("SPX", "NSX", "GOLD", "SILVER"):
        d = live_diag.get(a, {})
        cur_p = st["positions"].get(a)
        active_lbl = ("LONG" if cur_p["side"] > 0 else "SHORT") if cur_p else "FLAT"
        ac_col = "#22c55e" if active_lbl == "LONG" else ("#ef4444" if active_lbl == "SHORT" else "#94a3b8")
        lv_sig = d.get("live_sig", active_lbl)
        lv_col = "#22c55e" if lv_sig == "LONG" else ("#ef4444" if lv_sig == "SHORT" else "#94a3b8")
        sig_rows += (
            f"<tr><td><b>{a}</b> ({ASSET_TO_PROXY[a]})</td>"
            f"<td style='color:{ac_col};font-weight:700'>{active_lbl}</td>"
            f"<td style='color:{lv_col};font-weight:700'>{lv_sig}</td>"
            f"<td style='color:#e2e8f0;font-size:12px'>{d.get('justification', '—')}<div style='color:#64748b;font-size:11px;margin-top:3px'>{d.get('metrics', '')}</div></td>"
            f"<td style='color:#94a3b8;font-size:12px'>{d.get('next_trigger', '—')}</td></tr>"
        )

    ev_html = ""
    evs = st.get("history_events", [])
    if evs:
        ev_html = "".join(f"<li style='margin:4px 0;color:#cbd5e1;font-family:monospace;font-size:12px'>{e}</li>" for e in evs[-10:][::-1])
    else:
        ev_html = "<li style='color:#64748b'>No signal transitions logged yet.</li>"

    tr_rows = ""
    if len(tr_df) > 0:
        for _, r in tr_df.tail(30).iloc[::-1].iterrows():
            pc = "#22c55e" if r["net_pnl"] >= 0 else "#ef4444"
            sc = "#22c55e" if r["side"] == "LONG" else "#ef4444"
            tr_rows += (
                f"<tr><td>#{int(r['trade_id'])}</td><td><b>{r['asset']}</b></td><td style='color:{sc}'>{r['side']}</td>"
                f"<td>{r['entry_date']} → {r['exit_date']}</td><td>${r['entry_px']:.2f} → ${r['exit_px']:.2f}</td>"
                f"<td style='color:{pc};font-weight:700'>${r['net_pnl']:+,.2f} ({r['roi_pct']:+.2f}%)</td><td>{r['exit_reason']}</td></tr>"
            )
    else:
        tr_rows = "<tr><td colspan='7' style='text-align:center;color:#64748b;padding:18px'>No closed trades yet — live positions & server-side stops are active!</td></tr>"

    # Plot daily equity once >= 5 daily closes exist; until then plot live hourly snapshots!
    plot_src = eq_df if len(eq_df) >= 5 else intra_df
    plot_lbl = "Daily Close Curve" if len(eq_df) >= 5 else "Live Hourly Snapshots (switches to Daily after Day 5)"
    svg_eq = "<div style='color:#64748b;font-size:12px;padding:18px;text-align:center'>Collecting first points...</div>"
    if len(plot_src) >= 2:
        vals = plot_src["equity"].to_numpy(dtype=float)
        mn = min(float(np.min(vals)), 1000.0) - 2.0
        mx = max(float(np.max(vals)), 1000.0) + 2.0
        if mx - mn < 8.0:
            mid = 0.5 * (mx + mn)
            mn, mx = mid - 4.0, mid + 4.0
        W, H, pL, pR, pT, pB = 960, 175, 58, 16, 16, 22
        x_of = lambda i: pL + (i / (len(vals) - 1)) * (W - pL - pR)
        y_of = lambda v: pT + (1.0 - (v - mn) / (mx - mn)) * (H - pT - pB)
        pts = " ".join(f"{x_of(i):.1f},{y_of(v):.1f}" for i, v in enumerate(vals))
        y1k = y_of(1000.0)
        area = f"{x_of(0):.1f},{H-pB} {pts} {x_of(len(vals)-1):.1f},{H-pB}"
        col_ln = "#22c55e" if vals[-1] >= 1000.0 else "#ef4444"
        fill_ln = "rgba(34,197,94,0.14)" if vals[-1] >= 1000.0 else "rgba(239,68,68,0.14)"
        t_col = "date" if "date" in plot_src.columns else "ts_trt"
        t0_s = str(plot_src[t_col].iloc[0])
        t1_s = str(plot_src[t_col].iloc[-1])
        svg_eq = (
            f"<div style='font-size:11px;color:#64748b;margin-bottom:6px'>{plot_lbl} · {len(vals)} points</div>"
            f"<svg viewBox='0 0 {W} {H}' style='width:100%;height:auto'>"
            f"<line x1='{pL}' y1='{y1k:.1f}' x2='{W-pR}' y2='{y1k:.1f}' stroke='#64748b' stroke-dasharray='4,4' stroke-width='1'/>"
            f"<text x='{pL-6}' y='{pT+4}' fill='#94a3b8' font-size='10' text-anchor='end'>${mx:,.1f}</text>"
            f"<text x='{pL-6}' y='{y1k+3:.1f}' fill='#94a3b8' font-size='10' text-anchor='end'>$1,000</text>"
            f"<text x='{pL-6}' y='{H-pB}' fill='#94a3b8' font-size='10' text-anchor='end'>${mn:,.1f}</text>"
            f"<text x='{pL}' y='{H-4}' fill='#64748b' font-size='10'>{t0_s}</text>"
            f"<text x='{W-pR}' y='{H-4}' fill='#64748b' font-size='10' text-anchor='end'>{t1_s}</text>"
            f"<polygon points='{area}' fill='{fill_ln}'/>"
            f"<polyline fill='none' stroke='{col_ln}' stroke-width='2.5' points='{pts}'/>"
            f"<circle cx='{x_of(len(vals)-1):.1f}' cy='{y_of(vals[-1]):.1f}' r='4' fill='{col_ln}'/>"
            f"</svg>"
        )

    alp_box = ""
    if alpaca_summary and alpaca_summary.get("equity"):
        aeq = float(alpaca_summary["equity"])
        alast = float(alpaca_summary.get("last_equity", aeq))
        dpnl = aeq - alast
        dpct = (dpnl / alast * 100.0) if alast > 0 else 0.0
        dc = "#22c55e" if dpnl >= 0 else "#ef4444"
        bp = float(alpaca_summary.get("buying_power", 0.0))
        alp_box = (
            f"<div class='card' style='border-color:#22c55e55'><h2>Live Alpaca Paper Broker Sync (Server-Side GTC Stops Armed)</h2>"
            f"<div style='display:flex;gap:28px;flex-wrap:wrap;font-size:13px'>"
            f"<div><span style='color:#94a3b8'>Alpaca Equity:</span> <b style='font-size:16px'>${aeq:,.2f}</b></div>"
            f"<div><span style='color:#94a3b8'>Today P&amp;L:</span> <b style='color:{dc};font-size:16px'>${dpnl:+,.2f} ({dpct:+.2f}%)</b></div>"
            f"<div><span style='color:#94a3b8'>Buying Power:</span> <b>${bp:,.2f}</b></div>"
            f"<div><span style='color:#94a3b8'>Status:</span> <b style='color:#22c55e'>LIVE HOURLY SYNC</b></div>"
            f"</div></div>"
        )

    tot_ret = (st["equity"] / st["start_capital"] - 1.0) * 100.0
    wr = (st["wins"] / st["total_trades"] * 100.0) if st["total_trades"] > 0 else 0.0
    dd = (st["equity"] / st["peak_equity"] - 1.0) * 100.0
    rc = "#ef4444" if macro["vix_ratio"] >= 1.0 else ("#f59e0b" if macro["vix_ratio"] >= 0.90 else "#14b8a6")
    now_utc = datetime.now(timezone.utc)
    tr_now_str = now_utc.astimezone(TR_TZ).strftime("%Y-%m-%d %H:%M TRT")
    ny_now_str = now_utc.astimezone(NY_TZ).strftime("%H:%M NY")
    iso_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TF4-VTR-CHAMP Live Paper Portfolio ($1,000)</title>
<style>
  body{{background:#0f172a;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;padding:18px;margin:0;font-size:13px}}
  .wrap{{max-width:1200px;margin:0 auto}}
  .hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:14px;margin-bottom:16px;flex-wrap:wrap;gap:10px}}
  .kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-bottom:16px}}
  .kpi{{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:13px}}
  .lbl{{color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:.5px}}
  .val{{font-size:20px;font-weight:700;margin-top:4px}}
  .card{{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:14px;margin-bottom:16px;overflow-x:auto}}
  h2{{font-size:14px;margin:0 0 12px 0;color:#f8fafc}}
  table{{width:100%;border-collapse:collapse;min-width:640px}}
  th,td{{padding:9px 10px;text-align:left;border-bottom:1px solid #334155}}
  th{{color:#94a3b8;font-size:11px;text-transform:uppercase;background:#0f172a}}
  .pill{{display:inline-block;padding:4px 10px;border-radius:99px;font-size:11px;font-weight:700}}
  .tabs{{display:flex;gap:8px;margin-bottom:16px;border-bottom:1px solid #334155;padding-bottom:8px;flex-wrap:wrap}}
  .tbtn{{background:#1e293b;color:#94a3b8;border:1px solid #334155;padding:7px 14px;border-radius:6px;cursor:pointer;font-weight:600;font-size:12px}}
  .tbtn.active{{background:#2563eb;color:#fff;border-color:#2563eb}}
  .tabpane{{display:none}} .tabpane.active{{display:block}}
</style></head><body><div class="wrap">
  <div class="hdr">
    <div>
      <h1 style="margin:0;font-size:19px">TF4-VTR-CHAMP · Live Cloud Paper Portfolio</h1>
      <div style="color:#94a3b8;font-size:12px;margin-top:4px">
        Last Update (Türkiye): <b style="color:#f8fafc">{tr_now_str}</b> <span id="ageBadge" style="color:#38bdf8;font-weight:600"></span> · ({ny_now_str}) · Signal Close: <b>{st.get('last_date','—')}</b>
      </div>
      <div style="color:#64748b;font-size:11px;margin-top:2px">
        Auto-Schedule: Mon–Fri <b>17:17–01:47 TRT</b> (~every 30m during US Market · daily close signal after 00:10 TRT)
      </div>
    </div>
    <div><span class="pill" style="background:{rc}22;color:{rc};border:1px solid {rc}">LIVE VIX/VIX3M: {macro['vix_ratio']:.4f} · {macro['regime']}</span></div>
  </div>
  <div class="tabs">
    <button class="tbtn active" onclick="openTab('tabOverview',this)">Portfolio Overview</button>
    <button class="tbtn" onclick="openTab('tabSignals',this)">Signals, Justification &amp; TP/SL ($)</button>
  </div>

  <div id="tabOverview" class="tabpane active">
    {alp_box}
    <div class="kpis">
      <div class="kpi"><div class="lbl">$1k Ledger Equity</div><div class="val" style="color:{'#22c55e' if tot_ret>=0 else '#ef4444'}">${st['equity']:,.2f}</div><div style="color:#94a3b8;font-size:11px">{tot_ret:+.2f}% since $1,000</div></div>
      <div class="kpi"><div class="lbl">Idle Cash &amp; Margin Free</div><div class="val" style="color:#38bdf8">${idle_cash_1k:,.2f}</div><div style="color:#94a3b8;font-size:11px">Used {gross_lev_now:.2f}x / 8.0x · Free BP ${free_margin_1k:,.0f}</div></div>
      <div class="kpi"><div class="lbl">Drawdown</div><div class="val" style="color:{'#ef4444' if dd<-10 else '#e2e8f0'}">{dd:.2f}%</div><div style="color:#94a3b8;font-size:11px">Peak ${st['peak_equity']:,.2f}</div></div>
      <div class="kpi"><div class="lbl">Closed Trades</div><div class="val">{st['total_trades']}</div><div style="color:#94a3b8;font-size:11px">WR {wr:.1f}% · Realized ${st['realized_pnl']:+,.2f}</div></div>
      <div class="kpi"><div class="lbl">Live VIX / VIX3M</div><div class="val" style="color:{rc}">{macro['vix_ratio']:.4f}</div><div style="color:#94a3b8;font-size:11px">VIX {macro['vix']:.2f} / 3M {macro['vix3m']:.2f}</div></div>
      <div class="kpi"><div class="lbl">TLT 20d Gate</div><div class="val">{macro['tlt_20d']*100:+.2f}%</div><div style="color:#94a3b8;font-size:11px">NSX short gate &lt; -2.0%</div></div>
    </div>
    <div class="card"><h2>Live Open Positions (1.00x Kelly Champion)</h2>
      <table><thead><tr><th>Asset</th><th>Side</th><th>Entry</th><th>Entry Px</th><th>Live Px</th><th>3xADR Stop</th><th>Notional (Lev)</th><th>Live uPnL</th><th>Reason</th></tr></thead>
      <tbody>{pos_rows}</tbody></table>
    </div>
    <div class="card"><h2>$1,000 Paper Equity Curve</h2>{svg_eq}</div>
    <div class="card"><h2>Closed Trade Log (Latest 30)</h2>
      <table><thead><tr><th>ID</th><th>Asset</th><th>Side</th><th>Dates</th><th>Entry → Exit</th><th>Net P&amp;L (ROI)</th><th>Exit Reason</th></tr></thead>
      <tbody>{tr_rows}</tbody></table>
    </div>
  </div>

  <div id="tabSignals" class="tabpane">
    <div class="card"><h2>1. Last Signal &amp; Live Justification (Why Each Asset Is Long / Short / Flat)</h2>
      <table><thead><tr><th>Asset</th><th>Active Pos</th><th>Live Close Signal</th><th>Exact Justification &amp; Live Indicators</th><th>Next Flip / Exit Trigger</th></tr></thead>
      <tbody>{sig_rows}</tbody></table>
    </div>
    <div class="card"><h2>2. Current Positions — Exact Stop-Loss ($) &amp; Take-Profit ($)</h2>
      <table><thead><tr><th>Asset</th><th>Side</th><th>Entry → Live</th><th>Hard Stop-Loss ($ Risk)</th><th>Take-Profit ($ Value / Rule)</th><th>Auto-Exit Rule</th></tr></thead>
      <tbody>{risk_rows}</tbody></table>
    </div>
    <div class="card"><h2>Recent Signal &amp; Execution Log</h2>
      <ul style="margin:0;padding-left:18px">{ev_html}</ul>
    </div>
  </div>
</div>
<script>
function openTab(id, btn){{
  document.querySelectorAll('.tabpane').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.tbtn').forEach(b=>b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
(function(){{
  const mins = Math.max(0, Math.floor((Date.now() - Date.parse("{iso_utc}")) / 60000));
  const txt = mins < 60 ? `(${{mins}}m ago)` : `(${{Math.floor(mins/60)}}h ${{mins%60}}m ago)`;
  const el = document.getElementById("ageBadge");
  if (el) el.textContent = txt;
}})();
</script>
</body></html>"""
    for path in (DASH_HTML, INDEX_HTML):
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)


def run_paper_step(use_alpaca: bool = False):
    print("Fetching live Yahoo Finance feeds (^VIX, ^VIX3M, SPY, QQQ, GLD, SLV, TLT)...")
    feeds = {k: fetch_yahoo_daily(sym, "2y") for k, sym in YAHOO_SYMBOLS.items()}
    common_idx = feeds["SPY"].index
    for k in ("QQQ", "GLD", "SLV", "TLT", "VIX", "VIX3M"):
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
    if last_dt is None:
        todo_positions = [closed_positions[-1]] if closed_positions else [len(common_idx) - 1]
    else:
        todo_positions = [i for i in closed_positions if common_idx[i] > last_dt]

    all_events = []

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
                append_trade_csv({
                    "trade_id": st["total_trades"], "asset": asset, "proxy": pos["proxy"],
                    "side": "LONG" if pos["side"] > 0 else "SHORT",
                    "entry_date": pos["entry_date"], "exit_date": asof_str,
                    "entry_px": round(pos["entry_px"], 4), "exit_px": round(exit_px, 4),
                    "qty": round(pos["qty"], 6), "notional": round(pos["notional"], 2),
                    "gross_pnl": round(gross, 2), "fees": round(fees + pos["entry_fee"], 2),
                    "roll": round(roll_tot, 2), "net_pnl": round(net, 2),
                    "roi_pct": round((net / pos["notional"]) * 100.0, 2), "exit_reason": "3xADR_stop",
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
        dd_mult = 0.55 if (st["equity"] / st["peak_equity"] - 1.0) <= -0.20 else 1.00

        # 2. Evaluate exact daily close TF4-VTR-CHAMP signals
        cur_gross_lev = sum(p["lev"] for p in st["positions"].values())
        for asset, proxy in ASSET_TO_PROXY.items():
            df = aligned[proxy].iloc[: idx_i + 1]
            c = df["c"]
            px = float(c.iloc[-1])
            adr = float(np.clip(((df["h"] - df["l"]) / c).rolling(5, min_periods=5).mean().iloc[-1], 0.005, 0.12))
            m5 = float(c.iloc[-1] / c.iloc[-6] - 1.0)
            m20 = float(c.iloc[-1] / c.iloc[-21] - 1.0)
            gt50 = bool(c.iloc[-1] > c.rolling(50, min_periods=50).mean().iloc[-1])
            gt200 = bool(c.iloc[-1] > c.rolling(200, min_periods=100).mean().iloc[-1])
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
                append_trade_csv({
                    "trade_id": st["total_trades"], "asset": asset, "proxy": pos["proxy"],
                    "side": "LONG" if pos["side"] > 0 else "SHORT",
                    "entry_date": pos["entry_date"], "exit_date": asof_str,
                    "entry_px": round(pos["entry_px"], 4), "exit_px": round(px, 4),
                    "qty": round(pos["qty"], 6), "notional": round(pos["notional"], 2),
                    "gross_pnl": round(gross, 2), "fees": round(exit_fee + pos["entry_fee"], 2),
                    "roll": round(roll, 2), "net_pnl": round(net, 2),
                    "roi_pct": round((net / pos["notional"]) * 100.0, 2), "exit_reason": "regime_exit",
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
        st["last_date"] = asof_str
        append_equity_csv({
            "date": asof_str, "equity": round(st["equity"], 2), "cash": round(st["cash"], 2),
            "upnl": round(upnl_tot, 2), "drawdown_pct": round((st["equity"] / st["peak_equity"] - 1.0) * 100.0, 2),
            "gross_lev": round(sum(p["lev"] for p in st["positions"].values()), 3),
            "vix": round(vix_val, 2), "vix3m": round(vix3m_val, 2), "vix_ratio": round(vr, 4), "regime": regime,
        })

    # Live Intraday Mark-to-Market Refresh (ALWAYS uses latest live Yahoo quote for dashboard!)
    last_i = len(common_idx) - 1
    vr_live = float(vix_s.iloc[last_i] / vix3m_s.iloc[last_i])
    reg_live = "DEEP_CONTANGO" if vr_live < 0.90 else ("HEDGE_STRESS" if vr_live < 1.00 else "PANIC_BACKWARDATION")
    macro_live = {
        "asof_date": common_idx[last_i].strftime("%Y-%m-%d"),
        "vix": float(vix_s.iloc[last_i]), "vix3m": float(vix3m_s.iloc[last_i]),
        "vix_ratio": vr_live, "tlt_20d": float(tlt20_s.iloc[last_i]), "regime": reg_live,
    }
    upnl_live = 0.0
    for asset, pos in st["positions"].items():
        px_live = float(aligned[pos["proxy"]]["c"].iloc[last_i])
        pos["last_px"] = px_live
        pos["last_upnl"] = pos["side"] * pos["qty"] * (px_live - pos["entry_px"])
        upnl_live += pos["last_upnl"]
    st["equity"] = st["cash"] + upnl_live
    st["peak_equity"] = max(st["peak_equity"], st["equity"])

    if all_events:
        st["history_events"] = (st.get("history_events", []) + all_events)[-100:]
        send_discord_alert(f"**TF4-VTR-CHAMP Paper Update ({macro_live['asof_date']})**\nEq: `${st['equity']:,.2f}` | VIX/3M: `{vr_live:.4f}` ({reg_live})\n" + "\n".join(all_events))
    save_state(st)
    append_intraday_csv(datetime.now(timezone.utc).astimezone(TR_TZ).strftime("%Y-%m-%d %H:%M TRT"), st["equity"], vr_live)

    # Reconcile Alpaca Paper positions + live server-side GTC 3xADR stop orders!
    alpaca_acct = None
    if use_alpaca:
        print("Reconciling live positions & GTC server-side stops with Alpaca Paper API...")
        tot_lev = sum(p["lev"] for p in st["positions"].values())
        alp_scale = (1.85 / tot_lev) if tot_lev > 1.85 else 1.0
        for asset, proxy in ASSET_TO_PROXY.items():
            px_now = float(aligned[proxy]["c"].iloc[last_i])
            p = st["positions"].get(asset)
            if p:
                msg, acct = sync_alpaca_paper(asset, p["side"], p["lev"] * alp_scale, px_now, p["stop_px"], st["equity"])
            else:
                msg, acct = sync_alpaca_paper(asset, 0, 0.0, px_now, 0.0, st["equity"])
            if acct is not None:
                alpaca_acct = acct
            print(f"  {msg}")

    live_diag = build_live_justifications(aligned, vix_s, vix3m_s, vix20_s, tlt20_s, last_i)
    build_dashboard(st, macro_live, alpaca_summary=alpaca_acct, live_diag=live_diag)
    mode_tag = "DAILY CLOSE SIGNAL" if todo_positions else "HOURLY LIVE REFRESH"
    print(f"[{mode_tag}] NY={now_ny.strftime('%H:%M')} | Ledger Eq=${st['equity']:,.2f} | Live VIX/3M={vr_live:.4f} ({reg_live})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpaca", action="store_true", help="Mirror orders & GTC stops to free Alpaca Paper API")
    args = ap.parse_args()
    run_paper_step(use_alpaca=args.alpaca)
