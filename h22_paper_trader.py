"""
L8-H22_ZERO_RUIN — Zero-Cost Cloud Paper Trading Engine ($1,000 Ledger + $10,000 Binance Testnet Mirror)
=========================================================================================================
100% FREE on GitHub Actions + GitHub Pages (Window 2 on https://lukarm24.github.io/tf4-paper-trader/h22.html).

Exact Locked Champion Parameters (`L8-H22_ZERO_RUIN`, PERP_6):
  - Universe: BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT, DOGEUSDT (1H UTC closed bars)
  - Long  Rule: C > vw48 & vw48 > vw168 & z_ofi24 >= +0.80 & rank_7d <= 4 & fund_z <= +2.0
  - Short Rule: C < vw48 & vw48 < vw168 & vw168 < vw504 & z_ofi24 <= -0.80 & rank_7d >= 3 & fund_z >= -1.0
  - Risk & Stops: risk_budget = 2.8%, stop_dist = 2.0 * ATR_14d, trail_dist = 2.5 * ATR_14d
                  activating at +1.2 * ATR_14d, max_hold = 168h (7 days)
  - Portfolio Caps: max_asset_lev = 1.50x, max_port_lev = 4.00x, DD throttle 0.55x below -18% DD
  - Broker Mirror: Binance Futures Testnet ($10,000 base = exact 10x $1k ledger) with
                   server-side STOP_MARKET orders (ratcheted dynamically as trail moves!).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import html as html_lib
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(PAPER_DIR, "h22_state.json")
TRADES_CSV = os.path.join(PAPER_DIR, "h22_trades.csv")
EQUITY_CSV = os.path.join(PAPER_DIR, "h22_equity.csv")
INTRADAY_CSV = os.path.join(PAPER_DIR, "h22_intraday.csv")
H22_HTML = os.path.join(PAPER_DIR, "h22.html")

PERP_6 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT")
MIN_NOTIONAL = {
    "BTCUSDT": 100.0, "ETHUSDT": 20.0, "SOLUSDT": 20.0,
    "BNBUSDT": 20.0, "XRPUSDT": 10.0, "DOGEUSDT": 10.0,
}
ONE_WAY_FEE = {
    "BTCUSDT": 0.00045, "ETHUSDT": 0.00045, "SOLUSDT": 0.00055,
    "BNBUSDT": 0.00055, "XRPUSDT": 0.00055, "DOGEUSDT": 0.00060,
}
STOP_SLIP = 0.00025

RISK_BUDGET = 0.028
MAX_ASSET_LEV = 1.50
MAX_PORT_LEV = 4.00
DD_THRESH = -0.20
DD_MULT = 0.55
DD_COOL_DAYS = 14
MAX_HOLD_HOURS = 168

TR_TZ = ZoneInfo("Europe/Istanbul")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 15):
    hdrs = {"User-Agent": UA}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# US-IP RESILIENT 1H KLINES + 8H FUNDING LOADER (WORKS ON GITHUB ACTIONS!)
# ---------------------------------------------------------------------------
def fetch_perp_1h_and_funding(sym: str) -> Tuple[List, List[Tuple[int, float]], str]:
    """Fetch >= 900 1H klines (with taker_buy_quote_vol for real OFI) & >= 150 8h funding prints.
    Automatically falls back across live Binance -> Binance Testnet -> Binance Demo -> data-api/OKX
    so GitHub Actions US runners NEVER hit HTTP 451 failures!
    """
    klines = None
    source_used = "binance"
    # 1. Klines with real taker_buy_quote_vol (exact Binance 12-field schema!)
    # Prioritize REAL live Binance prices (`fapi.binance.com` -> `data-api.binance.vision` US-safe!)
    # BEFORE testnet so thin testnet crash wicks NEVER inflate stops/trails!
    kline_bases = [
        ("fapi.binance.com", "https://fapi.binance.com/fapi/v1/klines"),
        ("data-api.binance.vision", "https://data-api.binance.vision/api/v3/klines"),
        ("testnet.binancefuture.com", "https://testnet.binancefuture.com/fapi/v1/klines"),
        ("demo-fapi.binance.com", "https://demo-fapi.binance.com/fapi/v1/klines"),
    ]
    for label, base_url in kline_bases:
        try:
            data = _http_get_json(f"{base_url}?symbol={sym}&interval=1h&limit=1000")
            if isinstance(data, list) and len(data) >= 800:
                klines = data
                source_used = label
                break
        except Exception:
            continue
    if klines is None:
        raise RuntimeError(f"All kline endpoints failed for {sym}")

    # 2. 8h Funding Rate History
    funding: List[Tuple[int, float]] = []
    fund_bases = [
        "https://fapi.binance.com/fapi/v1/fundingRate",
        "https://testnet.binancefuture.com/fapi/v1/fundingRate",
        "https://demo-fapi.binance.com/fapi/v1/fundingRate",
    ]
    for base_url in fund_bases:
        try:
            fr = _http_get_json(f"{base_url}?symbol={sym}&limit=250")
            if isinstance(fr, list) and len(fr) >= 50:
                funding = [(int(x["fundingTime"]) // 60000, float(x["fundingRate"])) for x in fr]
                break
        except Exception:
            continue
    if not funding:
        # Global US-safe fallback: OKX perpetual funding rate history
        okx_inst = sym.replace("USDT", "-USDT-SWAP")
        try:
            fr_okx = _http_get_json(f"https://www.okx.com/api/v5/public/funding-rate-history?instId={okx_inst}&limit=100")
            rows = fr_okx.get("data", []) if isinstance(fr_okx, dict) else []
            rows = list(reversed(rows))
            funding = [(int(x["fundingTime"]) // 60000, float(x["fundingRate"])) for x in rows]
        except Exception:
            funding = []

    return klines, funding, source_used


def fetch_all_perp_data() -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, float], str]:
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    raw_1h: Dict[str, Dict[str, np.ndarray]] = {}
    fund_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    live_px: Dict[str, float] = {}
    common_b: Optional[np.ndarray] = None
    src_lbl = "binance"

    for sym in PERP_6:
        kl, fr, src = fetch_perp_1h_and_funding(sym)
        src_lbl = src
        live_px[sym] = float(kl[-1][4])  # latest live price (including forming 1H bar)
        closed = [r for r in kl if int(r[6]) <= now_ms]
        ot = np.array([int(r[0]) // 60000 for r in closed], dtype=np.int64)
        ct = np.array([int(r[6]) // 60000 for r in closed], dtype=np.int64)
        bucket = ot // 60
        dt_u = pd.to_datetime(ot, unit="m", utc=True)
        raw_1h[sym] = {
            "bucket": bucket,
            "ts_end": ct,
            "utc_date": dt_u.strftime("%Y%m%d").astype(np.int32).to_numpy(),
            "o": np.array([float(r[1]) for r in closed], dtype=np.float64),
            "h": np.array([float(r[2]) for r in closed], dtype=np.float64),
            "l": np.array([float(r[3]) for r in closed], dtype=np.float64),
            "c": np.array([float(r[4]) for r in closed], dtype=np.float64),
            "qvol": np.array([float(r[7]) for r in closed], dtype=np.float64),
            "tb_qvol": np.array([float(r[10]) for r in closed], dtype=np.float64),
        }
        common_b = bucket if common_b is None else np.intersect1d(common_b, bucket)
        if fr:
            ft = np.array([x[0] for x in fr], dtype=np.int64)
            fv = np.array([x[1] for x in fr], dtype=np.float64)
            ord_i = np.argsort(ft)
            fund_map[sym] = (ft[ord_i], fv[ord_i])
        else:
            fund_map[sym] = (np.array([0], dtype=np.int64), np.array([0.0], dtype=np.float64))

    aligned: Dict[str, Dict[str, np.ndarray]] = {}
    for sym in PERP_6:
        b = raw_1h[sym]
        idx = np.searchsorted(b["bucket"], common_b)
        aligned[sym] = {k: v[idx] for k, v in b.items()}
    return aligned, fund_map, live_px, src_lbl


# ---------------------------------------------------------------------------
# EXACT H22 FEATURE ENGINE (BIT-FOR-BIT MATCH WITH h22_live_signal.py)
# ---------------------------------------------------------------------------
def _causal_funding_series_1h(bar_ts_end: np.ndarray, fund_ts_min: np.ndarray, fund_rate: np.ndarray, window: int = 3) -> np.ndarray:
    pos = np.searchsorted(fund_ts_min, bar_ts_end, side="right") - 1
    out = np.zeros(len(bar_ts_end), dtype=np.float64)
    if len(fund_rate) == 0:
        return out
    cs = np.concatenate([[0.0], np.cumsum(fund_rate)])
    valid = pos >= 0
    p_hi = np.maximum(pos, 0) + 1
    p_lo = np.maximum(pos - window + 1, 0)
    cnt = np.maximum(p_hi - p_lo, 1)
    vals = (cs[p_hi] - cs[p_lo]) / cnt
    out[valid] = vals[valid]
    return out


def compute_causal_daily_atr_from_1h(bars_1h: Dict[str, np.ndarray], win: int = 14) -> Dict[int, float]:
    utc_d = bars_1h["utc_date"]
    o, h, l, c = bars_1h["o"], bars_1h["h"], bars_1h["l"], bars_1h["c"]
    chg = np.empty(len(utc_d), dtype=bool)
    chg[0] = True
    chg[1:] = utc_d[1:] != utc_d[:-1]
    starts = np.flatnonzero(chg)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = len(utc_d) - 1

    udates = utc_d[starts]
    dh = np.maximum.reduceat(h, starts)
    dl = np.minimum.reduceat(l, starts)
    dc = c[ends]
    prev_c = np.empty_like(dc)
    prev_c[0] = o[starts[0]]
    prev_c[1:] = dc[:-1]

    tr = np.maximum(dh - dl, np.maximum(np.abs(dh - prev_c), np.abs(dl - prev_c)))
    tr_frac = tr / np.maximum(prev_c, 1e-9)
    atr_f = pd.Series(tr_frac).rolling(win, min_periods=max(3, win // 2)).mean().bfill().to_numpy(dtype=np.float64)
    atr_lag = np.empty_like(atr_f)
    atr_lag[0] = atr_f[0]
    atr_lag[1:] = atr_f[:-1]
    return {int(udates[i]): float(atr_lag[i]) for i in range(len(udates))}


def compute_h22_context(aligned: Dict[str, Dict[str, np.ndarray]], fund_map: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict:
    d_atrs = {a: compute_causal_daily_atr_from_1h(aligned[a]) for a in PERP_6}
    feats: Dict[str, Dict[str, np.ndarray]] = {}
    for a in PERP_6:
        ab = aligned[a]
        c = ab["c"]
        qv = pd.Series(ab["qvol"])
        tb = pd.Series(ab["tb_qvol"])
        cqv = pd.Series(c * ab["qvol"])

        vw48 = (cqv.rolling(48, min_periods=48).sum() / qv.rolling(48, min_periods=48).sum().clip(lower=1e-9)).to_numpy(dtype=np.float64)
        vw168 = (cqv.rolling(168, min_periods=168).sum() / qv.rolling(168, min_periods=168).sum().clip(lower=1e-9)).to_numpy(dtype=np.float64)
        vw504 = (cqv.rolling(504, min_periods=504).sum() / qv.rolling(504, min_periods=504).sum().clip(lower=1e-9)).to_numpy(dtype=np.float64)

        qv24 = qv.rolling(24, min_periods=24).sum()
        tb24 = tb.rolling(24, min_periods=24).sum()
        ofi24 = (2.0 * tb24 - qv24) / qv24.clip(lower=1e-9)
        z_ofi24 = ((ofi24 - ofi24.rolling(720, min_periods=168).mean()) / ofi24.rolling(720, min_periods=168).std().clip(lower=1e-6)).to_numpy(dtype=np.float64)

        ft, fr = fund_map[a]
        f24 = pd.Series(_causal_funding_series_1h(ab["ts_end"], ft, fr, window=3))
        fund_z = ((f24 - f24.rolling(720, min_periods=168).mean()) / f24.rolling(720, min_periods=168).std().clip(lower=1e-5)).to_numpy(dtype=np.float64)

        feats[a] = {"vw48": vw48, "vw168": vw168, "vw504": vw504, "z_ofi24": z_ofi24, "fund_z": fund_z, "f24_raw": f24.to_numpy(dtype=np.float64)}

    ref = aligned["BTCUSDT"]
    n_bars = len(ref["c"])
    ranks = {a: np.full(n_bars, 3, dtype=np.int32) for a in PERP_6}
    mom_valid = np.zeros(n_bars, dtype=bool)
    ts_end = ref["ts_end"]
    utc_d = ref["utc_date"]

    for t in range(168, n_bars):
        if int(ts_end[t] - ts_end[t - 168]) > 10 * 24 * 60:
            continue
        d_t = int(utc_d[t])
        moms = []
        ok = True
        for a in PERP_6:
            c0 = float(aligned[a]["c"][t - 168])
            c1 = float(aligned[a]["c"][t])
            if c0 <= 0 or c1 <= 0:
                ok = False
                break
            atr = max(float(d_atrs[a].get(d_t, 0.04)), 0.005)
            moms.append((math.log(c1 / c0) / max(atr * math.sqrt(7.0), 0.01), a))
        if not ok:
            continue
        moms.sort(key=lambda x: x[0], reverse=True)
        for rk, (_, a) in enumerate(moms, 1):
            ranks[a][t] = rk
        mom_valid[t] = True

    return {"n_bars": n_bars, "aligned": aligned, "feats": feats, "ranks": ranks, "mom_valid": mom_valid, "d_atrs": d_atrs}


# ---------------------------------------------------------------------------
# PERSISTENT $1,000 LEDGER HELPERS
# ---------------------------------------------------------------------------
def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "strategy": "L8-H22_ZERO_RUIN (PERP_6 1H)",
        "start_capital": 1000.0,
        "cash": 1000.0,
        "equity": 1000.0,
        "peak_equity": 1000.0,
        "last_bucket": None,
        "last_bar_utc": None,
        "positions": {},
        "total_trades": 0,
        "wins": 0,
        "realized_pnl": 0.0,
        "total_fees": 0.0,
        "total_funding": 0.0,
        "history_events": [],
    }


def save_state(st: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)


def append_trade_csv(tr: dict):
    cols = ["trade_id", "asset", "side", "entry_utc", "exit_utc", "entry_px", "exit_px",
            "qty", "notional", "gross_pnl", "fees", "funding", "net_pnl", "roi_pct", "exit_reason", "exit_detail"]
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


def _fmt_px(v: float) -> str:
    return f"${v:,.2f}" if abs(v) >= 5.0 else f"${v:,.4f}"


def _build_h22_exit_detail(
    asset: str, side: int, reason: str, pos: dict, exit_px: float,
    h_i: float, l_i: float, c_i: float, gross: float, fees_tot: float, fnd_tot: float, net: float
) -> str:
    ent = float(pos["entry_px"])
    pk = float(pos.get("peak_px", ent))
    mfe_pct = ((pk / ent - 1.0) if side == 1 else (1.0 - pk / ent)) * 100.0
    sd_pct = float(pos.get("stop_dist", 0.0)) * 100.0
    td_pct = float(pos.get("trail_dist", 0.0)) * 100.0
    ta_pct = float(pos.get("trail_act", 0.0)) * 100.0
    hrs = int(pos.get("hours_held", 0))
    if reason == "TRAIL_STOP":
        breach = f"1H Low {_fmt_px(l_i)} <= Trail Stop {_fmt_px(exit_px)}" if side == 1 else f"1H High {_fmt_px(h_i)} >= Trail Stop {_fmt_px(exit_px)}"
        trig = (
            f"Trailing Stop triggered ({breach}) | "
            f"Peak & Trail: Best peak {_fmt_px(pk)} (MFE {mfe_pct:+.2f}%, armed >= +{ta_pct:.2f}%), trailed 2.5xATR ({td_pct:.2f}%) from peak"
        )
    elif reason == "STOP_LOSS":
        breach = f"1H Low {_fmt_px(l_i)} <= Hard Stop {_fmt_px(exit_px)}" if side == 1 else f"1H High {_fmt_px(h_i)} >= Hard Stop {_fmt_px(exit_px)}"
        trig = (
            f"Initial 2.0xATR Hard Stop hit ({breach}, -{sd_pct:.2f}% from entry) | "
            f"Peak: Best peak {_fmt_px(pk)} (MFE {mfe_pct:+.2f}% vs +{ta_pct:.2f}% needed to arm trail)"
        )
    else:
        trig = (
            f"7-Day (168h) Max Hold Time Exit at 1H close {_fmt_px(c_i)} | "
            f"Peak: Best peak {_fmt_px(pk)} (MFE {mfe_pct:+.2f}%), Trail Active={'YES' if pos.get('trail_active') else 'NO'}, Stop was {_fmt_px(float(pos['stop_px']))}"
        )
    return (
        f"Trigger: {trig} | "
        f"Hold & Entry: {hrs}h / {MAX_HOLD_HOURS}h · Entry {_fmt_px(ent)} -> Exit {_fmt_px(exit_px)} | "
        f"P&L: Gross ${gross:+.2f}, Fees -${fees_tot:.2f}, Funding ${fnd_tot:+.2f}, Net ${net:+.2f}"
    )


def _next_h22_decision_dt(now_utc: datetime, last_bar_utc: Optional[str]) -> Tuple[str, str]:
    cand = None
    if last_bar_utc:
        try:
            dt_b = datetime.strptime(str(last_bar_utc).replace(" UTC", "").strip(), "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            # last_bar_utc is HH:59 UTC (closed at HH+1:00 UTC); next unprocessed bar closes at HH+2:00 UTC and executes at HH+2:05 UTC
            bar_close = dt_b.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
            cand = bar_close + timedelta(hours=1, minutes=5)
        except Exception:
            cand = None
    if cand is None:
        base_hr = now_utc.replace(minute=5, second=0, microsecond=0)
        cand = base_hr if base_hr > now_utc else (base_hr + timedelta(hours=1))
    while cand <= now_utc:
        cand = cand + timedelta(hours=1)
    return cand.strftime("%Y-%m-%dT%H:%M:%SZ"), cand.astimezone(TR_TZ).strftime("%H:%M TRT")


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
    cols = ["date", "equity", "cash", "upnl", "drawdown_pct", "gross_lev", "open_pos", "mean_z_ofi"]
    if os.path.exists(EQUITY_CSV):
        df = pd.read_csv(EQUITY_CSV)
        df = df[df["date"] != row["date"]]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df[cols].to_csv(EQUITY_CSV, index=False)


def append_intraday_csv(ts_trt: str, equity: float, mean_z_ofi: float):
    cols = ["ts_trt", "equity", "mean_z_ofi"]
    eq_r = round(equity, 2)
    zo_r = round(mean_z_ofi, 4)
    if os.path.exists(INTRADAY_CSV):
        df = pd.read_csv(INTRADAY_CSV)
        df = pd.concat([df, pd.DataFrame([{"ts_trt": ts_trt, "equity": eq_r, "mean_z_ofi": zo_r}])], ignore_index=True)
        df = df.tail(300)
    else:
        df = pd.DataFrame([
            {"ts_trt": ts_trt, "equity": 1000.00, "mean_z_ofi": zo_r},
            {"ts_trt": ts_trt, "equity": eq_r, "mean_z_ofi": zo_r},
        ])
    df[cols].to_csv(INTRADAY_CSV, index=False)


# ---------------------------------------------------------------------------
# BINANCE FUTURES TESTNET ($10,000 BASE = 10x LEDGER) REAL BROKER MIRROR
# ---------------------------------------------------------------------------
class BinanceTestnetBroker:
    """Signs & executes live paper perpetual orders + server-side STOP_MARKET stops on Binance Testnet."""

    def __init__(self, api_key: str, api_secret: str, base_url: Optional[str] = None):
        self.api_key = api_key.strip()
        self.api_secret = api_secret.strip().encode("utf-8")
        self.base_url = (base_url or os.environ.get("BINANCE_TESTNET_BASE_URL", "")).strip() or "https://testnet.binancefuture.com"
        self.prec_cache: Dict[str, Tuple[float, float]] = {}

    def _signed_req(self, method: str, path: str, params: Optional[Dict] = None) -> Tuple[int, object]:
        p = dict(params or {})
        p["timestamp"] = int(time.time() * 1000)
        p["recvWindow"] = 10000
        qs = urllib.parse.urlencode(p)
        sig = hmac.new(self.api_secret, qs.encode("utf-8"), hashlib.sha256).hexdigest()
        url = f"{self.base_url}{path}?{qs}&signature={sig}"
        req = urllib.request.Request(
            url,
            headers={"X-MBX-APIKEY": self.api_key, "User-Agent": UA},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                txt = resp.read().decode("utf-8")
                return resp.status, (json.loads(txt) if txt else {})
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", errors="ignore")
        except Exception as e:
            return 0, str(e)

    def connect(self) -> Tuple[bool, Optional[Dict], str]:
        # Try testnet.binancefuture.com first, then demo-fapi.binance.com automatically!
        for candidate in (self.base_url, "https://demo-fapi.binance.com"):
            self.base_url = candidate
            code, data = self._signed_req("GET", "/fapi/v2/account")
            if code == 200 and isinstance(data, dict):
                self._load_precision()
                return True, data, f"Connected ({candidate})"
        return False, None, f"Auth/API failed (HTTP {code}: {str(data)[:120]})"

    def _load_precision(self):
        try:
            info = _http_get_json(f"{self.base_url}/fapi/v1/exchangeInfo")
            for s in info.get("symbols", []):
                sym = s.get("symbol")
                if sym in PERP_6:
                    step, tick = 0.001, 0.01
                    for flt in s.get("filters", []):
                        if flt.get("filterType") == "LOT_SIZE":
                            step = float(flt.get("stepSize", step))
                        elif flt.get("filterType") == "PRICE_FILTER":
                            tick = float(flt.get("tickSize", tick))
                    self.prec_cache[sym] = (step, tick)
        except Exception:
            pass

    @staticmethod
    def _round_step(val: float, step: float) -> str:
        if step <= 0:
            return f"{val:.4f}"
        dec = max(0, int(round(-math.log10(step))))
        q = math.floor(val / step + 1e-12) * step
        return f"{q:.{dec}f}"

    def reconcile(self, st: dict, live_px: Dict[str, float]) -> Tuple[Optional[Dict], List[str]]:
        ok, acct, cmsg = self.connect()
        logs = [cmsg]
        if not ok or acct is None:
            return None, logs

        total_wallet = float(acct.get("totalMarginBalance", acct.get("totalWalletBalance", 0.0)))
        avail_bal = float(acct.get("availableBalance", 0.0))
        upnl_total = float(acct.get("totalUnrealizedProfit", 0.0))
        # Exact $10,000 base allocation (10x your $1k ledger, capped at actual Testnet balance)
        trade_eq = min(total_wallet, max(2500.0, st["equity"] * 10.0))

        cur_pos_map: Dict[str, float] = {}
        for p in acct.get("positions", []):
            sym = p.get("symbol")
            if sym in PERP_6:
                cur_pos_map[sym] = float(p.get("positionAmt", 0.0))

        for sym in PERP_6:
            step, tick = self.prec_cache.get(sym, (0.001, 0.01))
            px = live_px[sym]
            cur_amt = cur_pos_map.get(sym, 0.0)
            target_p = st["positions"].get(sym)

            # Fetch open orders for symbol
            oc, olist = self._signed_req("GET", "/fapi/v1/openOrders", {"symbol": sym})
            open_orders = olist if (oc == 200 and isinstance(olist, list)) else []
            stop_orders = [o for o in open_orders if o.get("type") == "STOP_MARKET"]

            if not target_p:
                if open_orders:
                    self._signed_req("DELETE", "/fapi/v1/allOpenOrders", {"symbol": sym})
                if abs(cur_amt) >= step:
                    close_side = "SELL" if cur_amt > 0 else "BUY"
                    qty_s = self._round_step(abs(cur_amt), step)
                    cc, cr = self._signed_req("POST", "/fapi/v1/order", {
                        "symbol": sym, "side": close_side, "type": "MARKET",
                        "quantity": qty_s, "reduceOnly": "true",
                    })
                    logs.append(f"Binance {sym}: CLOSED {cur_amt} -> FLAT (HTTP {cc})")
                continue

            # Desired signed quantity at $10k scale (10x ledger)
            target_notl = trade_eq * float(target_p["lev"])
            target_abs_qty = float(self._round_step(target_notl / max(px, 1e-9), step))
            target_amt = target_abs_qty * int(target_p["side"])
            desired_sp = float(self._round_step(float(target_p["stop_px"]), tick))

            # Ensure 5x leverage headroom on Testnet
            self._signed_req("POST", "/fapi/v1/leverage", {"symbol": sym, "leverage": 5})

            # Opposite direction -> flatten first
            if cur_amt != 0.0 and (cur_amt * target_amt < 0):
                self._signed_req("DELETE", "/fapi/v1/allOpenOrders", {"symbol": sym})
                close_side = "SELL" if cur_amt > 0 else "BUY"
                self._signed_req("POST", "/fapi/v1/order", {
                    "symbol": sym, "side": close_side, "type": "MARKET",
                    "quantity": self._round_step(abs(cur_amt), step), "reduceOnly": "true",
                })
                cur_amt = 0.0
                stop_orders = []

            # Entry / resize if delta > 10%
            if abs(cur_amt) < step or abs(cur_amt - target_amt) > max(step, abs(target_amt) * 0.10):
                delta = target_amt - cur_amt
                if abs(delta) >= step:
                    side_s = "BUY" if delta > 0 else "SELL"
                    ec, er = self._signed_req("POST", "/fapi/v1/order", {
                        "symbol": sym, "side": side_s, "type": "MARKET",
                        "quantity": self._round_step(abs(delta), step),
                    })
                    logs.append(f"Binance {sym}: {side_s} {self._round_step(abs(delta), step)} -> {target_amt} @ {target_p['lev']:.2f}x (HTTP {ec})")
                    if ec < 300:
                        cur_amt = target_amt

            # Verify / ratchet server-side STOP_MARKET order
            if abs(cur_amt) >= step and desired_sp > 0:
                stop_side = "SELL" if cur_amt > 0 else "BUY"
                has_good_stop = any(
                    abs(float(o.get("stopPrice", 0.0)) - desired_sp) / max(desired_sp, 1e-9) < 0.006
                    for o in stop_orders
                )
                if not has_good_stop:
                    for o in stop_orders:
                        self._signed_req("DELETE", "/fapi/v1/order", {"symbol": sym, "orderId": o["orderId"]})
                    sc, sr = self._signed_req("POST", "/fapi/v1/order", {
                        "symbol": sym, "side": stop_side, "type": "STOP_MARKET",
                        "stopPrice": self._round_step(desired_sp, tick),
                        "closePosition": "true", "workingType": "MARK_PRICE",
                    })
                    logs.append(f"Binance {sym}: Armed server-side STOP_MARKET @ ${desired_sp:.4f} (HTTP {sc})")
                else:
                    logs.append(f"Binance {sym}: Holding {cur_amt} · STOP_MARKET LIVE @ ${desired_sp:.4f}")

        # Re-read fresh account summary
        _, acct2 = self._signed_req("GET", "/fapi/v2/account")
        if isinstance(acct2, dict) and "totalMarginBalance" in acct2:
            acct = acct2
        summary = {
            "broker_name": "Binance Futures Testnet",
            "equity": float(acct.get("totalMarginBalance", total_wallet)),
            "wallet": float(acct.get("totalWalletBalance", total_wallet)),
            "available": float(acct.get("availableBalance", avail_bal)),
            "upnl": float(acct.get("totalUnrealizedProfit", upnl_total)),
            "trade_eq_cap": trade_eq,
            "base_url": self.base_url,
            "logs": logs,
        }
        return summary, logs


# ---------------------------------------------------------------------------
# BYBIT DEMO TRADING ($10,000 BASE = 10x LEDGER) REAL BROKER MIRROR (V5 API)
# ---------------------------------------------------------------------------
class BybitDemoBroker:
    """Executes live paper USDT linear perpetual orders + server-side Mark-Price stops on Bybit Demo."""

    def __init__(self, api_key: str, api_secret: str, base_url: Optional[str] = None):
        self.api_key = api_key.strip()
        self.api_secret = api_secret.strip().encode("utf-8")
        self.base_url = (base_url or os.environ.get("BYBIT_DEMO_BASE_URL", "")).strip() or "https://api-demo.bybit.com"
        self.prec_cache: Dict[str, Tuple[float, float, float]] = {}  # (qty_step, min_qty, tick_size)

    def _req(self, method: str, path: str, params: Optional[Dict] = None) -> Tuple[int, object]:
        ts = str(int(time.time() * 1000))
        recv = "10000"
        if method == "GET":
            qs = urllib.parse.urlencode(params or {})
            payload = ts + self.api_key + recv + qs
            body_bytes = None
            url = f"{self.base_url}{path}" + (f"?{qs}" if qs else "")
        else:
            body_str = json.dumps(params or {}, separators=(",", ":"))
            payload = ts + self.api_key + recv + body_str
            body_bytes = body_str.encode("utf-8")
            url = f"{self.base_url}{path}"
        sig = hmac.new(self.api_secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        headers = {
            "X-BAPI-API-KEY": self.api_key,
            "X-BAPI-TIMESTAMP": ts,
            "X-BAPI-RECV-WINDOW": recv,
            "X-BAPI-SIGN": sig,
            "User-Agent": UA,
        }
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                txt = resp.read().decode("utf-8")
                return resp.status, (json.loads(txt) if txt else {})
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", errors="ignore")
        except Exception as e:
            return 0, str(e)

    def _load_precision(self):
        for sym in PERP_6:
            try:
                code, res = self._req("GET", "/v5/market/instruments-info", {"category": "linear", "symbol": sym})
                if code == 200 and isinstance(res, dict) and res.get("retCode") == 0:
                    lst = res.get("result", {}).get("list", [])
                    if lst:
                        it = lst[0]
                        lot = it.get("lotSizeFilter", {})
                        pf = it.get("priceFilter", {})
                        self.prec_cache[sym] = (
                            float(lot.get("qtyStep", 0.1)),
                            float(lot.get("minOrderQty", 0.1)),
                            float(pf.get("tickSize", 0.0001)),
                        )
            except Exception:
                pass

    @staticmethod
    def _fmt_step(val: float, step: float) -> str:
        if step <= 0:
            return f"{val:.4f}"
        dec = max(0, int(round(-math.log10(step))))
        q = math.floor(val / step + 1e-12) * step
        return f"{q:.{dec}f}"

    def reconcile(self, st: dict, live_px: Dict[str, float]) -> Tuple[Optional[Dict], List[str]]:
        code, wres = self._req("GET", "/v5/account/wallet-balance", {"accountType": "UNIFIED"})
        if code != 200 or not isinstance(wres, dict) or wres.get("retCode") != 0:
            return None, [f"Bybit Demo auth/wallet error: HTTP {code} {str(wres)[:140]}"]

        self._load_precision()
        wlist = wres.get("result", {}).get("list", [])
        acct = wlist[0] if wlist else {}
        total_eq = float(acct.get("totalEquity") or 0.0)
        avail_bal = float(acct.get("totalAvailableBalance") or 0.0)
        upnl_tot = float(acct.get("totalPerpUPL") or 0.0)
        # Strict $10,000 base allocation (exact 10x $1k ledger, capped at actual Bybit Demo equity)
        trade_eq = min(total_eq, max(2500.0, st["equity"] * 10.0))
        logs = [f"Connected Bybit Demo ({self.base_url}) | Eq=${total_eq:,.2f} | Cap=${trade_eq:,.0f}"]

        # Fetch open USDT linear positions
        pc, pres = self._req("GET", "/v5/position/list", {"category": "linear", "settleCoin": "USDT"})
        pos_map: Dict[str, Tuple[float, float]] = {}  # sym -> (signed_qty, current_sl)
        if pc == 200 and isinstance(pres, dict) and pres.get("retCode") == 0:
            for p in pres.get("result", {}).get("list", []):
                sym = p.get("symbol")
                if sym in PERP_6:
                    sz = float(p.get("size") or 0.0)
                    sd = p.get("side", "")
                    signed = sz if sd == "Buy" else (-sz if sd == "Sell" else 0.0)
                    sl_v = float(p.get("stopLoss") or 0.0)
                    pos_map[sym] = (signed, sl_v)

        for sym in PERP_6:
            q_step, min_q, tick = self.prec_cache.get(sym, (0.001, 0.001, 0.01))
            px = live_px[sym]
            cur_amt, cur_sl = pos_map.get(sym, (0.0, 0.0))
            target_p = st["positions"].get(sym)

            if not target_p:
                if abs(cur_amt) >= min_q:
                    close_side = "Sell" if cur_amt > 0 else "Buy"
                    qty_s = self._fmt_step(abs(cur_amt), q_step)
                    cc, cr = self._req("POST", "/v5/order/create", {
                        "category": "linear", "symbol": sym, "side": close_side,
                        "orderType": "Market", "qty": qty_s, "reduceOnly": True, "positionIdx": 0,
                    })
                    rc = cr.get("retCode") if isinstance(cr, dict) else cc
                    logs.append(f"Bybit {sym}: CLOSED {cur_amt} -> FLAT (rc={rc})")
                continue

            # Target notional at $10k scale (10x ledger)
            target_notl = trade_eq * float(target_p["lev"])
            target_abs = float(self._fmt_step(target_notl / max(px, 1e-9), q_step))
            if target_abs < min_q:
                logs.append(f"Bybit {sym}: target qty {target_abs} < min {min_q}, skipped")
                continue
            target_amt = target_abs * int(target_p["side"])
            sp_s = self._fmt_step(float(target_p["stop_px"]), tick)
            desired_sp = float(sp_s)

            # Ensure 5x leverage headroom (ignore retCode 110043 = already set)
            self._req("POST", "/v5/position/set-leverage", {
                "category": "linear", "symbol": sym, "buyLeverage": "5", "sellLeverage": "5",
            })

            # Opposite side -> close first
            if cur_amt != 0.0 and (cur_amt * target_amt < 0):
                close_side = "Sell" if cur_amt > 0 else "Buy"
                self._req("POST", "/v5/order/create", {
                    "category": "linear", "symbol": sym, "side": close_side,
                    "orderType": "Market", "qty": self._fmt_step(abs(cur_amt), q_step),
                    "reduceOnly": True, "positionIdx": 0,
                })
                cur_amt, cur_sl = 0.0, 0.0

            # Open / adjust if delta > 10%
            if abs(cur_amt) < min_q or abs(cur_amt - target_amt) > max(q_step, abs(target_amt) * 0.10):
                delta = target_amt - cur_amt
                abs_d = float(self._fmt_step(abs(delta), q_step))
                if abs_d >= min_q:
                    side_s = "Buy" if delta > 0 else "Sell"
                    ord_body = {
                        "category": "linear", "symbol": sym, "side": side_s,
                        "orderType": "Market", "qty": self._fmt_step(abs_d, q_step),
                        "positionIdx": 0,
                    }
                    # Attach server-side stop-loss atomically on fresh opening entries
                    if cur_amt == 0.0 and desired_sp > 0:
                        ord_body["stopLoss"] = sp_s
                        ord_body["slTriggerBy"] = "MarkPrice"
                    ec, er = self._req("POST", "/v5/order/create", ord_body)
                    rc = er.get("retCode") if isinstance(er, dict) else ec
                    rmsg = er.get("retMsg", "") if isinstance(er, dict) else str(er)[:80]
                    logs.append(f"Bybit {sym}: {side_s} {self._fmt_step(abs_d, q_step)} -> {target_amt} @ {target_p['lev']:.2f}x SL=${sp_s} (rc={rc} {rmsg})")
                    if rc == 0:
                        cur_amt = target_amt
                        if cur_amt != 0.0 and desired_sp > 0:
                            cur_sl = desired_sp

            # Verify / ratchet server-side Mark-Price stop-loss
            if abs(cur_amt) >= min_q and desired_sp > 0:
                if cur_sl <= 0 or abs(cur_sl - desired_sp) / max(desired_sp, 1e-9) >= 0.006:
                    sc, sr = self._req("POST", "/v5/position/trading-stop", {
                        "category": "linear", "symbol": sym, "stopLoss": sp_s,
                        "slTriggerBy": "MarkPrice", "tpslMode": "Full", "positionIdx": 0,
                    })
                    rc = sr.get("retCode") if isinstance(sr, dict) else sc
                    logs.append(f"Bybit {sym}: Armed server-side SL @ ${sp_s} (rc={rc})")
                else:
                    logs.append(f"Bybit {sym}: Holding {cur_amt} · Server-Side SL LIVE @ ${sp_s}")

        # Refresh wallet summary after reconciliation
        c2, w2 = self._req("GET", "/v5/account/wallet-balance", {"accountType": "UNIFIED"})
        if c2 == 200 and isinstance(w2, dict) and w2.get("retCode") == 0 and w2.get("result", {}).get("list"):
            acct = w2["result"]["list"][0]
            total_eq = float(acct.get("totalEquity") or total_eq)
            avail_bal = float(acct.get("totalAvailableBalance") or avail_bal)
            upnl_tot = float(acct.get("totalPerpUPL") or upnl_tot)

        summary = {
            "broker_name": "Bybit Demo Perps",
            "equity": total_eq,
            "wallet": total_eq - upnl_tot,
            "available": avail_bal,
            "upnl": upnl_tot,
            "trade_eq_cap": trade_eq,
            "base_url": self.base_url,
            "logs": logs,
        }
        return summary, logs


# ---------------------------------------------------------------------------
# HYPERLIQUID TESTNET (ON-CHAIN PERPS, ZERO US GEO-BLOCK!) REAL BROKER MIRROR
# ---------------------------------------------------------------------------
class HyperliquidTestnetBroker:
    """Executes live paper perps + server-side trigger stops on Hyperliquid Testnet.
    Works natively from US GitHub Actions IPs with ZERO geo-blocking and ZERO KYC!
    Requires `hyperliquid-python-sdk` and `eth-account` plus `HYPERLIQUID_TESTNET_PRIVATE_KEY`.
    """

    def __init__(self, private_key: str, account_address: Optional[str] = None):
        pk = private_key.strip()
        if not pk.startswith("0x"):
            pk = "0x" + pk
        self.private_key = pk
        self.account_address = (account_address or "").strip() or None
        self.base_url = "https://api.hyperliquid-testnet.xyz"

    @staticmethod
    def _round_px(px: float) -> float:
        # Hyperliquid requires <= 5 significant figures for trigger/limit prices
        if px <= 0:
            return 0.0
        mag = math.floor(math.log10(abs(px)))
        dec = max(0, 4 - mag)
        return round(px, min(dec, 6))

    def reconcile(self, st: dict, live_px: Dict[str, float]) -> Tuple[Optional[Dict], List[str]]:
        try:
            from eth_account import Account
            from hyperliquid.exchange import Exchange
            from hyperliquid.info import Info
        except ImportError as e:
            return None, [f"Hyperliquid SDK missing ({e}); pip install hyperliquid-python-sdk"]

        try:
            wallet = Account.from_key(self.private_key)
            addr = self.account_address or wallet.address
            info = Info(self.base_url, skip_ws=True)
            exchange = Exchange(wallet, self.base_url, account_address=addr)

            meta = info.meta()
            sz_dec_map = {u["name"]: int(u["szDecimals"]) for u in meta.get("universe", [])}
            user_state = info.user_state(addr)
            ms = user_state.get("marginSummary", {})
            total_eq = float(ms.get("accountValue", 0.0))
            withdrawable = float(user_state.get("withdrawable", 0.0))
            if total_eq < 10.0:
                return None, [f"Hyperliquid Testnet wallet {addr[:10]}... has ${total_eq:.2f} USDC — claim free Testnet USDC at https://app.hyperliquid-testnet.xyz/drip"]

            # Mirror at min(actual testnet equity, 10x $1k ledger) so $1,000 testnet faucet scales cleanly 1:1 (or up to $10k if funded!)
            trade_eq = min(total_eq, max(total_eq if total_eq < 2500.0 else 2500.0, st["equity"] * 10.0))
            logs = [f"Connected Hyperliquid Testnet ({addr[:10]}...) | Eq=${total_eq:,.2f} | Cap=${trade_eq:,.0f}"]

            pos_map: Dict[str, float] = {}
            upnl_tot = 0.0
            for ap in user_state.get("assetPositions", []):
                p = ap.get("position", {})
                coin = p.get("coin")
                if coin:
                    pos_map[coin] = float(p.get("szi", 0.0))
                    upnl_tot += float(p.get("unrealizedPnl", 0.0))

            open_ords = info.open_orders(addr) or []

            for sym in PERP_6:
                coin = sym.replace("USDT", "")
                if coin not in sz_dec_map:
                    # e.g. XRP is Mainnet-only on Hyperliquid; skip cleanly without errors
                    continue
                sz_dec = sz_dec_map[coin]
                step = 10.0 ** (-sz_dec)
                px = live_px[sym]
                cur_amt = pos_map.get(coin, 0.0)
                target_p = st["positions"].get(sym)
                coin_ords = [o for o in open_ords if o.get("coin") == coin]

                if not target_p:
                    for o in coin_ords:
                        exchange.cancel(coin, int(o["oid"]))
                    if abs(cur_amt) >= step:
                        exchange.market_close(coin)
                        logs.append(f"HL {coin}: CLOSED {cur_amt} -> FLAT")
                    continue

                target_notl = trade_eq * float(target_p["lev"])
                target_abs = round(math.floor((target_notl / max(px, 1e-9)) / step + 1e-12) * step, sz_dec)
                if target_abs * px < 11.0 or target_abs < step:
                    logs.append(f"HL {coin}: notional ${target_abs*px:.1f} < $11 min, skipped")
                    continue
                target_amt = target_abs * int(target_p["side"])
                desired_sp = self._round_px(float(target_p["stop_px"]))

                try:
                    exchange.update_leverage(5, coin, is_cross=True)
                except Exception:
                    pass

                # Flip if opposite side
                if cur_amt != 0.0 and (cur_amt * target_amt < 0):
                    for o in coin_ords:
                        exchange.cancel(coin, int(o["oid"]))
                    exchange.market_close(coin)
                    cur_amt = 0.0
                    coin_ords = []

                # Open / adjust if delta > 10%
                if abs(cur_amt) < step or abs(cur_amt - target_amt) > max(step, abs(target_amt) * 0.10):
                    delta = target_amt - cur_amt
                    abs_d = round(math.floor(abs(delta) / step + 1e-12) * step, sz_dec)
                    if abs_d >= step and abs_d * px >= 11.0:
                        is_buy = delta > 0
                        res = exchange.market_open(coin, is_buy, abs_d, None, 0.03)
                        ok_s = res.get("status", "err") if isinstance(res, dict) else str(res)[:60]
                        logs.append(f"HL {coin}: {'BUY' if is_buy else 'SELL'} {abs_d} -> {target_amt} @ {target_p['lev']:.2f}x ({ok_s})")
                        if ok_s == "ok":
                            cur_amt = target_amt

                # Arm / ratchet server-side reduce-only trigger stop-loss
                if abs(cur_amt) >= step and desired_sp > 0:
                    has_good_sl = any(
                        abs(float(o.get("triggerPx", 0.0)) - desired_sp) / max(desired_sp, 1e-9) < 0.008
                        for o in coin_ords if o.get("reduceOnly")
                    )
                    if not has_good_sl:
                        for o in coin_ords:
                            if o.get("reduceOnly"):
                                exchange.cancel(coin, int(o["oid"]))
                        sl_buy = cur_amt < 0
                        sl_lim = self._round_px(desired_sp * (1.03 if sl_buy else 0.97))
                        sres = exchange.order(
                            coin, sl_buy, round(abs(cur_amt), sz_dec), sl_lim,
                            {"trigger": {"triggerPx": desired_sp, "isMarket": True, "tpsl": "sl"}},
                            reduce_only=True,
                        )
                        sok = sres.get("status", "err") if isinstance(sres, dict) else str(sres)[:60]
                        logs.append(f"HL {coin}: Armed server-side SL @ ${desired_sp} ({sok})")
                    else:
                        logs.append(f"HL {coin}: Holding {cur_amt} · Server-Side SL LIVE @ ${desired_sp}")

            # Refresh summary
            us2 = info.user_state(addr)
            ms2 = us2.get("marginSummary", {})
            total_eq = float(ms2.get("accountValue", total_eq))
            withdrawable = float(us2.get("withdrawable", withdrawable))
            upnl_tot = sum(float(ap.get("position", {}).get("unrealizedPnl", 0.0)) for ap in us2.get("assetPositions", []))
            summary = {
                "broker_name": "Hyperliquid Testnet",
                "equity": total_eq,
                "wallet": total_eq - upnl_tot,
                "available": withdrawable,
                "upnl": upnl_tot,
                "trade_eq_cap": trade_eq,
                "base_url": self.base_url,
                "logs": logs,
            }
            return summary, logs
        except Exception as e:
            return None, [f"Hyperliquid Testnet error: {str(e)[:150]}"]


# ---------------------------------------------------------------------------
# LIVE DIAGNOSTICS + GO / NO-GO CHECKLIST (PER COIN)
# ---------------------------------------------------------------------------
def build_h22_diagnostics(ctx: Dict, live_px: Dict[str, float]) -> Tuple[Dict, float]:
    aligned, feats, ranks, d_atrs = ctx["aligned"], ctx["feats"], ctx["ranks"], ctx["d_atrs"]
    t = ctx["n_bars"] - 1
    d_t = int(aligned["BTCUSDT"]["utc_date"][t])
    out = {}
    z_list = []

    for a in PERP_6:
        c_bar = float(aligned[a]["c"][t])
        px = float(live_px.get(a, c_bar))
        fa = feats[a]
        vw48 = float(fa["vw48"][t])
        vw168 = float(fa["vw168"][t])
        vw504 = float(fa["vw504"][t])
        zo = float(fa["z_ofi24"][t])
        fz = float(fa["fund_z"][t])
        f_raw = float(fa["f24_raw"][t])
        rk = int(ranks[a][t])
        atr = max(float(d_atrs[a].get(d_t, 0.04)), 0.005)
        z_list.append(zo if np.isfinite(zo) else 0.0)

        long_checks = [
            (f"Px({c_bar:.2f})>VW48({vw48:.2f})", bool(c_bar > vw48)),
            (f"VW48>VW168({vw168:.2f})", bool(vw48 > vw168)),
            (f"zOFI({zo:+.2f})>=+0.80", bool(zo >= 0.80)),
            (f"Rank(#{rk})<=4", bool(rk <= 4)),
            (f"FundZ({fz:+.2f})<=+2.0", bool(fz <= 2.0)),
        ]
        short_checks = [
            (f"Px({c_bar:.2f})<VW48({vw48:.2f})", bool(c_bar < vw48)),
            (f"VW48<VW168({vw168:.2f})", bool(vw48 < vw168)),
            (f"VW168<VW504({vw504:.2f})", bool(vw168 < vw504)),
            (f"zOFI({zo:+.2f})<=-0.80", bool(zo <= -0.80)),
            (f"Rank(#{rk})>=3", bool(rk >= 3)),
            (f"FundZ({fz:+.2f})>=-1.0", bool(fz >= -1.0)),
        ]
        long_go = all(ok for _, ok in long_checks)
        short_go = all(ok for _, ok in short_checks)
        sig = "LONG" if long_go else ("SHORT" if short_go else "FLAT")
        stop_d = 2.0 * atr
        trail_d = 2.5 * atr
        act_d = 1.2 * atr
        ret24 = (px / float(aligned[a]["c"][t - 24]) - 1.0) * 100.0 if t >= 24 else 0.0
        ret7d = (px / float(aligned[a]["c"][t - 168]) - 1.0) * 100.0 if t >= 168 else 0.0

        out[a] = {
            "px": px, "c_bar": c_bar, "vw48": vw48, "vw168": vw168, "vw504": vw504,
            "dist48_pct": (px / vw48 - 1.0) * 100.0, "dist168_pct": (px / vw168 - 1.0) * 100.0,
            "dist504_pct": (px / vw504 - 1.0) * 100.0,
            "z_ofi24": zo, "fund_z": fz, "f_raw_bps": f_raw * 1e4, "rank": rk,
            "atr_pct": atr * 100.0, "stop_pct": stop_d * 100.0, "trail_pct": trail_d * 100.0, "act_pct": act_d * 100.0,
            "ret24_pct": ret24, "ret7d_pct": ret7d,
            "live_sig": sig,
            "setups": [
                ("1H Perp", "LONG", "VWAP+OFI Breakout", long_checks),
                ("1H Perp", "SHORT", "VWAP+OFI Breakdown", short_checks),
            ],
        }
    return out, float(np.mean(z_list))


# ---------------------------------------------------------------------------
# RETRO MT5 DASHBOARD BUILDER (WINDOW 2: h22.html)
# ---------------------------------------------------------------------------
def _update_h22_brake(st: dict, eq: float, now_ts_sec: int, ts_lbl: str, events: list) -> float:
    """H22 Brake: -20% from anchor peak -> 0.55x for 14 days, then return to 1.00x & re-anchor."""
    anchor = max(float(st.get("anchor_peak", st.get("peak_equity", eq))), 1.0)
    cool_until = st.get("cool_until_ts")

    if cool_until is not None and now_ts_sec >= int(cool_until):
        cool_until = None
        anchor = eq
        events.append(f"[{ts_lbl}] BRAKE RELEASED (14d cool-off complete) | Size 1.00x, Re-anchored @ ${eq:,.2f}")
    if cool_until is None:
        if eq > anchor:
            anchor = eq
        if (eq / anchor - 1.0) <= DD_THRESH + 1e-9:
            cool_until = int(now_ts_sec + DD_COOL_DAYS * 86400)
            events.append(f"[{ts_lbl}] BRAKE ARMED (-20% from anchor ${anchor:,.2f} -> ${eq:,.2f}) | Size 0.55x for {DD_COOL_DAYS}d")

    st["anchor_peak"] = anchor
    st["cool_until_ts"] = cool_until
    return DD_MULT if (cool_until is not None and now_ts_sec < int(cool_until)) else 1.0


def _build_h22_trade_charts(st: dict, tr_df: pd.DataFrame, aligned: Optional[Dict] = None, live_px: Optional[Dict] = None) -> Dict:
    """Build TradingView Lightweight Charts 1H OHLC + Entry/Exit marker payloads for all 6 H22 coins."""
    out: Dict = {}
    if not aligned:
        return out
    live_px = live_px or {}
    TRT_OFFSET_SEC = 3 * 3600
    for a in PERP_6:
        ab = aligned.get(a)
        if not ab or len(ab.get("c", [])) == 0:
            continue
        n = len(ab["c"])
        start_i = max(0, n - 320)
        last_c = float(ab["c"][-1])
        prec = 5 if last_c < 0.2 else (4 if last_c < 5.0 else 2)
        min_move = 10 ** (-prec)

        candles = []
        t_list = []
        for i in range(start_i, n):
            ts_trt = int(ab["ts_end"][i]) * 60 + TRT_OFFSET_SEC
            o, h, l, c = float(ab["o"][i]), float(ab["h"][i]), float(ab["l"][i]), float(ab["c"][i])
            if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
                continue
            candles.append({
                "time": ts_trt,
                "open": round(o, prec), "high": round(h, prec),
                "low": round(l, prec), "close": round(c, prec),
            })
            t_list.append(ts_trt)
        if not candles:
            continue
        # Append or update live forming 1H price if available
        lpx = live_px.get(a)
        if lpx is not None and np.isfinite(lpx) and float(lpx) > 0:
            lp = round(float(lpx), prec)
            candles[-1]["close"] = lp
            candles[-1]["high"] = max(candles[-1]["high"], lp)
            candles[-1]["low"] = min(candles[-1]["low"], lp)

        def _snap_utc(raw_s: str) -> Optional[int]:
            s = str(raw_s or "").replace(" UTC", "").strip()
            if not s:
                return None
            try:
                dt = datetime.strptime(s[:16], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
                target = int(dt.timestamp()) + TRT_OFFSET_SEC
            except Exception:
                return None
            if target < t_list[0] - 3600:
                return None
            best = min(t_list, key=lambda tv: abs(tv - target))
            return best

        markers = []
        closed_cnt = 0
        net_real = 0.0
        if len(tr_df) > 0 and "asset" in tr_df.columns:
            adf = tr_df[tr_df["asset"] == a]
            for _, tr in adf.iterrows():
                closed_cnt += 1
                side = str(tr["side"]).upper()
                is_long = (side == "LONG")
                ent_t = _snap_utc(tr["entry_utc"])
                ex_t = _snap_utc(tr["exit_utc"])
                ent_px = float(tr["entry_px"])
                ex_px = float(tr["exit_px"])
                npnl = float(tr["net_pnl"])
                xr = str(tr.get("exit_reason", "EXIT")).replace("_STOP", "").replace("_LOSS", "")
                net_real += npnl
                if ent_t is not None:
                    markers.append({
                        "time": ent_t,
                        "position": "belowBar" if is_long else "aboveBar",
                        "color": "#22c55e" if is_long else "#ef4444",
                        "shape": "arrowUp" if is_long else "arrowDown",
                        "text": f"{'BUY' if is_long else 'SHORT'} {ent_px:.{prec}f}",
                        "_ord": 0,
                    })
                if ex_t is not None:
                    markers.append({
                        "time": ex_t,
                        "position": "aboveBar" if is_long else "belowBar",
                        "color": "#4ade80" if npnl >= 0 else "#f87171",
                        "shape": "circle",
                        "text": f"{xr} {npnl:+.2f}$ ({ex_px:.{prec}f})",
                        "_ord": 1,
                    })

        pos = st.get("positions", {}).get(a)
        lines = []
        open_info = None
        if pos:
            is_long = int(pos["side"]) > 0
            ent_t = _snap_utc(pos.get("entry_utc", ""))
            ent_px = float(pos["entry_px"])
            stp_px = float(pos["stop_px"])
            tr_arm = float(pos.get("trail_act_px", 0.0))
            tr_on = bool(pos.get("trail_active", False))
            upnl = float(pos.get("last_upnl", 0.0))
            if ent_t is not None:
                markers.append({
                    "time": ent_t,
                    "position": "belowBar" if is_long else "aboveBar",
                    "color": "#38bdf8" if is_long else "#f43f5e",
                    "shape": "arrowUp" if is_long else "arrowDown",
                    "text": f"OPEN {'BUY' if is_long else 'SHORT'} {ent_px:.{prec}f}",
                    "_ord": 2,
                })
            lines.append({"price": round(ent_px, prec), "color": "#38bdf8", "style": 2, "title": f"ENTRY {'LONG' if is_long else 'SHORT'}"})
            lines.append({"price": round(stp_px, prec), "color": "#f59e0b" if tr_on else "#ef4444", "style": 2, "title": "TRAIL SL" if tr_on else "HARD SL"})
            if not tr_on and tr_arm > 0:
                lines.append({"price": round(tr_arm, prec), "color": "#a855f7", "style": 3, "title": "TRAIL ARM"})
            open_info = {
                "side": "LONG" if is_long else "SHORT",
                "entry": round(ent_px, prec),
                "stop": round(stp_px, prec),
                "trail_arm": round(tr_arm, prec),
                "trail_on": tr_on,
                "upnl": round(upnl, 2),
                "hrs": int(pos.get("hours_held", 0)),
            }

        markers.sort(key=lambda m: (m["time"], m["_ord"]))
        for m in markers:
            m.pop("_ord", None)

        short_sym = a.replace("USDT", "")
        out[short_sym] = {
            "asset": a,
            "short": short_sym,
            "precision": prec,
            "minMove": min_move,
            "candles": candles,
            "markers": markers,
            "lines": lines,
            "open": open_info,
            "closed_cnt": closed_cnt,
            "net_real": round(net_real, 2),
        }
    return out


def build_h22_dashboard(st: dict, diag: Dict, mean_z_ofi: float, src_lbl: str, binance_summary: Optional[Dict] = None, aligned: Optional[Dict] = None, live_px: Optional[Dict] = None):
    eq_df = pd.read_csv(EQUITY_CSV) if os.path.exists(EQUITY_CSV) else pd.DataFrame()
    intra_df = pd.read_csv(INTRADAY_CSV) if os.path.exists(INTRADAY_CSV) else pd.DataFrame()
    tr_df = pd.read_csv(TRADES_CSV) if os.path.exists(TRADES_CSV) else pd.DataFrame()

    deployed_notl = sum(float(p["notional"]) for p in st["positions"].values())
    gross_lev = sum(float(p["lev"]) for p in st["positions"].values())
    max_bp_1k = max(0.0, st["equity"] * MAX_PORT_LEV)
    free_margin_1k = max(0.0, max_bp_1k - deployed_notl)
    used_margin_1k = deployed_notl / MAX_PORT_LEV
    idle_cash_1k = max(0.0, st["cash"] - used_margin_1k)
    margin_lvl_pct = (st["equity"] / used_margin_1k * 100.0) if used_margin_1k > 0.01 else 9999.0

    # Market Watch Sidebar
    mw_rows = ""
    for a in PERP_6:
        d = diag[a]
        p = st["positions"].get(a)
        badge = ("<span class='tag-buy'>BUY</span>" if p["side"] > 0 else "<span class='tag-sell'>SELL</span>") if p else "<span class='tag-flat'>FLAT</span>"
        rcol = "#008000" if d["ret24_pct"] >= 0 else "#c00000"
        px_fmt = f"{d['px']:,.4f}" if d["px"] < 5 else f"{d['px']:,.2f}"
        short_sym = a.replace("USDT", "")
        mw_rows += (
            f"<tr class='mw-click' onclick=\"setChartMode('{short_sym}')\" title='Click to open {a} 1H TradingView Candlestick Trade Chart'>"
            f"<td><b>{short_sym}</b> <span class='muted'>#{d['rank']}</span></td>"
            f"<td class='num'><b>{px_fmt}</b></td>"
            f"<td class='num' style='color:{rcol}'>{d['ret24_pct']:+.1f}%</td>"
            f"<td>{badge}</td></tr>"
        )

    # Trade Tab & Risk/TP/SL Tab
    trade_rows = ""
    risk_rows = ""
    total_upnl = 0.0
    total_sl_risk = 0.0
    tkt = 2001
    for a in PERP_6:
        p = st["positions"].get(a)
        d = diag[a]
        if p:
            s_lbl = "buy" if p["side"] > 0 else "sell"
            s_cls = "tag-buy" if p["side"] > 0 else "tag-sell"
            upnl = float(p.get("last_upnl", 0.0))
            total_upnl += upnl
            u_col = "#008000" if upnl >= 0 else "#c00000"
            sl_usd = abs(p["entry_px"] - p["stop_px"]) * p["qty"]
            total_sl_risk += sl_usd
            sl_pct = abs(p["entry_px"] - p["stop_px"]) / max(p["entry_px"], 1e-9) * 100.0
            fnd = float(p.get("funding_accrued", 0.0))
            hrs_held = int(p.get("hours_held", 0))
            trailed = bool(p.get("trail_active", False))
            tp_lbl = f"Trail ON (-{p['trail_dist']*100:.1f}%)" if trailed else f"Trail @ {p['trail_act_px']:.4g}"
            fmt = (lambda v: f"{v:,.4f}" if v < 5 else f"{v:,.2f}")
            trade_rows += (
                f"<tr><td><b>{a}</b></td><td class='num'>{tkt}</td><td>{p['entry_utc'][:16]}</td>"
                f"<td><span class='{s_cls}'>{s_lbl}</span></td><td class='num'>{p['lev']:.2f}x (${p['notional']:,.0f})</td>"
                f"<td class='num'>{fmt(p['entry_px'])}</td><td class='num' style='color:#b45309'><b>{fmt(p['stop_px'])}</b></td>"
                f"<td class='num' style='color:#0f766e'>{tp_lbl}</td><td class='num'><b>{fmt(p.get('last_px', p['entry_px']))}</b></td>"
                f"<td class='num'>{fnd:+.2f}</td><td class='num' style='color:{u_col};font-weight:700'>{upnl:+,.2f}</td></tr>"
            )
            risk_rows += (
                f"<tr><td><b>{a}</b></td><td><span class='{s_cls}'>{s_lbl.upper()}</span></td>"
                f"<td class='num'>{fmt(p['entry_px'])} → <b>{fmt(p.get('last_px', p['entry_px']))}</b></td>"
                f"<td class='num' style='color:#c00000'><b>-${sl_usd:,.2f}</b> <span class='muted'>(@ {fmt(p['stop_px'])}, {sl_pct:.1f}%)</span>"
                f"<div class='muted' style='font-size:10px'>Binance $10k scale: -${sl_usd*10:,.0f}</div></td>"
                f"<td class='num' style='color:#008000'><b>{tp_lbl}</b> <span class='muted'>(Now: ${upnl:+,.2f})</span>"
                f"<div class='muted' style='font-size:10px'>Held: {hrs_held}h / {MAX_HOLD_HOURS}h max</div></td>"
                f"<td>Server-side STOP_MARKET + {p['trail_dist']*100:.1f}% trail after +{p['trail_act']*100:.1f}% gain, or 7d max hold.</td></tr>"
            )
            tkt += 1
        else:
            risk_rows += (
                f"<tr><td><b>{a}</b></td><td><span class='tag-flat'>FLAT</span></td>"
                f"<td class='num'>—</td><td class='num muted'>$0.00</td><td class='num muted'>$0.00</td>"
                f"<td class='muted'>Waiting for all 5 Long or all 6 Short VWAP+OFI+Funding+Rank gates to align on 1H close.</td></tr>"
            )

    if not trade_rows:
        trade_rows = "<tr><td colspan='11' style='text-align:center;color:#666;padding:12px'>No open perpetual positions — scanning 1H UTC closes across all 6 Binance USDS-M perps.</td></tr>"

    # Signals & GO / NO-GO Matrix
    sig_matrix_rows = ""
    for a in PERP_6:
        d = diag[a]
        setups = d["setups"]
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
            tally_col = "#008000" if all_ok else ("#b45309" if c_go >= c_tot - 1 else "#666")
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
                f"<div style='{row_bg}'>{status_pill} <span class='{dir_cls}'>{dir_lbl}</span> <b>{html_lib.escape(name_lbl)}</b>: {pills}</div>"
            )
        lv_sig = d["live_sig"]
        lv_cls = "tag-buy" if lv_sig == "LONG" else ("tag-sell" if lv_sig == "SHORT" else "tag-flat")
        sig_matrix_rows += (
            f"<tr><td style='vertical-align:top'><b>{a}</b><div class='muted' style='font-size:10px'>Rank #{d['rank']} · 7d {d['ret7d_pct']:+.1f}%</div>"
            f"<div style='margin-top:3px'><span class='{lv_cls}'>{lv_sig}</span></div></td>"
            f"<td style='vertical-align:top;white-space:nowrap'>{summary_badge}</td>"
            f"<td style='vertical-align:top'>{''.join(setup_lines)}</td></tr>"
        )

    # Stats Tab (VWAP Stack + OFI + Funding + ATR)
    stats_rows = ""
    for a in PERP_6:
        d = diag[a]
        fmt = (lambda v: f"{v:,.4f}" if v < 5 else f"{v:,.2f}")
        zcol = "#008000" if d["z_ofi24"] >= 0.8 else ("#c00000" if d["z_ofi24"] <= -0.8 else "#444")
        fcol = "#c00000" if d["fund_z"] > 2.0 else ("#b45309" if d["fund_z"] < -1.0 else "#008000")
        c48 = "#008000" if d["dist48_pct"] >= 0 else "#c00000"
        c168 = "#008000" if d["dist168_pct"] >= 0 else "#c00000"
        c504 = "#008000" if d["dist504_pct"] >= 0 else "#c00000"
        stats_rows += (
            f"<tr><td><b>{a}</b></td><td class='num'><b>#{d['rank']}</b></td>"
            f"<td class='num'><b>${fmt(d['px'])}</b></td>"
            f"<td class='num'>${fmt(d['vw48'])} <span style='color:{c48}'>({d['dist48_pct']:+.2f}%)</span></td>"
            f"<td class='num'>${fmt(d['vw168'])} <span style='color:{c168}'>({d['dist168_pct']:+.2f}%)</span></td>"
            f"<td class='num'>${fmt(d['vw504'])} <span style='color:{c504}'>({d['dist504_pct']:+.2f}%)</span></td>"
            f"<td class='num' style='color:{zcol};font-weight:700'>{d['z_ofi24']:+.2f}</td>"
            f"<td class='num' style='color:{fcol}'>{d['fund_z']:+.2f} <span class='muted'>({d['f_raw_bps']:+.1f}bp)</span></td>"
            f"<td class='num'>{d['atr_pct']:.2f}% <span class='muted'>(SL={d['stop_pct']:.1f}%)</span></td></tr>"
        )

    # History & Journal
    tr_rows = ""
    if len(tr_df) > 0:
        for row_idx, (_, r) in enumerate(tr_df.tail(40).iloc[::-1].iterrows()):
            pc = "#008000" if r["net_pnl"] >= 0 else "#c00000"
            sc = "tag-buy" if r["side"] == "LONG" else "tag-sell"
            xr_raw = str(r.get("exit_reason", "EXIT"))
            xr_det = r["exit_detail"] if "exit_detail" in tr_df.columns else ""
            px_mv = ((float(r["exit_px"]) / max(float(r["entry_px"]), 1e-9)) - 1.0) * 100.0
            try:
                t0 = datetime.strptime(str(r["entry_utc"]).replace(" UTC", "").strip(), "%Y-%m-%d %H:%M")
                t1 = datetime.strptime(str(r["exit_utc"]).replace(" UTC", "").strip(), "%Y-%m-%d %H:%M")
                hrs_s = f"{int(round((t1 - t0).total_seconds() / 3600.0))}h / {MAX_HOLD_HOURS}h"
            except Exception:
                hrs_s = "—"
            fb_det = (
                f"Rule: {xr_raw} ({r['side']} {r['asset']} · Held {hrs_s}) | "
                f"Price Move: {_fmt_px(float(r['entry_px']))} -> {_fmt_px(float(r['exit_px']))} ({px_mv:+.2f}%) | "
                f"P&L: Gross ${float(r['gross_pnl']):+.2f}, Fees -${float(r['fees']):.2f}, Funding ${float(r['funding']):+.2f}, Net ${float(r['net_pnl']):+.2f}"
            )
            bubble_html = _format_exit_detail_bubble(f"#{int(r['trade_id'])} {r['asset']} · {xr_raw}", xr_det, fb_det)
            det_id = f"h22_xr_{row_idx}"
            tr_rows += (
                f"<tr><td class='num'>#{int(r['trade_id'])}</td><td><b>{r['asset']}</b></td><td><span class='{sc}'>{r['side'].lower()}</span></td>"
                f"<td>{r['entry_utc']}</td><td>{r['exit_utc']}</td><td class='num'>{r['entry_px']:.4g}</td><td class='num'>{r['exit_px']:.4g}</td>"
                f"<td class='num' style='color:{pc};font-weight:700'>{r['net_pnl']:+,.2f} ({r['roi_pct']:+.2f}%)</td>"
                f"<td><button type='button' class='xr-btn' data-target='{det_id}' onclick='toggleExitInfo(this)' title='Click to inspect exact exit numbers'>{html_lib.escape(xr_raw)} <span class='xr-ico'>i</span></button></td></tr>"
                f"<tr id='{det_id}' class='xr-row'><td colspan='9' class='xr-cell'>{bubble_html}</td></tr>"
            )
    else:
        tr_rows = "<tr><td colspan='9' style='text-align:center;color:#666;padding:12px'>No closed perp deals yet — open trades appear in the Trade tab.</td></tr>"

    evs = st.get("history_events", [])
    journal_rows = "".join(f"<tr><td style='font-family:Consolas,monospace;font-size:11px'>{html_lib.escape(str(e))}</td></tr>" for e in evs[-30:][::-1])
    if not journal_rows:
        journal_rows = "<tr><td class='muted'>L8-H22_ZERO_RUIN 1H EA initialized. Scanning all 6 Binance USDS-M perpetuals every hour...</td></tr>"

    # Retro MT5 Lightweight Charts Payload (H1 Live + D1 Toggle, SVG Fallback)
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

    h1_eq_pts, h1_zo_pts = _build_lwc_series(intra_df, False, "mean_z_ofi", mean_z_ofi)
    d1_eq_pts, d1_zo_pts = _build_lwc_series(eq_df, True, "mean_z_ofi", mean_z_ofi)
    lwc_payload_json = json.dumps({
        "defaultMode": "H1" if len(h1_eq_pts) >= 2 else "D1",
        "H1": {"eq": h1_eq_pts, "ind": h1_zo_pts},
        "D1": {"eq": d1_eq_pts, "ind": d1_zo_pts},
        "nowZOFI": round(float(mean_z_ofi), 4),
    })
    trade_charts_json = json.dumps(_build_h22_trade_charts(st, tr_df, aligned=aligned, live_px=live_px))

    # Classic SVG kept inside container as zero-flicker fallback if CDN is blocked
    plot_src = intra_df if len(intra_df) >= 2 else eq_df
    plot_mode = "H1 Live" if len(intra_df) >= 2 else "D1"
    svg_chart = "<div style='color:#00ff00;font-family:Consolas,monospace;padding:30px;text-align:center'>Waiting for chart bars...</div>"
    if len(plot_src) >= 2:
        vals = plot_src["equity"].to_numpy(dtype=float)
        zvals = plot_src["mean_z_ofi"].to_numpy(dtype=float) if "mean_z_ofi" in plot_src.columns else np.full(len(vals), mean_z_ofi)
        mn = min(float(np.min(vals)), 1000.0) - 2.0
        mx = max(float(np.max(vals)), 1000.0) + 2.0
        if mx - mn < 8.0:
            mid = 0.5 * (mx + mn)
            mn, mx = mid - 4.0, mid + 4.0
        W, H, pL, pR, pT = 920, 290, 12, 62, 22
        eqH, gapH, zH = 165, 16, 65
        vTop = pT + eqH + gapH
        x_of = lambda i: pL + (i / (len(vals) - 1)) * (W - pL - pR)
        y_eq = lambda v: pT + (1.0 - (v - mn) / (mx - mn)) * eqH
        y_zo = lambda v: vTop + (1.0 - (max(-2.5, min(2.5, v)) + 2.5) / 5.0) * zH

        grid = ""
        for k in range(5):
            gv = mn + (k / 4.0) * (mx - mn)
            gy = y_eq(gv)
            grid += f"<line x1='{pL}' y1='{gy:.1f}' x2='{W-pR}' y2='{gy:.1f}' stroke='#1e361e' stroke-dasharray='2,3'/>"
            grid += f"<text x='{W-pR+5}' y='{gy+3:.1f}' fill='#9fb89f' font-size='10' font-family='Consolas,monospace'>{gv:,.2f}</text>"
        for k in range(6):
            gx = pL + (k / 5.0) * (W - pL - pR)
            grid += f"<line x1='{gx:.1f}' y1='{pT}' x2='{gx:.1f}' y2='{vTop+zH}' stroke='#1a2e1a' stroke-dasharray='2,3'/>"

        y1k = y_eq(1000.0)
        pts_eq = " ".join(f"{x_of(i):.1f},{y_eq(v):.1f}" for i, v in enumerate(vals))
        pts_zo = " ".join(f"{x_of(i):.1f},{y_zo(v):.1f}" for i, v in enumerate(zvals))
        y_p08, y_0, y_m08 = y_zo(0.80), y_zo(0.0), y_zo(-0.80)
        t_col = "date" if "date" in plot_src.columns else "ts_trt"
        t0_s, t1_s = str(plot_src[t_col].iloc[0]), str(plot_src[t_col].iloc[-1])

        svg_chart = (
            f"<svg viewBox='0 0 {W} {H}' style='width:100%;height:auto;display:block;background:#000000'>"
            f"{grid}"
            f"<line x1='{pL}' y1='{y1k:.1f}' x2='{W-pR}' y2='{y1k:.1f}' stroke='#008800' stroke-dasharray='5,3' stroke-width='1.1'/>"
            f"<rect x='{W-pR+2}' y='{y_eq(vals[-1])-7:.1f}' width='58' height='14' fill='#00a000'/>"
            f"<text x='{W-pR+5}' y='{y_eq(vals[-1])+3:.1f}' fill='#000' font-size='10' font-weight='700' font-family='Consolas,monospace'>{vals[-1]:,.2f}</text>"
            f"<polyline fill='none' stroke='#00ff00' stroke-width='2' points='{pts_eq}'/>"
            f"<circle cx='{x_of(len(vals)-1):.1f}' cy='{y_eq(vals[-1]):.1f}' r='3.5' fill='#00ff00'/>"
            f"<text x='{pL+4}' y='14' fill='#00ff00' font-size='11' font-family='Consolas,monospace'>H22_PERP6,{plot_mode}  Start:1000.00  High:{np.max(vals):,.2f}  Low:{np.min(vals):,.2f}  Now:{vals[-1]:,.2f}</text>"
            f"<line x1='{pL}' y1='{vTop-6}' x2='{W-pR}' y2='{vTop-6}' stroke='#555' stroke-width='1'/>"
            f"<line x1='{pL}' y1='{y_p08:.1f}' x2='{W-pR}' y2='{y_p08:.1f}' stroke='#16a34a' stroke-dasharray='4,3' stroke-width='1'/>"
            f"<line x1='{pL}' y1='{y_0:.1f}' x2='{W-pR}' y2='{y_0:.1f}' stroke='#444' stroke-width='0.8'/>"
            f"<line x1='{pL}' y1='{y_m08:.1f}' x2='{W-pR}' y2='{y_m08:.1f}' stroke='#ef4444' stroke-dasharray='4,3' stroke-width='1'/>"
            f"<text x='{W-pR+5}' y='{y_p08+3:.1f}' fill='#22c55e' font-size='9' font-family='Consolas,monospace'>+0.8</text>"
            f"<text x='{W-pR+5}' y='{y_m08+3:.1f}' fill='#ef4444' font-size='9' font-family='Consolas,monospace'>-0.8</text>"
            f"<polyline fill='none' stroke='#38bdf8' stroke-width='1.8' points='{pts_zo}'/>"
            f"<text x='{pL+4}' y='{vTop+10}' fill='#38bdf8' font-size='10' font-family='Consolas,monospace'>MEAN_zOFI24(PERP_6) {mean_z_ofi:+.3f}  [&gt;=+0.80 Buy Flow | &lt;=-0.80 Sell Flow]</text>"
            f"<text x='{pL+4}' y='{H-5}' fill='#9fb89f' font-size='10' font-family='Consolas,monospace'>{t0_s}</text>"
            f"<text x='{W-pR-140}' y='{H-5}' fill='#9fb89f' font-size='10' font-family='Consolas,monospace'>{t1_s}</text>"
            f"</svg>"
        )

    # Broker Mirror Sidebar Box (Hyperliquid Testnet, Bybit Demo, or Binance Testnet)
    bin_bar_txt = ""
    b_label = binance_summary.get("broker_name", "Hyperliquid Testnet") if binance_summary else "Hyperliquid Testnet"
    if binance_summary:
        bu = binance_summary["upnl"]
        bu_col = "#008000" if bu >= 0 else "#c00000"
        bin_box = (
            f"<div class='pane'>"
            f"<div class='pane-hdr'><span>Broker Mirror: {b_label}</span><span style='color:#008000'>● LIVE</span></div>"
            f"<div class='nav-body'>"
            f"<div class='kv'><span>Account Equity</span><b>${binance_summary['equity']:,.2f}</b></div>"
            f"<div class='kv'><span>Unrealized P&amp;L</span><b style='color:{bu_col}'>${bu:+,.2f}</b></div>"
            f"<div class='kv'><span>Available USDC/T</span><b>${binance_summary['available']:,.2f}</b></div>"
            f"<div class='kv'><span>Sizing Cap</span><b>${binance_summary['trade_eq_cap']:,.0f} Base (Server SL ON)</b></div>"
            f"</div></div>"
        )
        bin_bar_txt = f"<span class='tb-chip'>{b_label}: <b>${binance_summary['equity']:,.2f}</b> (<span style='color:{bu_col}'>{bu:+,.2f}</span>)</span>"
    else:
        bin_box = (
            "<div class='pane'>"
            "<div class='pane-hdr'><span>Broker Mirror: Hyperliquid Testnet</span><span style='color:#b45309'>STANDBY</span></div>"
            "<div class='nav-body muted' style='font-size:10px'>Add <b>HYPERLIQUID_TESTNET_PRIVATE_KEY</b> in GitHub Secrets (zero geo-block on US runners!) to mirror paper perps + server-side stops live.</div></div>"
        )

    now_utc = datetime.now(timezone.utc)
    now_trt_str = now_utc.astimezone(TR_TZ).strftime("%Y-%m-%d %H:%M TRT")
    iso_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    next_dec_iso, next_dec_trt = _next_h22_decision_dt(now_utc, st.get("last_bar_utc"))
    roi = (st["equity"] / st["start_capital"] - 1.0) * 100.0
    wr = (st["wins"] / st["total_trades"] * 100.0) if st["total_trades"] > 0 else 0.0
    dd = (st["equity"] / max(st["peak_equity"], 1e-9) - 1.0) * 100.0
    eq_col = "#008000" if roi >= 0 else "#c00000"
    cu = st.get("cool_until_ts")
    if cu is not None and now_utc.timestamp() < float(cu):
        rem_d = max(0.1, (float(cu) - now_utc.timestamp()) / 86400.0)
        h22_brake_lbl = f"<b style='color:#c00000'>0.55x ON ({rem_d:.1f}d left)</b>"
    else:
        arm_px = float(st.get("anchor_peak", st["peak_equity"])) * (1.0 + DD_THRESH)
        h22_brake_lbl = f"<b style='color:#008000'>1.00x (-20%/14d @ ${arm_px:,.0f})</b>"

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="300">
<title>L8-H22_ZERO_RUIN — MetaTrader 5 Paper Terminal</title>
<script src="https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  *{{box-sizing:border-box}}
  body{{background:#3a6ea5;background-image:linear-gradient(135deg,#2b547e 0%,#1f3b5c 100%);color:#111;font-family:'Tahoma','Segoe UI',Arial,sans-serif;font-size:12px;margin:0;padding:10px}}
  .mt5-win{{max-width:1340px;margin:0 auto;background:#ece9d8;border:2px solid #003c74;box-shadow:0 10px 28px rgba(0,0,0,.45)}}
  .win-switcher{{background:#1e293b;color:#cbd5e1;padding:4px 8px;display:flex;gap:6px;align-items:center;border-bottom:2px solid #0f172a;font-size:11px;flex-wrap:wrap}}
  .win-btn{{padding:4px 10px;border:1px solid #475569;background:#334155;color:#e2e8f0;text-decoration:none;font-weight:700;border-radius:2px}}
  .win-btn:hover{{background:#475569}}
  .win-btn.active{{background:#00ff00;color:#000;border-color:#00cc00}}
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
  .tf-btn{{background:#dcd8c8;border:1px solid #666;padding:1px 6px;font-size:10px;font-family:Consolas,monospace;font-weight:700;cursor:pointer;color:#111}}
  .tf-btn.active{{background:#000;color:#00ff00;border-color:#00a000}}
  .lwc-shell{{position:relative;background:#000;width:100%}}
  .lwc-hud{{position:absolute;top:4px;left:8px;z-index:5;pointer-events:none;font-family:Consolas,monospace;font-size:11px;color:#00ff00;text-shadow:0 0 3px #000}}
  .lwc-hud-sub{{position:absolute;top:4px;left:8px;z-index:5;pointer-events:none;font-family:Consolas,monospace;font-size:10px;color:#38bdf8;text-shadow:0 0 3px #000}}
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
    <a class="win-btn" href="index.html">Window 1: TF4-VTR-CHAMP · TradFi (Alpaca $10k)</a>
    <a class="win-btn active" href="h22.html">Window 2: L8-H22_ZERO_RUIN · Crypto Perps 1H (Hyperliquid Testnet)</a>
  </div>
  <div class="titlebar">
    <div>▣ L8-H22_ZERO_RUIN — MetaTrader 5 Cloud Paper Terminal (PERP_6 1H)</div>
    <div style="font-family:Consolas,monospace;font-weight:400;font-size:11px">
      Türkiye: <b>{now_trt_str}</b> <span id="ageBadge" style="color:#a7f3d0;font-weight:700"></span> · (Feed: {src_lbl})
    </div>
  </div>
  <div class="menubar">
    <span><u>F</u>ile</span><span><u>V</u>iew</span><span><u>I</u>nsert</span><span><u>C</u>harts</span><span><u>T</u>ools</span><span><u>W</u>indow</span><span><u>H</u>elp</span>
  </div>
  <div class="toolbar">
    <span class="tb-btn"><span style="color:#00a000">▶</span> Algo Trading: ON</span>
    <span class="tb-chip next-dec-chip" title="H22 evaluates all 6 crypto perpetuals on every 1H UTC candle close (:00) via the :05 autopilot tick (24/7).">⏱ Next 1H Decision: <b id="nextDecCountdown" style="color:#b45309">--m --s</b> <span id="nextDecTarget" class="muted" style="font-size:10px">({next_dec_trt})</span></span>
    <span class="tb-chip">Mean zOFI24: <b style="color:{'#008000' if mean_z_ofi>=0.8 else ('#c00000' if mean_z_ofi<=-0.8 else '#0f172a')}">{mean_z_ofi:+.3f}</b></span>
    <span class="tb-chip">1H Bar: <b>{st.get('last_bar_utc','—')}</b> · Open: <b>{len(st['positions'])}/6</b></span>
    <span class="tb-chip">Idle Cash: <b style="color:#0a246a">${idle_cash_1k:,.2f}</b> (Free Margin: <b>${free_margin_1k:,.0f}</b>)</span>
    {bin_bar_txt}
  </div>

  <div class="workspace">
    <!-- LEFT SIDEBAR: MT5 Market Watch + Navigator / Account (Unified with TF4) -->
    <div style="display:flex;flex-direction:column;gap:4px">
      <div class="pane">
        <div class="pane-hdr"><span>Market Watch: {now_trt_str[11:16]} TRT</span><span>6 Symbols</span></div>
        <div class="pane-body">
          <table><thead><tr><th>Symbol</th><th class="num">Price</th><th class="num">24h %</th><th>Pos</th></tr></thead>
          <tbody>{mw_rows}</tbody></table>
        </div>
      </div>

      <div class="pane">
        <div class="pane-hdr"><span>Account &amp; Idle Cash ($1,000 Ledger)</span><span>4x Cap</span></div>
        <div class="nav-body">
          <div class="kv"><span>Balance (Cash)</span><b>${st['cash']:,.2f}</b></div>
          <div class="kv"><span>Equity</span><b style="color:{eq_col}">${st['equity']:,.2f} ({roi:+.2f}%)</b></div>
          <div class="kv"><span>Idle Cash (Free)</span><b style="color:#0a246a">${idle_cash_1k:,.2f}</b></div>
          <div class="kv"><span>Free Buying Power</span><b>${free_margin_1k:,.0f} ({gross_lev:.2f}x / 4.0x)</b></div>
          <div class="kv"><span>Margin Level</span><b>{margin_lvl_pct:,.0f}%</b></div>
          <div class="kv"><span>Drawdown / Peak</span><b>{dd:.2f}% / ${st['peak_equity']:,.2f}</b></div>
          <div class="kv"><span>Brake (-20%→14d)</span>{h22_brake_lbl}</div>
          <div class="kv"><span>Closed Deals / WR</span><b>{st['total_trades']} ({wr:.1f}%)</b></div>
          <div class="kv"><span>Fees / 8h Funding</span><b>-${st['total_fees']:.2f} / ${st['total_funding']:+.2f}</b></div>
        </div>
      </div>

      {bin_box}
    </div>

    <div class="pane">
      <div class="pane-hdr">
        <span id="chartTitleHdr">H22_PERP6, <span id="tfLbl">{plot_mode}</span> — Interactive Equity &amp; 1H Trade Charts</span>
        <span style="display:flex;align-items:center;gap:3px;flex-wrap:wrap">
          <button id="btnModeEQ" class="tf-btn active" onclick="setChartMode('EQUITY')">Equity</button>
          <button id="btnModeBTC" class="tf-btn" onclick="setChartMode('BTC')">BTC</button>
          <button id="btnModeETH" class="tf-btn" onclick="setChartMode('ETH')">ETH</button>
          <button id="btnModeSOL" class="tf-btn" onclick="setChartMode('SOL')">SOL</button>
          <button id="btnModeBNB" class="tf-btn" onclick="setChartMode('BNB')">BNB</button>
          <button id="btnModeXRP" class="tf-btn" onclick="setChartMode('XRP')">XRP</button>
          <button id="btnModeDOGE" class="tf-btn" onclick="setChartMode('DOGE')">DOGE</button>
          <span class="sym-sep"></span>
          <button id="btnH1" class="tf-btn active" onclick="setChartTF('H1')">H1</button>
          <button id="btnD1" class="tf-btn" onclick="setChartTF('D1')">D1</button>
          <button class="tf-btn" onclick="resetChartZoom()">Fit</button>
          <span style="margin-left:5px;font-weight:400">1H: {st.get('last_bar_utc','—')}</span>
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

  <div class="toolbox">
    <div class="pane-hdr"><span>Toolbox — L8-H22_ZERO_RUIN Live Execution &amp; Risk</span><span>Total Stop Risk: -${total_sl_risk:,.2f} ($10k: -${total_sl_risk*10:,.0f})</span></div>

    <div id="tTrade" class="tb-pane active">
      <table>
        <thead><tr><th>Symbol</th><th class="num">Ticket</th><th>Entry UTC</th><th>Type</th><th class="num">Volume (Lev)</th><th class="num">Entry</th><th class="num">S / L</th><th class="num">Trail / TP</th><th class="num">Live Price</th><th class="num">Funding</th><th class="num">Profit ($)</th></tr></thead>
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
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-bottom:1px solid #bbb">1. Locked L8-H22_ZERO_RUIN Rules (1H Closed UTC Bar · Risk 2.8%/trade · Max 1.5x/coin · 4.0x port)</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:6px 8px;background:#eceae0;border-bottom:1px solid #999;font-size:10.5px">
        <div style="border:1px solid #16a34a;background:#f0fdf4;padding:5px 8px"><b style="color:#166534">LONG ENTRY (5/5 GO):</b> Close &gt; VWAP(48h) &amp; VWAP(48h) &gt; VWAP(168h) &amp; zOFI(24h) &gt;= +0.80 &amp; 7d Rank &lt;= 4 &amp; FundZ &lt;= +2.0</div>
        <div style="border:1px solid #dc2626;background:#fef2f2;padding:5px 8px"><b style="color:#991b1b">SHORT ENTRY (6/6 GO):</b> Close &lt; VWAP(48h) &amp; VWAP(48h) &lt; VWAP(168h) &amp; VWAP(168h) &lt; VWAP(504h) &amp; zOFI(24h) &lt;= -0.80 &amp; 7d Rank &gt;= 3 &amp; FundZ &gt;= -1.0</div>
      </div>
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-bottom:1px solid #bbb">2. Signal GO / NO-GO Checklist Per Perpetual (Live 1H Close)</div>
      <table>
        <thead><tr><th>Perpetual</th><th>GO / NO Count</th><th>All Long &amp; Short Gate Checks</th></tr></thead>
        <tbody>{sig_matrix_rows}</tbody>
      </table>
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-top:1px solid #999;border-bottom:1px solid #bbb;margin-top:4px">3. Current Positions — Exact Stop-Loss ($) &amp; Trailing Stop Rules</div>
      <table>
        <thead><tr><th>Symbol</th><th>Type</th><th class="num">Entry → Live</th><th class="num">Stop-Loss ($ Risk)</th><th class="num">Trailing Stop &amp; Hold</th><th>Auto-Exit Rule</th></tr></thead>
        <tbody>{risk_rows}</tbody>
      </table>
    </div>

    <div id="tStats" class="tb-pane">
      <div style="background:#f3f1e6;padding:4px 8px;font-weight:700;border-bottom:1px solid #bbb">PERP_6 Institutional Microstructure Stats — VWAP Stack (48h / 168h / 504h), Real OFI, 8h Funding &amp; 14d ATR</div>
      <table>
        <thead><tr><th>Perpetual</th><th class="num">7d Rank</th><th class="num">Live Price</th><th class="num">VWAP 48h (%)</th><th class="num">VWAP 168h (%)</th><th class="num">VWAP 504h (%)</th><th class="num">zOFI 24h</th><th class="num">Funding Z (8h)</th><th class="num">14d ATR (2x SL)</th></tr></thead>
        <tbody>{stats_rows}</tbody>
      </table>
    </div>

    <div id="tHistory" class="tb-pane">
      <table>
        <thead><tr><th class="num">Deal</th><th>Symbol</th><th>Type</th><th>Entry UTC</th><th>Exit UTC</th><th class="num">Entry Px</th><th class="num">Exit Px</th><th class="num">Profit (ROI)</th><th>Exit Reason <span class="muted" style="font-weight:400">(click)</span></th></tr></thead>
        <tbody>{tr_rows}</tbody>
      </table>
    </div>

    <div id="tJournal" class="tb-pane">
      <table>
        <thead><tr><th>Execution &amp; Binance Testnet Journal (Newest First)</th></tr></thead>
        <tbody>{journal_rows}</tbody>
      </table>
    </div>

    <div class="mt5-tabs">
      <button class="mt5-tab active" onclick="mtTab('tTrade',this)">Trade ({len(st['positions'])})</button>
      <button class="mt5-tab" onclick="mtTab('tSignals',this)">Signals, GO/NO &amp; TP/SL ($)</button>
      <button class="mt5-tab" onclick="mtTab('tStats',this)">Stats (VWAP &amp; OFI)</button>
      <button class="mt5-tab" onclick="mtTab('tHistory',this)">History ({st['total_trades']})</button>
      <button class="mt5-tab" onclick="mtTab('tJournal',this)">Journal</button>
    </div>
  </div>

    <div class="statusbar">
    <span class="sb-cell">● Connected (Cloud Autopilot · 24/7 Crypto Perps 1H)</span>
    <span class="sb-cell">Strategy: L8-H22_ZERO_RUIN ($1,000 Ledger · $10,000 {b_label} Mirror)</span>
    <span class="sb-cell">Server-Side Mark-Price Stops: {'ARMED' if binance_summary else 'STANDBY'}</span>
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

  let targetMs = Date.parse("{next_dec_iso}");
  const cdEl = document.getElementById("nextDecCountdown");
  const tgtEl = document.getElementById("nextDecTarget");
  const pad = n => String(n).padStart(2, '0');
  const fmtTrt = (ms) => {{
    const d = new Date(ms + 3 * 3600 * 1000);
    return `(${{pad(d.getUTCHours())}}:${{pad(d.getUTCMinutes())}} TRT)`;
  }};
  const tickDec = () => {{
    if (!cdEl || !Number.isFinite(targetMs)) return;
    while (Date.now() - targetMs > 180000) {{
      targetMs += 3600 * 1000;
      if (tgtEl) tgtEl.textContent = fmtTrt(targetMs);
    }}
    const diff = Math.floor((targetMs - Date.now()) / 1000);
    if (diff > 0) {{
      const h = Math.floor(diff / 3600);
      const m = Math.floor((diff % 3600) / 60);
      const s = diff % 60;
      cdEl.textContent = h > 0 ? `${{h}}h ${{pad(m)}}m ${{pad(s)}}s` : `${{pad(m)}}m ${{pad(s)}}s`;
    }} else {{
      cdEl.textContent = "Evaluating 1H bar...";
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
    color: '#38bdf8', lineWidth: 2, priceLineVisible: true,
    priceFormat: {{ type: 'price', precision: 3, minMove: 0.001 }},
  }});
  indSeries.createPriceLine({{ price: 0.80, color: '#16a34a', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'Buy' }});
  indSeries.createPriceLine({{ price: 0.00, color: '#555555', lineWidth: 1, lineStyle: 0, axisLabelVisible: false, title: '' }});
  indSeries.createPriceLine({{ price: -0.80, color: '#ef4444', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'Sell' }});

  let syncing = false;
  eqChart.timeScale().subscribeVisibleLogicalRangeChange(r => {{
    if (syncing || !r) return; syncing = true; indChart.timeScale().setVisibleLogicalRange(r); syncing = false;
  }});
  indChart.timeScale().subscribeVisibleLogicalRangeChange(r => {{
    if (syncing || !r) return; syncing = true; eqChart.timeScale().setVisibleLogicalRange(r); syncing = false;
  }});

  let curTF = DATA.defaultMode;
  let curStats = {{ hi: 1000, lo: 1000, last: 1000, lastInd: DATA.nowZOFI }};
  const fmtT = (t) => {{
    if (typeof t === 'string') return t;
    const d = new Date(t * 1000);
    return d.toISOString().slice(0, 16).replace('T', ' ') + ' TRT';
  }};
  const setHud = (eqVal, indVal, tLabel) => {{
    const lbl = curTF === 'H1' ? 'H1 Live' : 'D1';
    const ts = tLabel ? `  [${{tLabel}}]` : '';
    const sgn = indVal >= 0 ? '+' : '';
    document.getElementById('hudEq').textContent =
      `H22_PERP6,${{lbl}}  Start:1000.00  High:${{curStats.hi.toFixed(2)}}  Low:${{curStats.lo.toFixed(2)}}  Eq:${{eqVal.toFixed(2)}}${{ts}}`;
    document.getElementById('hudInd').textContent =
      `MEAN_zOFI24(PERP_6) ${{sgn}}${{indVal.toFixed(3)}}  [>=+0.80 Buy Flow | <=-0.80 Sell Flow]`;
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

  // --- TradingView 1H Candlestick Trade Charts (Entries, Exits, Hard SL & Trail Arm) ---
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
      timeScale: {{ borderColor: '#334155', timeVisible: true, secondsVisible: false, rightOffset: 5 }},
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
    const dt = new Date(bar.time * 1000).toISOString().slice(5, 16).replace('T', ' ') + ' TRT';
    let posTxt = `FLAT · Closed:${{td.closed_cnt}} (${{td.net_real >= 0 ? '+' : ''}}$${{td.net_real.toFixed(2)}})`;
    if (td.open) {{
      const sgn = td.open.upnl >= 0 ? '+' : '';
      const trLbl = td.open.trail_on ? `TRAIL SL ${{td.open.stop.toFixed(p)}}` : `SL ${{td.open.stop.toFixed(p)}} | Arm ${{td.open.trail_arm.toFixed(p)}}`;
      posTxt = `OPEN ${{td.open.side}} (${{td.open.hrs}}h) @ ${{td.open.entry.toFixed(p)}} | ${{trLbl}} | ${{sgn}}$${{td.open.upnl.toFixed(2)}}`;
    }}
    hudTrade.textContent = `${{td.asset}} 1H [${{dt}}]  O:${{bar.open.toFixed(p)}} H:${{bar.high.toFixed(p)}} L:${{bar.low.toFixed(p)}} C:${{bar.close.toFixed(p)}}  |  ${{posTxt}}`;
  }}

  window.setChartMode = function(mode) {{
    curMode = mode;
    ['EQUITY', 'BTC', 'ETH', 'SOL', 'BNB', 'XRP', 'DOGE'].forEach(m => {{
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
      if (hdr) hdr.innerHTML = `H22_PERP6, <span id="tfLbl">${{curTF === 'H1' ? 'H1 Live' : 'D1'}}</span> — Interactive Equity &amp; 1H Trade Charts`;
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
    if (hdr) hdr.textContent = `${{td.asset}}, 1H — TradingView Entries, Exits, Hard SL & Trail Arm`;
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

    with open(H22_HTML, "w", encoding="utf-8") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# MAIN 1H CLOSED-BAR + LIVE STEP ENGINE
# ---------------------------------------------------------------------------
def run_h22_step(use_binance: bool = False, use_bybit: bool = False, use_hyperliquid: bool = False):
    print("Fetching live PERP_6 1H klines (real OFI) & 8h funding...")
    aligned, fund_map, live_px, src_lbl = fetch_all_perp_data()
    ctx = compute_h22_context(aligned, fund_map)
    n_bars = ctx["n_bars"]
    ref = aligned["BTCUSDT"]

    st = load_state()
    last_b = st.get("last_bucket")
    if last_b is None:
        todo_bars = [n_bars - 1]
    else:
        todo_bars = [t for t in range(720, n_bars) if int(ref["bucket"][t]) > int(last_b)]

    all_events: List[str] = []
    for t in todo_bars:
        b_id = int(ref["bucket"][t])
        ts_end_min = int(ref["ts_end"][t])
        bar_utc_str = datetime.fromtimestamp(ts_end_min * 60, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        d_t = int(ref["utc_date"][t])

        # 1. Manage existing open positions on closed 1H bar `t` (stops, trail, 8h funding, 168h max hold)
        for a in list(st["positions"].keys()):
            pos = st["positions"][a]
            h_i = float(aligned[a]["h"][t])
            l_i = float(aligned[a]["l"][t])
            c_i = float(aligned[a]["c"][t])
            side = int(pos["side"])
            pos["hours_held"] = int(pos.get("hours_held", 0)) + 1

            # Check 8h funding print inside this hour (at 00:00, 08:00, 16:00 UTC)
            bar_hr = datetime.fromtimestamp(ts_end_min * 60, tz=timezone.utc).hour
            if bar_hr in (0, 8, 16):
                ft, fr = fund_map[a]
                fidx = int(np.searchsorted(ft, ts_end_min, side="right")) - 1
                if fidx >= 0:
                    rate = float(fr[fidx])
                    # Long pays positive funding, Short receives positive funding
                    f_pnl = -side * float(pos["notional"]) * rate
                    st["cash"] += f_pnl
                    st["total_funding"] += f_pnl
                    pos["funding_accrued"] = float(pos.get("funding_accrued", 0.0)) + f_pnl

            # Conservative SL check first on bar `t`
            stopped = (side == 1 and l_i <= pos["stop_px"]) or (side == -1 and h_i >= pos["stop_px"])
            max_held = pos["hours_held"] >= MAX_HOLD_HOURS
            if stopped or max_held:
                exit_px = float(pos["stop_px"]) if stopped else c_i
                reason = ("TRAIL_STOP" if pos.get("trail_active") else "STOP_LOSS") if stopped else "MAX_HOLD_7D"
                gross = side * float(pos["qty"]) * (exit_px - float(pos["entry_px"]))
                exit_fee = float(pos["notional"]) * (ONE_WAY_FEE[a] + (STOP_SLIP if stopped else 0.0))
                fnd_tot = float(pos.get("funding_accrued", 0.0))
                net = gross - exit_fee - float(pos["entry_fee"]) + fnd_tot
                st["cash"] += gross - exit_fee
                st["realized_pnl"] += net
                st["total_fees"] += exit_fee
                st["total_trades"] += 1
                if net > 0:
                    st["wins"] += 1
                exit_det = _build_h22_exit_detail(
                    a, side, reason, pos, exit_px, h_i, l_i, c_i,
                    gross, exit_fee + float(pos["entry_fee"]), fnd_tot, net,
                )
                append_trade_csv({
                    "trade_id": st["total_trades"], "asset": a,
                    "side": "LONG" if side == 1 else "SHORT",
                    "entry_utc": pos["entry_utc"], "exit_utc": bar_utc_str,
                    "entry_px": round(pos["entry_px"], 6), "exit_px": round(exit_px, 6),
                    "qty": round(pos["qty"], 6), "notional": round(pos["notional"], 2),
                    "gross_pnl": round(gross, 2), "fees": round(exit_fee + pos["entry_fee"], 2),
                    "funding": round(fnd_tot, 2), "net_pnl": round(net, 2),
                    "roi_pct": round(net / max(pos["notional"], 1e-9) * 100.0, 2), "exit_reason": reason,
                    "exit_detail": exit_det,
                })
                del st["positions"][a]
                all_events.append(f"[{bar_utc_str}] {reason} {a} @ ${exit_px:.4g} (Net ${net:+.2f})")
                continue

            # Update causal trailing stop strictly AFTER bar `t` stop check
            if side == 1:
                pos["peak_px"] = max(float(pos.get("peak_px", pos["entry_px"])), h_i)
                if (pos["peak_px"] / pos["entry_px"] - 1.0) >= pos["trail_act"]:
                    pos["trail_active"] = True
                    cand = pos["peak_px"] * (1.0 - pos["trail_dist"])
                    if cand > pos["stop_px"]:
                        pos["stop_px"] = cand
            else:
                pos["peak_px"] = min(float(pos.get("peak_px", pos["entry_px"])), l_i)
                if (1.0 - pos["peak_px"] / pos["entry_px"]) >= pos["trail_act"]:
                    pos["trail_active"] = True
                    cand = pos["peak_px"] * (1.0 + pos["trail_dist"])
                    if cand < pos["stop_px"]:
                        pos["stop_px"] = cand

        # Mark-to-market equity before new entries on bar `t`
        upnl_pre = 0.0
        for a, pos in st["positions"].items():
            px_t = float(aligned[a]["c"][t])
            pos["last_px"] = px_t
            pos["last_upnl"] = int(pos["side"]) * float(pos["qty"]) * (px_t - float(pos["entry_px"]))
            upnl_pre += pos["last_upnl"]
        st["equity"] = st["cash"] + upnl_pre
        st["peak_equity"] = max(st["peak_equity"], st["equity"])
        dd_mult = _update_h22_brake(st, st["equity"], ts_end_min * 60, bar_utc_str, all_events)

        # 2. Evaluate exact locked L8-H22_ZERO_RUIN entries on closed bar `t`
        if ctx["mom_valid"][t]:
            cur_notl = sum(float(p["notional"]) for p in st["positions"].values())
            max_notl = st["equity"] * MAX_PORT_LEV
            for a in PERP_6:
                if a in st["positions"]:
                    continue
                c_t = float(aligned[a]["c"][t])
                fa = ctx["feats"][a]
                vw48, vw168, vw504 = fa["vw48"][t], fa["vw168"][t], fa["vw504"][t]
                zo, fz = fa["z_ofi24"][t], fa["fund_z"][t]
                rk = int(ctx["ranks"][a][t])
                if not (np.isfinite(vw48) and np.isfinite(vw168) and np.isfinite(vw504) and np.isfinite(zo) and np.isfinite(fz)):
                    continue

                side = 0
                if c_t > vw48 and vw48 > vw168 and zo >= 0.80 and rk <= 4 and fz <= 2.0:
                    side = 1
                elif c_t < vw48 and vw48 < vw168 and vw168 < vw504 and zo <= -0.80 and rk >= 3 and fz >= -1.0:
                    side = -1
                if side == 0:
                    continue

                atr = max(float(ctx["d_atrs"][a].get(d_t, 0.04)), 0.005)
                stop_dist = 2.0 * atr
                trail_dist = 2.5 * atr
                trail_act = 1.2 * atr
                lev = min(MAX_ASSET_LEV, RISK_BUDGET / stop_dist) * dd_mult
                alloc_notl = min(st["equity"] * lev, max(0.0, max_notl - cur_notl))
                if alloc_notl < MIN_NOTIONAL[a]:
                    continue

                entry_fee = alloc_notl * ONE_WAY_FEE[a]
                st["cash"] -= entry_fee
                st["total_fees"] += entry_fee
                qty = alloc_notl / c_t
                stop_px = c_t * (1.0 - side * stop_dist)
                trail_act_px = c_t * (1.0 + side * trail_act)
                st["positions"][a] = {
                    "side": side, "entry_utc": bar_utc_str, "entry_px": c_t, "last_px": c_t,
                    "peak_px": c_t, "last_upnl": 0.0, "stop_px": stop_px, "trail_act_px": trail_act_px,
                    "stop_dist": stop_dist, "trail_dist": trail_dist, "trail_act": trail_act,
                    "trail_active": False, "qty": qty, "notional": alloc_notl,
                    "lev": alloc_notl / max(st["equity"], 1e-9), "entry_fee": entry_fee,
                    "funding_accrued": 0.0, "hours_held": 0,
                }
                cur_notl += alloc_notl
                px_s = f"{c_t:,.2f}" if c_t >= 5 else f"{c_t:.4f}"
                sp_s = f"{stop_px:,.2f}" if stop_px >= 5 else f"{stop_px:.4f}"
                all_events.append(
                    f"[{bar_utc_str}] OPEN {'LONG' if side==1 else 'SHORT'} {a} @ ${px_s} | "
                    f"${alloc_notl:,.0f} ({alloc_notl/st['equity']:.2f}x) | Stop ${sp_s} | zOFI={zo:+.2f} Rk=#{rk}"
                )

        st["last_bucket"] = b_id
        st["last_bar_utc"] = bar_utc_str

    # 3. Live mark-to-market using latest live prices
    upnl_live = 0.0
    for a, pos in st["positions"].items():
        px_l = live_px[a]
        pos["last_px"] = px_l
        pos["last_upnl"] = int(pos["side"]) * float(pos["qty"]) * (px_l - float(pos["entry_px"]))
        upnl_live += pos["last_upnl"]
    st["equity"] = st["cash"] + upnl_live
    st["peak_equity"] = max(st["peak_equity"], st["equity"])
    _update_h22_brake(st, st["equity"], int(datetime.now(timezone.utc).timestamp()), datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), all_events)

    diag, mean_z_ofi = build_h22_diagnostics(ctx, live_px)
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    append_equity_csv({
        "date": today_utc, "equity": round(st["equity"], 2), "cash": round(st["cash"], 2),
        "upnl": round(upnl_live, 2),
        "drawdown_pct": round((st["equity"] / max(st["peak_equity"], 1e-9) - 1.0) * 100.0, 2),
        "gross_lev": round(sum(p["lev"] for p in st["positions"].values()), 3),
        "open_pos": len(st["positions"]), "mean_z_ofi": round(mean_z_ofi, 4),
    })

    # 4. Reconcile real Crypto Perps Paper Broker (Hyperliquid Testnet > Bybit Demo > Binance Testnet)
    broker_summary = None
    def _append_broker_logs(tag: str, logs: List[str], keywords: Tuple[str, ...]):
        recent_norm = {" ".join(e.split()) for e in (st.get("history_events", []) + all_events)[-20:]}
        for x in logs:
            if not any(k in x for k in keywords):
                continue
            ev_str = f"[{tag}] " + " ".join(str(x).split())
            is_err = any(w in ev_str.lower() for w in ("error", "403", "block", "fail"))
            if is_err and ev_str in recent_norm:
                continue
            if not is_err and all_events and all_events[-1] == ev_str:
                continue
            all_events.append(ev_str)
            recent_norm.add(ev_str)

    if use_hyperliquid:
        hl_pk = os.environ.get("HYPERLIQUID_TESTNET_PRIVATE_KEY", "").strip()
        hl_addr = os.environ.get("HYPERLIQUID_TESTNET_ADDRESS", "").strip() or None
        if hl_pk:
            print("Reconciling live perpetual positions & server-side stops with Hyperliquid Testnet...")
            broker = HyperliquidTestnetBroker(hl_pk, hl_addr)
            broker_summary, b_logs = broker.reconcile(st, live_px)
            for l in b_logs:
                print(f"  {l}")
            if b_logs:
                _append_broker_logs("HL", b_logs, ("BUY", "SELL", "CLOSED", "Armed", "error", "USDC"))
    elif use_bybit:
        y_key = os.environ.get("BYBIT_DEMO_API_KEY", "").strip()
        y_sec = os.environ.get("BYBIT_DEMO_API_SECRET", "").strip()
        if y_key and y_sec:
            print("Reconciling live perpetual positions & server-side stops with Bybit Demo V5 API...")
            broker = BybitDemoBroker(y_key, y_sec)
            broker_summary, b_logs = broker.reconcile(st, live_px)
            for l in b_logs:
                print(f"  {l}")
            if b_logs:
                _append_broker_logs("BYBIT", b_logs, ("Buy", "Sell", "CLOSED", "Armed", "error"))
    elif use_binance:
        b_key = os.environ.get("BINANCE_TESTNET_API_KEY", "").strip()
        b_sec = os.environ.get("BINANCE_TESTNET_API_SECRET", "").strip()
        if b_key and b_sec:
            print("Reconciling live perpetual positions & server-side STOP_MARKET with Binance Futures Testnet...")
            broker = BinanceTestnetBroker(b_key, b_sec)
            broker_summary, b_logs = broker.reconcile(st, live_px)
            for l in b_logs:
                print(f"  {l}")
            if b_logs:
                _append_broker_logs("BINANCE", b_logs, ("OPEN", "CLOSED", "BUY", "SELL", "Armed", "error"))

    # Prune historical duplicate broker error spam while preserving every real trade event
    merged_evs = st.get("history_events", []) + all_events
    cleaned_evs: List[str] = []
    seen_err = set()
    for ev in reversed(merged_evs):
        norm_ev = " ".join(str(ev).split())
        if any(w in norm_ev.lower() for w in ("auth/wallet error", "http 403", "cloudfront")):
            if norm_ev in seen_err:
                continue
            seen_err.add(norm_ev)
        cleaned_evs.append(norm_ev if "\n" in str(ev) else ev)
    cleaned_evs.reverse()
    if all_events or len(cleaned_evs) != len(st.get("history_events", [])):
        st["history_events"] = cleaned_evs[-100:]
    save_state(st)
    append_intraday_csv(datetime.now(timezone.utc).astimezone(TR_TZ).strftime("%Y-%m-%d %H:%M TRT"), st["equity"], mean_z_ofi)
    build_h22_dashboard(st, diag, mean_z_ofi, src_lbl, binance_summary=broker_summary, aligned=aligned, live_px=live_px)
    print(f"[H22 1H LIVE] Bar={st.get('last_bar_utc')} | Feed={src_lbl} | Open={len(st['positions'])} | Eq=${st['equity']:,.2f} | Mean zOFI={mean_z_ofi:+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyperliquid", action="store_true", help="Mirror orders & server-side stops to Hyperliquid Testnet (zero US geo-block)")
    ap.add_argument("--bybit", action="store_true", help="Mirror orders & server-side stops to Bybit Demo V5 API ($10k base)")
    ap.add_argument("--binance", action="store_true", help="Mirror orders & server-side stops to Binance Futures Testnet ($10k base)")
    args = ap.parse_args()
    run_h22_step(use_binance=args.binance, use_bybit=args.bybit, use_hyperliquid=args.hyperliquid)
