# -*- coding: utf-8 -*-
"""
XAUUSD Signalscanner als Streamlit App

Was die App macht
  1. Zeigt den aktuellen Kurs und meldet LONG oder SHORT mit Einstieg, Stopp Loss, drei Zielen
     und Lotgröße nach deinem Risiko. Dazu eine kurze Begründung, warum der Kurs gerade interessant ist.
  2. Alarmiert dich bei einem sehr großen Schwung (Meldung, Ton, optional Telegram aufs Handy).
  3. Wertet die letzten 12 Monate Gold aus (Trend, Unterstützungen und Widerstände, starke Handelsstunden,
     Wochentage, Muster mit Trefferquoten) und nutzt das Ergebnis direkt im Signal.
  4. Enthält den Backtest deiner Strategie.

Start
  pip install streamlit yfinance pandas numpy requests plotly
  streamlit run gold_streamlit_app.py

Hinweis: Keine Anlageberatung. Handel mit Hebel birgt ein hohes Verlustrisiko.
Kein Signal ist eine Garantie. Teste zuerst auf einem Demokonto.
"""

import base64
import csv
import io
import os
import wave
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import yfinance as yf
except ImportError:
    yf = None
try:
    import requests
except ImportError:
    requests = None

st.set_page_config(page_title="XAUUSD Signalscanner", page_icon="🥇", layout="wide")

TZ = "Europe/Berlin"

# =====================================================================
# FESTE EINSTELLUNGEN (die wichtigsten stellst du in der Seitenleiste ein)
# =====================================================================
DEFAULTS = {
    "symbol_candidates": ["XAU/USD", "XAUUSD=X", "GC=F"],   # XAU/USD für Twelve Data, GC=F ist der Goldfuture als Ersatz   # GC=F ist der Goldfuture als Ersatz
    "entry_interval": "15m",
    "entry_period": "30d",
    "trend_interval": "1h",
    "trend_period": "120d",
    "backtest_period": "59d",                    # Yahoo erlaubt bei 15m maximal 60 Tage
    "mt5_symbol": "XAUUSD",
    "mt5_time_offset_hours": 2,
    "log_file": "signale_log.csv",
    "contract_size": 100.0,                      # 1 Lot Gold = 100 Unzen
    "min_sl_atr": 1.0,
    "max_sl_atr": 2.5,
    "rr_targets": (1.0, 2.0, 3.0),
    "max_extension_atr": 2.5,
    "min_atr_usd": 1.5,
    "cooldown_minutes": 60,
    "news_minutes": 30,
    "bigmove_cooldown_minutes": 30,
    "backtest_rr": 2.0,
    "spread_usd": 0.30,
    "max_bars_in_trade": 32,
}

# Marktüberblick der letzten 12 Monate aus Marktberichten (Stand 15.12.2026).
# Einzelne Zahlen weichen je nach Quelle leicht ab, daher "ca.". Die Statistiken in der App
# dagegen werden bei jedem Start live aus den Kursdaten berechnet.
MARKET_CONTEXT = {
    "stand": "15.12.2026",
    "punkte": [
        "**Rekord Ende Januar:** Gold erreichte am 28./29.01.2026 ca. 5.590 USD. Am 30.01. folgte ein "
        "Tagesverlust von rund 9 Prozent (laut Berichten der größte seit 1983), ausgelöst durch einen "
        "starken Dollar, höhere Margin-Anforderungen und das Auflösen gehebelter Positionen.",
        "**Februar bis Juni:** Korrektur auf ca. 4.000 USD. Ein Ölpreisschock trieb die Inflation, die Fed "
        "schwenkte von Zinssenkungen auf Zinserhöhungen um. März war laut Berichten der schwächste Monat seit 2013.",
        "**September:** Erste Zinserhöhung der Fed (0,25 Prozent). Hohe Renditen und ein fester Dollar "
        "belasten Gold seitdem dauerhaft.",
        "**November:** Tief um den 25.11. bei ca. 3.430 USD, gut 38 Prozent unter dem Rekord. Danach Erholung "
        "auf 3.700 bis 3.800.",
        "**Dezember:** Fed-Sitzung am 9.12. (Erhöhung war eingepreist). Spanne ca. 3.640 bis 3.800, "
        "Kurs zuletzt um 3.720, unter den Durchschnitten EMA 50/100/200 (der 200er liegt bei ca. 4.340).",
        "**Jahresbilanz:** ca. minus 13 bis 14 Prozent seit Jahresbeginn. Gold reagiert 2026 vor allem auf "
        "Zinsen, Dollar und Fed. Gute Daten zur US-Inflation und zum Arbeitsmarkt (CPI, NFP) sowie Fed-Termine "
        "lösen die größten Schwünge aus.",
    ],
}

COMPS = ["htf", "ema", "macd", "rsi", "stoch", "vwap", "bb", "breakout", "pivot", "candle", "regime"]
COMP_NAMES = {
    "htf": "Trend 1 Stunde", "ema": "EMA Ausrichtung", "macd": "MACD Momentum",
    "rsi": "RSI", "stoch": "Stochastik", "vwap": "VWAP", "bb": "Bollinger Band",
    "breakout": "Ausbruch 20 Kerzen", "pivot": "Pivot Lage", "candle": "Kerzenmuster",
    "regime": "Tagestrend (Jahresbild)",
}


# =====================================================================
# HILFSFUNKTIONEN
# =====================================================================
def de(x, nd=2):
    """Zahl im deutschen Format, z. B. 3.720,45"""
    if x is None or not np.isfinite(x):
        return "n/a"
    s = "{:,.{}f}".format(x, nd)
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def show(fn, *args, **kw):
    """Streckt ein Element über die volle Breite, passend zur installierten Streamlit Version."""
    try:
        return fn(*args, width="stretch", **kw)
    except Exception:
        return fn(*args, use_container_width=True, **kw)


# =====================================================================
# DATEN
# =====================================================================
def _clean(df):
    if df is None or len(df) == 0:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=lambda x: str(x).lower())
    need = ["open", "high", "low", "close"]
    if not all(x in df.columns for x in need):
        return None
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[need + ["volume"]].dropna(subset=need)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(TZ)
    df.index.name = "time"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _yahoo(sym, period, interval):
    if yf is None:
        raise RuntimeError("yfinance fehlt. Installiere mit: pip install yfinance")
    return _clean(yf.download(sym, period=period, interval=interval, progress=False, auto_adjust=False))

def _twelve(symbol, interval, n=500):
    import requests
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": n,
        "timezone": "UTC",
        "apikey": st.secrets["TWELVE_DATA_KEY"],
    }
    antwort = requests.get(url, params=params, timeout=10).json()
    if "values" not in antwort:
        raise RuntimeError("Twelve Data Fehler: " + str(antwort.get("message", antwort)))
    df = pd.DataFrame(antwort["values"])
    df["time"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.set_index("time").sort_index()
    for spalte in ["open", "high", "low", "close"]:
        df[spalte] = df[spalte].astype(float)
    
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df.index = df.index.tz_convert(TZ)
    return df[["open", "high", "low", "close", "volume"]]


def _mt5(tf_name, n, symbol, offset):
    try:
        import MetaTrader5 as mt5
    except ImportError:
        raise RuntimeError("MetaTrader5 fehlt. Installiere mit: pip install MetaTrader5")
    if not mt5.initialize():
        raise RuntimeError("MetaTrader 5 konnte nicht gestartet werden. Terminal geöffnet?")
    mt5.symbol_select(symbol, True)
    rates = mt5.copy_rates_from_pos(symbol, getattr(mt5, tf_name), 0, n)
    if rates is None or len(rates) == 0:
        raise RuntimeError("Keine MT5 Daten für %s" % symbol)
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s") - pd.Timedelta(hours=offset)
    df = df.set_index("time")
    df["volume"] = df["tick_volume"]
    return _clean(df)


def make_demo(days=300, seed=42):
    """Künstliche Kursdaten nur zum Testen der App. Kein Zusammenhang zum echten Markt."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp.now(tz=TZ).floor("15min"), periods=days * 96, freq="15min")
    idx = idx[idx.dayofweek < 5]
    n = len(idx)
    drift = np.repeat(rng.normal(0, 0.25, n // 64 + 1), 64)[:n]
    close = 3800 + np.cumsum(drift + rng.normal(0, 2.0, n))
    openp = np.r_[close[0], close[:-1]]
    high = np.maximum(openp, close) + np.abs(rng.normal(0, 1.2, n))
    low = np.minimum(openp, close) - np.abs(rng.normal(0, 1.2, n))
    df = pd.DataFrame({"open": openp, "high": high, "low": low, "close": close,
                       "volume": rng.integers(100, 1000, n).astype(float)}, index=idx)
    df.index.name = "time"
    h = df.resample("1h").agg({"open": "first", "high": "max", "low": "min",
                               "close": "last", "volume": "sum"}).dropna()
    h.index.name = "time"
    return df, h


@st.cache_data(ttl=25, show_spinner=False)
def load_intraday(source, entry_period, mt5_symbol, mt5_offset):
    """15 Minuten Kerzen (Einstieg) und 1 Stunden Kerzen (Trend)."""
    if source == "demo":
        df, h = make_demo()
        return df.iloc[-3000:], h, "DEMO"
    if source == "mt5":
        return (_mt5("TIMEFRAME_M15", 4000, mt5_symbol, mt5_offset),
                _mt5("TIMEFRAME_H1", 3000, mt5_symbol, mt5_offset), "MT5 " + mt5_symbol)
    if source == "twelve":
        return (_twelve("XAU/USD", "15min", 1000), _twelve("XAU/USD", "1h", 500), "XAU/USD live")
    last_err = None
    for sym in DEFAULTS["symbol_candidates"]:
        try:
            e = _yahoo(sym, entry_period, DEFAULTS["entry_interval"])
            h = _yahoo(sym, DEFAULTS["trend_period"], DEFAULTS["trend_interval"])
            if e is not None and h is not None and len(e) > 250 and len(h) > 210:
                return e, h, sym
        except Exception as ex:
            last_err = ex
    raise RuntimeError("Keine Daten von Yahoo erhalten. Letzter Fehler: %s" % last_err)


# =====================================================================
# INDIKATOREN
# =====================================================================
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    delta = s.diff()
    up = delta.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def true_range(d):
    pc = d["close"].shift(1)
    return pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)


def adx_calc(d, n=14):
    up = d["high"].diff()
    dn = -d["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    atr_w = true_range(d).ewm(alpha=1.0 / n, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1.0 / n, adjust=False).mean() / atr_w
    mdi = 100 * minus_dm.ewm(alpha=1.0 / n, adjust=False).mean() / atr_w
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False).mean(), pdi, mdi


def daily_regime(daily):
    """Tagestrend aus dem Jahresbild: +1 stark aufwärts, -1 stark abwärts. EMA 20 gegen 50, braucht mindestens 50 Tage."""
    c = daily["close"]
    e20, e50 = ema(c, 20), ema(c, 50)
    reg = 0.6 * np.sign(e20 - e50) + 0.4 * np.sign(c - e20)
    reg.iloc[:50] = 0.0
    return reg


def regime_text(reg):
    if reg >= 0.99:
        return "Aufwärtstrend (stark)"
    if reg > 0:
        return "Aufwärtstrend (schwach)"
    if reg <= -0.99:
        return "Abwärtstrend (stark)"
    if reg < 0:
        return "Abwärtstrend (schwach)"
    return "Seitwärts"


def analyze(entry, htf, cfg, daily=None):
    """Berechnet alle Indikatoren, den Score und die Filter für jede Kerze."""
    d = entry.copy()
    c, h, l, o = d["close"], d["high"], d["low"], d["open"]

    for n in (9, 21, 50, 200):
        d["ema%d" % n] = ema(c, n)
    d["rsi"] = rsi(c, 14)
    macd_line = ema(c, 12) - ema(c, 26)
    d["macd_hist"] = macd_line - ema(macd_line, 9)
    d["atr"] = true_range(d).ewm(alpha=1.0 / 14, adjust=False).mean()
    d["adx"], d["pdi"], d["mdi"] = adx_calc(d)

    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    d["bb_up"], d["bb_low"] = mid + 2 * sd, mid - 2 * sd
    d["pctb"] = (c - d["bb_low"]) / (d["bb_up"] - d["bb_low"])

    lowest, highest = l.rolling(14).min(), h.rolling(14).max()
    k = 100 * (c - lowest) / (highest - lowest).replace(0, np.nan)
    d["stoch_k"] = k.rolling(3).mean()
    d["stoch_d"] = d["stoch_k"].rolling(3).mean()

    key = pd.Series(d.index.date, index=d.index)
    tp = (h + l + c) / 3
    vol = d["volume"].replace(0, np.nan)
    if vol.isna().all():
        vol = pd.Series(1.0, index=d.index)
    else:
        vol = vol.fillna(vol.median())
    d["vwap"] = (tp * vol).groupby(key).cumsum() / vol.groupby(key).cumsum()

    dly = d.groupby(key).agg(dh=("high", "max"), dl=("low", "min"), dc=("close", "last"))
    prev = dly.shift(1)
    d["pd_high"], d["pd_low"], d["pd_close"] = key.map(prev["dh"]), key.map(prev["dl"]), key.map(prev["dc"])
    d["pivot"] = (d["pd_high"] + d["pd_low"] + d["pd_close"]) / 3
    d["r1"], d["s1"] = 2 * d["pivot"] - d["pd_low"], 2 * d["pivot"] - d["pd_high"]
    rng_prev = d["pd_high"] - d["pd_low"]
    d["r2"], d["s2"] = d["pivot"] + rng_prev, d["pivot"] - rng_prev

    d["hh20"], d["ll20"] = h.rolling(20).max().shift(1), l.rolling(20).min().shift(1)
    d["swing_low"], d["swing_high"] = l.rolling(10).min(), h.rolling(10).max()

    # Trend der 1 Stunden Ebene. Der Wert gilt erst nach Schluss der Stundenkerze (kein Blick in die Zukunft).
    t = htf.copy()
    t["e20"], t["e50"] = ema(t["close"], 20), ema(t["close"], 50)
    t["trend"] = 0.6 * np.sign(t["e20"] - t["e50"]) + 0.4 * np.sign(t["close"] - t["e20"])
    t.index = t.index + pd.Timedelta(hours=1)
    t.index.name = "time"
    d["htf_trend"] = t["trend"].reindex(d.index, method="ffill").fillna(0.0)

    # Tagestrend aus dem Jahresbild. Es zählt der Stand vom Vortag (kein Blick in die Zukunft).
    d["reg"] = 0.0
    if daily is not None and len(daily) > 60:
        reg = daily_regime(daily).shift(1)
        reg.index = reg.index.date
        d["reg"] = key.map(reg).ffill().fillna(0.0).astype(float)

    # ---------------- Score Bausteine ----------------
    idx = d.index
    S = lambda arr: pd.Series(arr, index=idx).astype(float)

    d["s_htf"] = 25 * d["htf_trend"]

    bull = (d["ema9"] > d["ema21"]) & (d["ema21"] > d["ema50"])
    bear = (d["ema9"] < d["ema21"]) & (d["ema21"] < d["ema50"])
    d["s_ema"] = S(np.select([bull, bear, d["ema9"] > d["ema21"]], [15, -15, 4], -4))

    hist = d["macd_hist"]
    rising = hist > hist.shift(1)
    d["s_macd"] = S(np.select([(hist > 0) & rising, hist > 0, (hist < 0) & ~rising, hist < 0],
                              [10, 4, -10, -4], 0))

    r = d["rsi"]
    d["s_rsi"] = S(np.select([r >= 75, r >= 50, r <= 25, r < 50], [-6, 8, 6, -8], 0))

    kk, dd = d["stoch_k"], d["stoch_d"]
    cross_up = (kk > dd) & (kk.shift(1) <= dd.shift(1))
    cross_dn = (kk < dd) & (kk.shift(1) >= dd.shift(1))
    d["s_stoch"] = S(np.select([cross_up & (kk < 80), cross_dn & (kk > 20), kk > dd, kk < dd],
                               [6, -6, 2, -2], 0))

    d["s_vwap"] = S(np.select([c > d["vwap"], c < d["vwap"]], [8, -8], 0))

    pb = d["pctb"]
    d["s_bb"] = S(np.select([pb > 1, pb < 0, pb >= 0.5, pb < 0.5], [-3, 3, 4, -4], 0))

    d["s_breakout"] = S(np.select([c > d["hh20"], c < d["ll20"]], [10, -10], 0))
    d["s_pivot"] = S(np.select([c > d["pivot"], c < d["pivot"]], [4, -4], 0))

    body = (c - o).abs()
    rng_c = h - l
    up_w = h - np.maximum(c, o)
    lo_w = np.minimum(c, o) - l
    bull_eng = (c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1)) & (o <= c.shift(1))
    bear_eng = (c < o) & (c.shift(1) > o.shift(1)) & (c <= o.shift(1)) & (o >= c.shift(1))
    hammer = (lo_w > 2 * body) & (up_w <= body) & (rng_c > 0.5 * d["atr"])
    star = (up_w > 2 * body) & (lo_w <= body) & (rng_c > 0.5 * d["atr"])
    d["s_candle"] = S(np.select([bull_eng, bear_eng, hammer, star], [6, -6, 5, -5], 0))

    d["s_regime"] = 8 * d["reg"]   # neu: Rückenwind oder Gegenwind durch den Tagestrend

    # Starker Schwung: mehr als 2 ATR in 8 Kerzen (2 Stunden). Dann bremsen die trägen Trends nicht mehr.
    move = (c - c.shift(8)) / d["atr"]
    d["mom_up"] = (move >= 2.0) & (d["ema9"] > d["ema21"])
    d["mom_dn"] = (move <= -2.0) & (d["ema9"] < d["ema21"])
    for col in ("s_htf", "s_regime"):
        against = (d["mom_up"] & (d[col] < 0)) | (d["mom_dn"] & (d[col] > 0))
        d.loc[against, col] = 0.0

    d["score"] = d[["s_" + x for x in COMPS]].sum(axis=1).clip(-100, 100)

    # ---------------- Filter ----------------
    hour = d.index.hour + d.index.minute / 60.0
    d["hour"] = hour
    start, end = cfg["trade_hours_berlin"]
    d["f_session"] = (hour >= start) & (hour < end) & (d.index.dayofweek < 5)
    d["f_adx"] = d["adx"] >= cfg["min_adx"]
    d["f_atr"] = d["atr"] >= cfg["min_atr_usd"]
    d["f_ext"] = (c - d["ema21"]).abs() <= cfg["max_extension_atr"] * d["atr"]
    d["f_htf_long"] = ((d["htf_trend"] > 0) & ~d["mom_dn"]) | d["mom_up"]
    d["f_htf_short"] = ((d["htf_trend"] < 0) & ~d["mom_up"]) | d["mom_dn"]
    d["f_rsi_long"] = d["rsi"] < 78
    d["f_rsi_short"] = d["rsi"] > 22
    base = d["f_session"] & d["f_adx"] & d["f_atr"] & d["f_ext"]
    d["long_sig"] = (d["score"] >= cfg["min_score"]) & base & d["f_htf_long"] & d["f_rsi_long"]
    d["short_sig"] = (d["score"] <= -cfg["min_score"]) & base & d["f_htf_short"] & d["f_rsi_short"]
    return d


# =====================================================================
# JAHRESANALYSE (letzte 12 Monate)
# =====================================================================
def build_daily(h1):
    """Tageskerzen aus den Stundendaten. Der Handelstag endet um 23 Uhr Berlin (New Yorker Schluss)."""
    g = h1.resample("1D", offset="23h")
    dd = g.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    dd["n"] = g["close"].count()
    dd = dd[dd["n"] >= 8].drop(columns="n")
    dd.index = (dd.index + pd.Timedelta(hours=1)).tz_localize(None).normalize()
    dd.index.name = "day"
    return dd


def find_levels(dd, w=4):
    """Unterstützungen und Widerstände aus Wendepunkten im Tageschart, nahe Punkte werden zu Zonen."""
    atr_d = float(true_range(dd).ewm(alpha=1.0 / 14, adjust=False).mean().iloc[-1])
    tol = 0.35 * atr_d
    hi, lo = dd["high"].values, dd["low"].values
    pts = []
    for i in range(w, len(dd) - w):
        if hi[i] == hi[i - w:i + w + 1].max():
            pts.append((hi[i], i))
        if lo[i] == lo[i - w:i + w + 1].min():
            pts.append((lo[i], i))
    pts.sort()
    clusters = []
    for p, i in pts:
        if clusters and p - clusters[-1][-1][0] <= tol:
            clusters[-1].append((p, i))
        else:
            clusters.append([(p, i)])
    rows = []
    for cl in clusters:
        if len(cl) >= 2:
            rows.append({"preis": float(np.mean([x[0] for x in cl])), "tests": len(cl),
                         "zuletzt": dd.index[max(x[1] for x in cl)], "name": "Zone"})
    rows.append({"preis": float(dd["high"].max()), "tests": 1, "zuletzt": dd["high"].idxmax(), "name": "Jahreshoch"})
    rows.append({"preis": float(dd["low"].min()), "tests": 1, "zuletzt": dd["low"].idxmin(), "name": "Jahrestief"})
    return pd.DataFrame(rows).sort_values("preis").reset_index(drop=True), atr_d


def pattern_table(dd):
    """Wie oft folgte auf ein Tagesmuster die erwartete Bewegung? Zählt nur das letzte Jahr."""
    c = dd["close"]
    r = c.pct_change()
    thr = r.abs().quantile(0.9)
    f1 = c.shift(-1) / c - 1
    f5 = c.shift(-5) / c - 1
    hh20 = dd["high"].rolling(20).max().shift(1)
    ll20 = dd["low"].rolling(20).min().shift(1)
    red, green = r < 0, r > 0
    specs = [
        ("Großer grüner Tag (stärkste 10 %)", r > thr, f1, 1, "Folgetag steigt weiter"),
        ("Großer roter Tag (stärkste 10 %)", r < -thr, f1, -1, "Folgetag fällt weiter"),
        ("3 rote Tage in Folge", red & red.shift(1, fill_value=False) & red.shift(2, fill_value=False), f1, 1, "Folgetag Erholung"),
        ("3 grüne Tage in Folge", green & green.shift(1, fill_value=False) & green.shift(2, fill_value=False), f1, -1, "Folgetag Rücksetzer"),
        ("Schluss über 20 Tage Hoch (Ausbruch)", c > hh20, f5, 1, "nach 5 Tagen höher"),
        ("Schluss unter 20 Tage Tief (Abbruch)", c < ll20, f5, -1, "nach 5 Tagen tiefer"),
    ]
    rows = []
    for name, mask, fwd, sign, meaning in specs:
        m = mask.fillna(False) & fwd.notna()
        n = int(m.sum())
        if n == 0:
            continue
        res = fwd[m] * sign * 100
        rows.append({"Muster": name, "Erwartung": meaning, "Anzahl": n,
                     "Trefferquote %": round(float((res > 0).mean() * 100), 1),
                     "Ø Ergebnis %": round(float(res.mean()), 2),
                     "Hinweis": "wenig Daten, nicht überbewerten" if n < 15 else ""})
    return pd.DataFrame(rows)


@st.cache_data(ttl=1800, show_spinner=False)
def load_year_analysis(source, mt5_symbol, mt5_offset):
    """Lädt 12 Monate Stundendaten und berechnet alle Muster. Wird 30 Minuten zwischengespeichert."""
    if source == "demo":
        h1 = make_demo()[1]
        sym = "DEMO"
    elif source == "mt5":
        h1 = _mt5("TIMEFRAME_H1", 6500, mt5_symbol, mt5_offset)
        sym = "MT5 " + mt5_symbol
    else:
        h1, sym = None, None
        if source == "twelve":
            try:
                h1, sym = _twelve("XAU/USD", "1h", 5000), "XAU/USD"
            except Exception:
                h1 = None
        for s in (DEFAULTS["symbol_candidates"] if h1 is None else []):
            try:
                x = _yahoo(s, "1y", "1h")
                if x is not None and len(x) > 1500:
                    h1, sym = x, s
                    break
            except Exception:
                continue
        if h1 is None:
            raise RuntimeError("Keine Jahresdaten von Yahoo erhalten.")

    dd = build_daily(h1)
    if len(dd) < 60:
        raise RuntimeError("Zu wenige Tagesdaten für die Jahresanalyse.")
    price = float(h1["close"].iloc[-1])
    levels, atr_d = find_levels(dd)

    c = dd["close"]
    e50, e200 = ema(c, 50), ema(c, 200)
    reg_now = float(daily_regime(dd).iloc[-1])
    ret = c.pct_change() * 100
    rng_pct = (dd["high"] - dd["low"]) / c * 100

    # Schwellen für den Schwung Alarm (in Prozent, damit sie bei jedem Kursniveau passen)
    cl = h1["close"]
    ix = h1.index.to_series()
    m1 = (cl.pct_change() * 100).abs().where(ix.diff() <= pd.Timedelta(hours=3))
    m4 = (cl.pct_change(4) * 100).abs().where(ix.diff(4) <= pd.Timedelta(hours=8))
    th = {"p95_1": float(m1.quantile(0.95)), "p99_1": float(m1.quantile(0.99)),
          "p95_4": float(m4.quantile(0.95)), "p99_4": float(m4.quantile(0.99))}

    # Starke Handelsstunden und Wochentage
    hr = h1.copy()
    hr["rng"] = (hr["high"] - hr["low"]) / hr["open"] * 100
    hour_stats = hr.groupby(hr.index.hour)["rng"].mean()
    top_hours = [int(x) for x in hour_stats.sort_values(ascending=False).head(5).index]
    wd = pd.DataFrame({"rng": rng_pct, "ret": ret}, index=dd.index)
    wd["tag"] = wd.index.dayofweek
    names = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
    wd_stats = wd.groupby("tag").agg(spanne=("rng", "mean"), grün=("ret", lambda s: (s > 0).mean() * 100),
                                     veraend=("ret", "mean"))
    wd_stats.index = [names[i] for i in wd_stats.index]

    # Monatsübersicht
    per = dd.index.to_period("M")
    mo_open = dd["open"].groupby(per).first()
    mo = pd.DataFrame({
        "Monat": [str(p) for p in mo_open.index],
        "Veränderung %": ((dd["close"].groupby(per).last() / mo_open - 1) * 100).round(1).values,
        "Spanne %": ((dd["high"].groupby(per).max() - dd["low"].groupby(per).min()) / mo_open * 100).round(1).values,
    })

    hi_idx, lo_idx = dd["high"].idxmax(), dd["low"].idxmin()
    key = {
        "high": float(dd["high"].max()), "high_day": hi_idx, "low": float(dd["low"].min()), "low_day": lo_idx,
        "from_high_pct": (price / float(dd["high"].max()) - 1) * 100,
        "year_pct": (price / float(dd["open"].iloc[0]) - 1) * 100,
        "avg_range_pct": float(rng_pct.mean()), "avg_range_usd": float((dd["high"] - dd["low"]).mean()),
        "atr_now": atr_d, "atr_avg": float(true_range(dd).mean()),
        "ema50": float(e50.iloc[-1]), "ema200": float(e200.iloc[-1]) if len(dd) >= 200 else float("nan"),
        "price": price, "days": len(dd),
    }
    return {"sym": sym, "daily": dd, "levels": levels, "atr_d": atr_d, "th": th, "hour_stats": hour_stats,
            "top_hours": top_hours, "wd_stats": wd_stats, "patterns": pattern_table(dd), "months": mo,
            "reg": reg_now, "reg_txt": regime_text(reg_now), "key": key,
            "e50": e50, "e200": e200, "last_bar": h1.index[-1]}


# =====================================================================
# HANDELSPLAN, SCHWUNG, BEGRÜNDUNG
# =====================================================================
def sl_distance(atr_v, swing, price, direction, cfg):
    if not np.isfinite(atr_v) or atr_v <= 0:
        return None
    if np.isfinite(swing):
        raw = price - (swing - 0.2 * atr_v) if direction > 0 else (swing + 0.2 * atr_v) - price
    else:
        raw = 1.5 * atr_v
    return float(min(max(raw, cfg["min_sl_atr"] * atr_v), cfg["max_sl_atr"] * atr_v))


def trade_plan(row, price, direction, cfg):
    swing = row["swing_low"] if direction > 0 else row["swing_high"]
    dist = sl_distance(float(row["atr"]), float(swing), price, direction, cfg)
    if dist is None:
        return None
    sl = price - direction * dist
    tps = [price + direction * dist * rr for rr in cfg["rr_targets"]]
    risk_money = cfg["account_balance"] * cfg["risk_percent"] / 100.0
    lots = max(0.01, round(risk_money / (dist * cfg["contract_size"]), 2))
    return {"entry": price, "sl": sl, "dist": dist, "tps": tps, "lots": lots, "risk_money": risk_money}


def in_blackout(now, cfg):
    for s in cfg["news_times"]:
        try:
            t = pd.Timestamp(datetime.strptime(s, "%d.%m.%Y %H:%M")).tz_localize(TZ)
        except Exception:
            continue
        if abs((now - t).total_seconds()) / 60.0 <= cfg["news_minutes"]:
            return s
    return None


def thresholds_from_entry(d):
    """Ersatz, falls keine Jahresdaten da sind: Schwellen aus den geladenen 15 Minuten Daten."""
    c = d["close"]
    m1 = (c.pct_change(4) * 100).abs().dropna()
    m4 = (c.pct_change(16) * 100).abs().dropna()
    return {"p95_1": float(m1.quantile(0.95)), "p99_1": float(m1.quantile(0.99)),
            "p95_4": float(m4.quantile(0.95)), "p99_4": float(m4.quantile(0.99))}


def detect_bigmove(d, th, stale):
    """Erkennt einen sehr großen Schwung: ungewöhnlich starke Bewegung in 1 oder 4 Stunden oder eine Riesenkerze."""
    none = {"level": 0}
    if stale or len(d) < 40:
        return none
    c = d["close"]
    price = float(c.iloc[-1])
    mv1 = (price / float(c.iloc[-5]) - 1) * 100
    mv4 = (price / float(c.iloc[-17]) - 1) * 100
    usd1, usd4 = price - float(c.iloc[-5]), price - float(c.iloc[-17])
    atr = float(d["atr"].iloc[-2])
    two = d.iloc[-2:]
    ranges = (two["high"] - two["low"]).values
    k = int(np.argmax(ranges))
    rng_mult = float(ranges[k]) / atr if atr > 0 else 0.0
    candle_dir = 1 if float(two["close"].iloc[k] - two["open"].iloc[k]) >= 0 else -1

    ratios = [abs(mv1) / th["p95_1"], abs(mv4) / th["p95_4"], rng_mult / 2.5]
    best = int(np.argmax(ratios))
    if ratios[best] < 1:
        return none
    extreme = abs(mv1) >= th["p99_1"] or abs(mv4) >= th["p99_4"] or rng_mult >= 4
    direction = (1 if mv1 > 0 else -1) if best == 0 else ((1 if mv4 > 0 else -1) if best == 1 else candle_dir)
    pct = "99" if extreme else "95"
    way = "nach oben" if direction > 0 else "nach unten"
    if best == 0:
        what = "%s%s $ (%s %%) in der letzten Stunde" % ("+" if usd1 > 0 else "", de(usd1, 1), de(mv1, 2))
        rare = "Größer als %s %% aller Stundenbewegungen der letzten 12 Monate." % pct
    elif best == 1:
        what = "%s%s $ (%s %%) in den letzten 4 Stunden" % ("+" if usd4 > 0 else "", de(usd4, 1), de(mv4, 2))
        rare = "Größer als %s %% aller 4-Stunden-Bewegungen der letzten 12 Monate." % pct
    else:
        what = "Kerze mit %s $ Spanne (%s mal die übliche Schwankung)" % (de(float(ranges[k]), 1), de(rng_mult, 1))
        rare = "Ein Ausreißer, der nur selten vorkommt."
    return {"level": 2 if extreme else 1, "dir": direction,
            "title": "%s Schwung %s" % ("EXTREMER" if extreme else "Großer", way),
            "text": "%s. %s" % (what, rare), "mv1": mv1, "mv4": mv4}


def nearest_levels(ya, price):
    if not ya or ya["levels"] is None or ya["levels"].empty:
        return None, None
    L = ya["levels"]
    above = L[L["preis"] > price].sort_values("preis")
    below = L[L["preis"] <= price].sort_values("preis", ascending=False)
    return (above.iloc[0].to_dict() if len(above) else None,
            below.iloc[0].to_dict() if len(below) else None)


def level_note(plan, direction, lv_above, lv_below):
    lv = lv_above if direction > 0 else lv_below
    if not plan or lv is None:
        return ""
    p = float(lv["preis"])
    dist = abs(p - plan["entry"])
    kind = "Widerstand" if direction > 0 else "Unterstützung"
    if lv["name"] == "Zone":
        what = "%s bei %s (%d mal getestet)" % (kind, de(p, 0), int(lv["tests"]))
    else:
        what = "%s bei %s (%s)" % (kind, de(p, 0), lv["name"])
    txt = "Nächster %s, %s $ vom Einstieg entfernt." % (what, de(dist, 0))
    ahead = [i + 1 for i, tp in enumerate(plan["tps"]) if (tp > p if direction > 0 else tp < p)]
    if dist < plan["dist"]:
        txt += " Achtung: Das ist näher als dein Stopp, das Chance-Risiko-Verhältnis ist schlecht."
    elif ahead:
        txt += " Er liegt vor Ziel %d, dort besser Teilgewinn mitnehmen." % ahead[0]
    else:
        txt += " Alle drei Ziele liegen davor."
    return txt


REASON_TXT = {
    "htf": ("der 1-Stunden-Trend zeigt nach oben", "der 1-Stunden-Trend zeigt nach unten"),
    "ema": ("die EMAs 9, 21 und 50 sind sauber nach oben gestaffelt", "die EMAs 9, 21 und 50 sind sauber nach unten gestaffelt"),
    "macd": ("das MACD-Momentum baut sich nach oben auf", "das MACD-Momentum baut sich nach unten auf"),
    "rsi": ("der RSI stützt die Aufwärtsbewegung", "der RSI stützt die Abwärtsbewegung"),
    "stoch": ("die Stochastik dreht nach oben", "die Stochastik dreht nach unten"),
    "vwap": ("der Kurs liegt über dem Tages-VWAP", "der Kurs liegt unter dem Tages-VWAP"),
    "bb": ("der Kurs läuft in der oberen Bollinger-Hälfte", "der Kurs läuft in der unteren Bollinger-Hälfte"),
    "breakout": ("der Kurs bricht über das 20-Kerzen-Hoch aus", "der Kurs bricht unter das 20-Kerzen-Tief aus"),
    "pivot": ("der Kurs liegt über dem Tages-Pivot", "der Kurs liegt unter dem Tages-Pivot"),
    "candle": ("eine bullische Kerzenformation bestätigt", "eine bärische Kerzenformation bestätigt"),
    "regime": ("das Tageschart läuft mit (Aufwärtstrend)", "das Tageschart läuft mit (Abwärtstrend)"),
}


def _join(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " und " + parts[-1]


def explain(last, side, direction, plan, score, blocked, bigmove, regime_txt, reg, lv_above, lv_below,
            hot_hour, cfg):
    """Kurze Begründung auf Deutsch: warum der Kurs gerade interessant ist."""
    name = "Long" if side > 0 else "Short"
    reasons = []
    for comp in COMPS:
        v = float(last["s_" + comp])
        if v * side > 0 and abs(v) >= 4:
            reasons.append((abs(v), comp))
    reasons = [c for _, c in sorted(reasons, reverse=True)][:3]
    texts = []
    for comp in reasons:
        if comp == "rsi" and side > 0 and float(last["rsi"]) <= 25:
            texts.append("der RSI ist überverkauft, eine Erholung ist wahrscheinlich")
        elif comp == "rsi" and side < 0 and float(last["rsi"]) >= 75:
            texts.append("der RSI ist überkauft, ein Rücksetzer ist wahrscheinlich")
        else:
            texts.append(REASON_TXT[comp][0 if side > 0 else 1])

    out = []
    if direction != 0:
        out.append("%s-Chance, weil %s." % (name, _join(texts) if texts else "mehrere Indikatoren in dieselbe Richtung zeigen"))
    else:
        why = ("Das Setup ist blockiert (%s)." % ", ".join(blocked)) if blocked else \
              "Der Score (%+.0f) ist noch unter der Schwelle von %d." % (score, cfg["min_score"])
        out.append("Kein Signal. %s" % why)
        lean = "Long" if side > 0 else "Short"
        trig = float(last["hh20"]) if side > 0 else float(last["ll20"])
        out.append("Tendenz: %s. Interessant wird es bei einem %s %s." % (
            lean, "Ausbruch über" if side > 0 else "Bruch unter", de(trig, 0)))

    with_trend = (reg > 0 and side > 0) or (reg < 0 and side < 0)
    if reg != 0:
        if with_trend:
            out.append("Das passt zum Tagestrend (%s)." % regime_txt)
        else:
            out.append("Achtung: Das läuft gegen den Tagestrend (%s). Kleiner handeln und Gewinne früher sichern." % regime_txt)
    note = level_note(plan, side, lv_above, lv_below) if plan else ""
    if note:
        out.append(note)
    if bigmove.get("level", 0) > 0 and bigmove["dir"] == side:
        out.append("Der Kurs ist schon stark gelaufen, nicht hinterherlaufen, besser einen kleinen Rücksetzer abwarten.")
    elif hot_hour:
        out.append("Aktuell eine der bewegungsstärksten Handelsstunden des letzten Jahres.")
    return " ".join(out)


def build_report(d, cfg, symbol, ya, demo=False):
    last, live = d.iloc[-2], d.iloc[-1]
    price = float(live["close"])
    score = float(last["score"])
    now = pd.Timestamp.now(tz=TZ)

    direction = 1 if last["long_sig"] else (-1 if last["short_sig"] else 0)
    blocked = []
    if abs(score) >= cfg["min_score"] and direction == 0:
        dn = 1 if score > 0 else -1
        checks = [
            ("außerhalb der Handelszeit", last["f_session"]),
            ("Trendstärke (ADX) zu gering", last["f_adx"]),
            ("Schwankung zu gering", last["f_atr"]),
            ("Kurs schon zu weit gelaufen", last["f_ext"]),
            ("gegen Stundentrend oder Schwung", last["f_htf_long"] if dn > 0 else last["f_htf_short"]),
            ("RSI extrem", last["f_rsi_long"] if dn > 0 else last["f_rsi_short"]),
        ]
        blocked = [n for n, ok in checks if not ok]

    stale = False
    if not demo:
        if (now - d.index[-1]).total_seconds() / 60.0 > 45:
            stale = True
            direction = 0

    news = in_blackout(now, cfg)
    if news:
        direction = 0
        blocked.append("Nachrichtensperre um %s" % news)

    plan = trade_plan(last, price, direction, cfg) if direction != 0 else None
    if direction != 0 and plan is None:
        direction = 0

    side = direction if direction != 0 else (1 if score > 0 else -1)
    preview = trade_plan(last, price, side, cfg) if direction == 0 else None

    th = ya["th"] if ya else thresholds_from_entry(d)
    bigmove = detect_bigmove(d, th, stale)
    lv_above, lv_below = nearest_levels(ya, price)
    reg = float(last["reg"])
    reg_txt = ya["reg_txt"] if ya else regime_text(reg)
    hot_hour = bool(ya) and int(now.hour) in ya["top_hours"]

    text = explain(last, side, direction, plan or preview, score, blocked, bigmove, reg_txt, reg,
                   lv_above, lv_below, hot_hour, cfg)

    ht = float(last["htf_trend"])
    return {
        "symbol": symbol, "now": now, "bar_time": last.name, "live_time": live.name, "price": price,
        "prev_close": float(last["close"]), "day_open": float(d[d.index.date == live.name.date()]["open"].iloc[0]),
        "score": score, "direction": direction, "side": side, "plan": plan, "preview": preview,
        "blocked": blocked, "stale": stale, "text": text, "bigmove": bigmove,
        "trend_txt": regime_text(ht).replace("Seitwärts", "unklar"), "htf": ht, "reg_txt": reg_txt, "reg": reg,
        "atr": float(last["atr"]), "adx": float(last["adx"]), "rsi": float(last["rsi"]),
        "vwap": float(last["vwap"]), "session": bool(last["f_session"]),
        "lv_above": lv_above, "lv_below": lv_below,
        "comps": {COMP_NAMES[c]: float(last["s_" + c]) for c in COMPS},
    }


# =====================================================================
# ALARME
# =====================================================================
def make_wav(kind):
    sr = 22050

    def tone(f, dur, vol=0.5):
        t = np.linspace(0, dur, int(sr * dur), False)
        env = np.clip(np.minimum(t / 0.01, (dur - t) / 0.03), 0, 1)
        return vol * np.sin(2 * np.pi * f * t) * env

    seq = {"long": [(660, .18), (880, .18), (1175, .35)],
           "short": [(1175, .18), (880, .18), (660, .35)],
           "schwung": [(900, .14), (1500, .14)] * 4}[kind]
    pcm = (np.concatenate([tone(f, dur) for f, dur in seq]) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def play_sound(kind):
    data = make_wav(kind)
    try:
        st.audio(data, format="audio/wav", autoplay=True)
    except TypeError:
        b64 = base64.b64encode(data).decode()
        st.markdown('<audio autoplay><source src="data:audio/wav;base64,%s"></audio>' % b64,
                    unsafe_allow_html=True)


def telegram(cfg, text):
    if not (cfg["telegram_token"] and cfg["telegram_chat_id"]) or requests is None:
        return
    try:
        requests.post("https://api.telegram.org/bot%s/sendMessage" % cfg["telegram_token"],
                      data={"chat_id": cfg["telegram_chat_id"], "text": text}, timeout=10)
    except Exception as ex:
        st.toast("Telegram Fehler: %s" % ex)


def log_signal(r, cfg):
    p = r["plan"]
    row = [r["now"].strftime("%d.%m.%Y %H:%M"), "LONG" if r["direction"] > 0 else "SHORT",
           round(p["entry"], 2), round(p["sl"], 2)] + [round(x, 2) for x in p["tps"]] + [p["lots"], round(r["score"])]
    try:
        new = not os.path.exists(cfg["log_file"])
        with open(cfg["log_file"], "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";")
            if new:
                w.writerow(["Zeit", "Richtung", "Einstieg", "Stopp", "Ziel1", "Ziel2", "Ziel3", "Lot", "Score"])
            w.writerow(row)
    except OSError:
        pass
    return row


def handle_alerts(r, cfg):
    """Prüft auf neue Signale und große Schwünge. Gibt die Art des Tons zurück (oder None)."""
    s = st.session_state.setdefault("alert", {"bar": None, "dir": 0, "time": None,
                                              "bm_level": 0, "bm_dir": 0, "bm_time": None})
    st.session_state.setdefault("history", [])
    sound = None
    now = r["now"]

    bm = r["bigmove"]
    if bm["level"] >= cfg["bigmove_min_level"]:
        mins = None if s["bm_time"] is None else (now - s["bm_time"]).total_seconds() / 60.0
        if mins is None or mins >= cfg["bigmove_cooldown_minutes"] or bm["level"] > s["bm_level"] or bm["dir"] != s["bm_dir"]:
            s.update({"bm_level": bm["level"], "bm_dir": bm["dir"], "bm_time": now})
            st.toast("⚡ %s: %s" % (bm["title"], bm["text"]), icon="🚨")
            telegram(cfg, "XAUUSD %s\n%s\nKurs: %s" % (bm["title"], bm["text"], de(r["price"])))
            sound = "schwung"
    elif s["bm_time"] is not None and (now - s["bm_time"]).total_seconds() / 60.0 > cfg["bigmove_cooldown_minutes"]:
        s["bm_level"] = 0

    if r["direction"] != 0:
        mins = None if s["time"] is None else (now - s["time"]).total_seconds() / 60.0
        fresh = r["bar_time"] != s["bar"]
        if fresh and (mins is None or mins >= cfg["cooldown_minutes"] or r["direction"] != s["dir"]):
            p = r["plan"]
            side = "LONG" if r["direction"] > 0 else "SHORT"
            st.toast("%s Signal bei %s" % (side, de(r["price"])), icon="🟢" if r["direction"] > 0 else "🔴")
            telegram(cfg, "XAUUSD %s Signal\nZeit: %s\nEinstieg: %s\nStopp Loss: %s\nZiel 1: %s\nZiel 2: %s\n"
                          "Ziel 3: %s\nLot: %.2f\nScore: %+.0f\n\n%s" % (
                side, now.strftime("%d.%m.%Y %H:%M"), de(p["entry"]), de(p["sl"]), de(p["tps"][0]),
                de(p["tps"][1]), de(p["tps"][2]), p["lots"], r["score"], r["text"]))
            row = log_signal(r, cfg)
            st.session_state["history"].insert(0, dict(zip(
                ["Zeit", "Richtung", "Einstieg", "Stopp", "Ziel 1", "Ziel 2", "Ziel 3", "Lot", "Score"], row)))
            s.update({"bar": r["bar_time"], "dir": r["direction"], "time": now})
            if sound is None:
                sound = "long" if r["direction"] > 0 else "short"
    return sound if cfg["sound"] else None


# =====================================================================
# BACKTEST
# =====================================================================
def run_backtest(d, cfg):
    n = len(d)
    o, h, l, c = (d[x].values for x in ("open", "high", "low", "close"))
    atr, sw_lo, sw_hi = d["atr"].values, d["swing_low"].values, d["swing_high"].values
    longs, shorts = d["long_sig"].values, d["short_sig"].values
    hours, score = d["hour"].values, d["score"].values
    end_hour = cfg["trade_hours_berlin"][1] - 0.25
    rr = cfg["backtest_rr"]
    trades = []
    i = 60
    while i < n - 2:
        if not (longs[i] or shorts[i]):
            i += 1
            continue
        dirn = 1 if longs[i] else -1
        entry = o[i + 1]
        dist = sl_distance(atr[i], sw_lo[i] if dirn > 0 else sw_hi[i], entry, dirn, cfg)
        if dist is None:
            i += 1
            continue
        sl, tp = entry - dirn * dist, entry + dirn * dist * rr
        j, ex, why = i + 1, None, "Zeit"
        while j < n and j - (i + 1) < cfg["max_bars_in_trade"]:
            hit_sl = l[j] <= sl if dirn > 0 else h[j] >= sl
            hit_tp = h[j] >= tp if dirn > 0 else l[j] <= tp
            if hit_sl:
                ex, why = sl, "Stopp"
                break
            if hit_tp:
                ex, why = tp, "Ziel"
                break
            if hours[j] >= end_hour:
                ex, why = c[j], "Handelsende"
                break
            j += 1
        if ex is None:
            j = min(j, n - 1)
            ex = c[j]
        r_mult = dirn * (ex - entry) / dist - cfg["spread_usd"] / dist
        trades.append({"Zeit": d.index[i + 1].strftime("%d.%m.%Y %H:%M"),
                       "Richtung": "LONG" if dirn > 0 else "SHORT", "Einstieg": round(float(entry), 2),
                       "Ausstieg": round(float(ex), 2), "Grund": why, "R": round(float(r_mult), 3),
                       "Score": round(float(score[i]))})
        i = j + 1
    return pd.DataFrame(trades)


# =====================================================================
# OBERFLÄCHE
# =====================================================================
def banner(title, sub, color):
    st.markdown(
        '<div style="background:%s;color:#fff;padding:14px 18px;border-radius:10px;margin:6px 0 10px 0">'
        '<div style="font-size:1.45rem;font-weight:700">%s</div>'
        '<div style="font-size:0.95rem;opacity:0.95;margin-top:2px">%s</div></div>' % (color, title, sub),
        unsafe_allow_html=True)


def sidebar():
    cfg = dict(DEFAULTS)
    with st.sidebar:
        st.header("⚙️ Einstellungen")
        src = st.radio("Datenquelle", ["Twelve Data (live)", "Yahoo (kostenlos)", "MetaTrader 5 (nur Windows)", "Demo (künstliche Daten)"])
        cfg["source"] = "twelve" if src.startswith("Twelve") else ("mt5" if src.startswith("Meta") else ("demo" if src.startswith("Demo") else "yahoo"))
        
        cfg["auto"] = st.toggle("Automatisch aktualisieren", True)
        cfg["refresh"] = st.slider("Intervall in Sekunden", 15, 300, 60, 5)

        st.subheader("Konto und Risiko")
        cfg["account_balance"] = st.number_input("Kontostand (USD)", 100.0, 10_000_000.0, 10000.0, 500.0)
        cfg["risk_percent"] = st.slider("Risiko pro Trade (%)", 0.1, 3.0, 1.0, 0.1)

        st.subheader("Signalqualität")
        cfg["min_score"] = st.slider("Mindest-Score", 40, 80, 55, 1,
                                     help="Höher heißt weniger, aber stärkere Signale.")
        cfg["min_adx"] = st.slider("Mindest-Trendstärke (ADX)", 10, 35, 18, 1)
        cfg["trade_hours_berlin"] = st.slider("Handelszeit (Berlin)", 0, 24, (8, 21))

        st.subheader("Alarme")
        cfg["sound"] = st.toggle("Ton bei Alarm", True,
                                 help="Der Browser spielt Töne erst, nachdem du einmal auf die Seite geklickt hast.")
        lvl = st.selectbox("Schwung-Alarm", ["Groß (stärkste 5 %)", "Nur extrem (stärkste 1 %)"])
        cfg["bigmove_min_level"] = 2 if lvl.startswith("Nur") else 1
        cfg["telegram_token"] = st.text_input("Telegram Bot-Token (optional)", type="password")
        cfg["telegram_chat_id"] = st.text_input("Telegram Chat-ID (optional)")
        news = st.text_area("Wichtige Termine sperren (Berlin)", placeholder="16.12.2026 20:00\n18.12.2026 14:30",
                            help="Ein Termin pro Zeile im Format TT.MM.JJJJ HH:MM, z. B. Fed, CPI, Arbeitsmarktbericht.")
        cfg["news_times"] = [x.strip() for x in news.splitlines() if x.strip()]
    return cfg


def live_chart(d, r):
    x = d.tail(160)
    fig = go.Figure(go.Candlestick(x=x.index, open=x["open"], high=x["high"], low=x["low"], close=x["close"],
                                   name="XAUUSD 15 Min"))
    for col, color in (("ema21", "#f9a825"), ("ema50", "#42a5f5"), ("vwap", "#ab47bc")):
        fig.add_trace(go.Scatter(x=x.index, y=x[col], mode="lines", name=col.upper(),
                                 line=dict(width=1.2, color=color)))
    p = r["plan"] or r["preview"]
    if p:
        fig.add_hline(y=p["entry"], line_dash="dot", line_color="#9e9e9e", annotation_text="Einstieg")
        fig.add_hline(y=p["sl"], line_color="#e53935", annotation_text="Stopp Loss")
        for i, tp in enumerate(p["tps"], 1):
            fig.add_hline(y=tp, line_color="#43a047", annotation_text="Ziel %d" % i)
    for lv in (r["lv_above"], r["lv_below"]):
        if lv:
            fig.add_hline(y=lv["preis"], line_dash="dash", line_color="#ff9800",
                          annotation_text="%s %s" % ("Widerstand" if lv["preis"] > r["price"] else "Unterstützung",
                                                     de(lv["preis"], 0)))
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.06))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def render_live(r, d, cfg):
    age = (r["now"] - r["live_time"]).total_seconds() / 60.0
    st.caption("%s Berlin · Quelle: %s · letzte Kerze vor %d Min" % (
        r["now"].strftime("%d.%m.%Y %H:%M:%S"), r["symbol"], age))
    if r["stale"]:
        st.warning("Die Daten sind nicht aktuell, der Markt ist vermutlich geschlossen (Wochenende oder Pause).")

    bm = r["bigmove"]
    if bm["level"] >= cfg["bigmove_min_level"]:
        banner("🚨 %s" % bm["title"], bm["text"], "#b71c1c" if bm["level"] == 2 else "#e65100")

    if r["direction"] > 0:
        banner("🟢 LONG-SIGNAL (kaufen)", "Score %+.0f von 100" % r["score"], "#1b8a3a")
    elif r["direction"] < 0:
        banner("🔴 SHORT-SIGNAL (verkaufen)", "Score %+.0f von 100" % r["score"], "#c62828")
    else:
        lean = "Long" if r["side"] > 0 else "Short"
        banner("⚪ Kein Signal, abwarten", "Tendenz %s · Score %+.0f (Schwelle %d)" % (lean, r["score"], cfg["min_score"]),
               "#546e7a")

    p = r["plan"] or r["preview"]
    c = st.columns(6)
    chg = r["price"] - r["day_open"]
    c[0].metric("Aktueller Kurs", de(r["price"]), "%s $ heute" % de(chg, 1))
    if p:
        sidename = "Long" if r["side"] > 0 else "Short"
        tag = "" if r["plan"] else " (Vorschau)"
        c[1].metric("Einstieg" + tag, de(p["entry"]), sidename, delta_color="off")
        c[2].metric("Stopp Loss" + tag, de(p["sl"]), "Risiko %s $" % de(p["dist"], 1), delta_color="off")
        for i in range(3):
            c[3 + i].metric("Ziel %d%s" % (i + 1, tag), de(p["tps"][i]), "%.0f zu 1" % cfg["rr_targets"][i],
                            delta_color="off")
        info = "Lotgröße %.2f · Risiko %s $ (%.1f %% vom Konto)" % (p["lots"], de(p["risk_money"], 0), cfg["risk_percent"])
        if r["plan"]:
            info += " · Tipp: Bei Ziel 1 die Hälfte schließen und den Stopp auf den Einstieg ziehen."
        else:
            info += " · Nur Orientierung, solange kein Signal da ist."
        st.caption(info)

    st.markdown("**Warum jetzt interessant?** " + r["text"])

    m = st.columns(5)
    m[0].metric("Trend 1 Std", r["trend_txt"])
    m[1].metric("Tagestrend", r["reg_txt"])
    m[2].metric("ADX / RSI", "%s / %s" % (de(r["adx"], 0), de(r["rsi"], 0)))
    m[3].metric("Schwankung (ATR 15m)", "%s $" % de(r["atr"], 1))
    m[4].metric("Handelszeit", "aktiv" if r["session"] else "nicht aktiv")
    st.progress(int(round((r["score"] + 100) / 2)), text="Score %+.0f  (links Short, rechts Long)" % r["score"])

    show(st.plotly_chart, live_chart(d, r))

    with st.expander("Score im Detail"):
        rows = pd.DataFrame({"Baustein": list(r["comps"].keys()), "Punkte": list(r["comps"].values())})
        show(st.dataframe, rows, hide_index=True)
    with st.expander("Signal-Verlauf dieser Sitzung"):
        hist = st.session_state.get("history", [])
        if hist:
            show(st.dataframe, pd.DataFrame(hist), hide_index=True)
        else:
            st.write("Noch kein Signal seit dem Start der App.")


def live_view(cfg, ya):
    try:
        entry, htf, sym = load_intraday(cfg["source"], cfg["entry_period"], cfg["mt5_symbol"],
                                        cfg["mt5_time_offset_hours"])
        d = analyze(entry, htf, cfg, ya["daily"] if ya else None)
        r = build_report(d, cfg, sym, ya, demo=(cfg["source"] == "demo"))
    except Exception as ex:
        st.error("Daten konnten nicht geladen oder berechnet werden: %s" % ex)
        st.caption("Prüfe die Internetverbindung oder wähle links die Demo-Daten.")
        return
    sound = handle_alerts(r, cfg)
    render_live(r, d, cfg)
    if sound:
        play_sound(sound)


def year_chart(ya, price):
    dd = ya["daily"]
    fig = go.Figure(go.Candlestick(x=dd.index, open=dd["open"], high=dd["high"], low=dd["low"],
                                   close=dd["close"], name="XAUUSD Tag"))
    fig.add_trace(go.Scatter(x=dd.index, y=ya["e50"], mode="lines", name="EMA 50", line=dict(width=1.3, color="#42a5f5")))
    fig.add_trace(go.Scatter(x=dd.index, y=ya["e200"], mode="lines", name="EMA 200", line=dict(width=1.3, color="#f9a825")))
    L = ya["levels"].copy()
    L["abstand"] = (L["preis"] - price).abs()
    for _, lv in L.sort_values("abstand").head(7).iterrows():
        fig.add_hline(y=lv["preis"], line_dash="dot", line_color="#ff9800", opacity=0.7,
                      annotation_text=de(lv["preis"], 0))
    fig.update_layout(height=500, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.06))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def render_year(ya, err):
    st.subheader("Goldmarkt der letzten 12 Monate")
    with st.expander("Marktüberblick aus Berichten (Stand %s)" % MARKET_CONTEXT["stand"], expanded=True):
        for p in MARKET_CONTEXT["punkte"]:
            st.markdown("- " + p)
        st.caption("Zusammengefasst aus Marktberichten, Zahlen sind gerundet und je nach Quelle leicht unterschiedlich.")
    if ya is None:
        st.warning("Die Jahresstatistik konnte nicht berechnet werden: %s" % err)
        return
    k = ya["key"]
    st.caption("Berechnet aus %d Handelstagen (%s), Datenstand %s" % (
        k["days"], ya["sym"], ya["last_bar"].strftime("%d.%m.%Y %H:%M")))

    a = st.columns(4)
    a[0].metric("Jahreshoch", de(k["high"], 0), k["high_day"].strftime("%d.%m.%Y"), delta_color="off")
    a[1].metric("Jahrestief", de(k["low"], 0), k["low_day"].strftime("%d.%m.%Y"), delta_color="off")
    a[2].metric("Abstand zum Hoch", "%s %%" % de(k["from_high_pct"], 1))
    a[3].metric("Seit Jahresbeginn", "%s %%" % de(k["year_pct"], 1))
    b = st.columns(4)
    b[0].metric("Tagestrend", ya["reg_txt"])
    b[1].metric("EMA 50 / 200 (Tag)", "%s / %s" % (de(k["ema50"], 0), de(k["ema200"], 0)))
    b[2].metric("Ø Tagesspanne", "%s $" % de(k["avg_range_usd"], 0), "%s %%" % de(k["avg_range_pct"], 1), delta_color="off")
    ratio = k["atr_now"] / k["atr_avg"] if k["atr_avg"] else float("nan")
    b[3].metric("Schwankung jetzt vs. Jahr", "%s x" % de(ratio, 2),
                "ruhiger" if ratio < 0.9 else ("unruhiger" if ratio > 1.1 else "normal"), delta_color="off")

    show(st.plotly_chart, year_chart(ya, k["price"]))

    st.markdown("#### Wichtige Preiszonen")
    L = ya["levels"].copy()
    L["Art"] = np.where(L["preis"] > k["price"], "Widerstand", "Unterstützung")
    L["Abstand $"] = (L["preis"] - k["price"]).round(0)
    L["Zuletzt"] = L["zuletzt"].dt.strftime("%d.%m.%Y")
    near = L.assign(a=L["Abstand $"].abs()).sort_values("a").head(8).sort_values("preis", ascending=False)
    show(st.dataframe, near[["Art", "preis", "Abstand $", "tests", "Zuletzt", "name"]].rename(
        columns={"preis": "Preis", "tests": "Tests", "name": "Typ"}).round({"Preis": 0}), hide_index=True)
    st.caption("Zonen, an denen der Kurs im letzten Jahr mehrfach gedreht hat. Je mehr Tests, desto wichtiger.")

    st.markdown("#### Muster und ihre Trefferquote")
    pt = ya["patterns"]
    if len(pt):
        show(st.dataframe, pt, hide_index=True)
    st.caption("Zählt nur das letzte Jahr. Trefferquoten nahe 50 % bedeuten: kein verwertbarer Vorteil. "
               "Kleine Stichproben können täuschen.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Aktivste Stunden (Berlin)")
        hs = ya["hour_stats"].rename("Ø Spanne %")
        hs.index = ["%02d Uhr" % h for h in hs.index]
        st.bar_chart(hs)
        st.caption("Stärkste Stunden: %s Uhr." % ", ".join("%02d" % h for h in sorted(ya["top_hours"])))
    with c2:
        st.markdown("#### Wochentage")
        w = ya["wd_stats"].rename(columns={"spanne": "Ø Spanne %", "grün": "Grüne Tage %", "veraend": "Ø Veränderung %"}).round(2)
        show(st.dataframe, w)
        st.markdown("#### Monate")
        show(st.dataframe, ya["months"], hide_index=True)

    th = ya["th"]
    st.markdown("#### Ab wann ist ein Schwung „sehr groß“?")
    t = pd.DataFrame({
        "Zeitraum": ["1 Stunde", "4 Stunden"],
        "Groß (stärkste 5 %)": ["%s %% (ca. %s $)" % (de(th["p95_1"], 2), de(th["p95_1"] / 100 * k["price"], 0)),
                                "%s %% (ca. %s $)" % (de(th["p95_4"], 2), de(th["p95_4"] / 100 * k["price"], 0))],
        "Extrem (stärkste 1 %)": ["%s %% (ca. %s $)" % (de(th["p99_1"], 2), de(th["p99_1"] / 100 * k["price"], 0)),
                                  "%s %% (ca. %s $)" % (de(th["p99_4"], 2), de(th["p99_4"] / 100 * k["price"], 0))],
    })
    show(st.dataframe, t, hide_index=True)

    st.markdown("#### Was der Scanner daraus macht")
    st.markdown(
        "- **Tagestrend** fließt als Baustein in den Score ein: bis 8 Punkte Rückenwind oder Gegenwind. "
        "Aktuell: *%s*.\n"
        "- **Preiszonen** erscheinen in der Begründung und im Chart. Du siehst, ob ein Widerstand oder eine "
        "Unterstützung vor Ziel 1, 2 oder 3 liegt.\n"
        "- **Schwung-Alarm** nutzt die Schwellen oben, nicht einen festen Dollarbetrag. Damit passt er zu jedem Kursniveau.\n"
        "- **Starke Stunden** werden in der Begründung erwähnt, wenn gerade eine davon läuft." % ya["reg_txt"])


def render_backtest(cfg, ya):
    st.subheader("Backtest")
    st.write("Testet die Strategie auf den letzten ca. 59 Tagen (Grenze von Yahoo bei 15-Minuten-Daten). "
             "Ziel %.1f zu 1, Kosten %.2f $ je Unze." % (cfg["backtest_rr"], cfg["spread_usd"]))
    if st.button("Backtest starten"):
        try:
            with st.spinner("Rechne ..."):
                entry, htf, sym = load_intraday(cfg["source"], cfg["backtest_period"], cfg["mt5_symbol"],
                                                cfg["mt5_time_offset_hours"])
                d = analyze(entry, htf, cfg, ya["daily"] if ya else None)
                st.session_state["bt"] = (run_backtest(d, cfg), sym, len(entry))
        except Exception as ex:
            st.error("Backtest fehlgeschlagen: %s" % ex)
    bt = st.session_state.get("bt")
    if not bt:
        return
    t, sym, n = bt
    st.caption("%d Kerzen (%s)" % (n, sym))
    if t.empty:
        st.info("Keine Trades im Zeitraum. Senke testweise den Mindest-Score oder die Mindest-Trendstärke.")
        return
    wins, losses = t[t["R"] > 0]["R"].sum(), -t[t["R"] <= 0]["R"].sum()
    pf = wins / losses if losses > 0 else float("inf")
    cum = t["R"].cumsum()
    eq = (1 + t["R"] * cfg["risk_percent"] / 100.0).cumprod()
    dd_pct = ((eq.cummax() - eq) / eq.cummax()).max() * 100
    k = st.columns(5)
    k[0].metric("Trades", len(t), "%d Long / %d Short" % ((t["Richtung"] == "LONG").sum(), (t["Richtung"] == "SHORT").sum()),
                delta_color="off")
    k[1].metric("Trefferquote", "%s %%" % de((t["R"] > 0).mean() * 100, 1))
    k[2].metric("Ø pro Trade", "%s R" % de(t["R"].mean(), 2))
    k[3].metric("Profitfaktor", de(pf, 2))
    k[4].metric("Max. Drawdown", "%s %%" % de(dd_pct, 1), "%s R" % de((cum.cummax() - cum).max(), 1), delta_color="off")
    st.line_chart(pd.Series(eq.values * 100 - 100, name="Konto in %% bei %.1f %% Risiko" % cfg["risk_percent"]))
    show(st.dataframe, t, hide_index=True)
    st.download_button("Trades als CSV", t.to_csv(sep=";", index=False).encode("utf-8"), "backtest_trades.csv")
    st.caption("Vergangenheit ist keine Garantie. Teste auf einem Demokonto weiter.")


def render_help():
    st.markdown("""
**So liest du die App**
- **Live-Signal:** Grünes Banner heißt LONG, rotes SHORT, graues heißt abwarten. Darunter stehen Kurs, Einstieg,
  Stopp Loss, drei Ziele und die Lotgröße nach deinem Risiko. Bei Ziel 1 die Hälfte schließen und den Stopp auf den Einstieg ziehen.
- **Schwung-Alarm:** Rotes oder oranges Banner, Meldung und Ton, wenn der Kurs sich in 1 oder 4 Stunden
  ungewöhnlich stark bewegt oder eine Riesenkerze erscheint.
- **Jahresanalyse:** Trend, Preiszonen, aktive Stunden, Wochentage und Muster der letzten 12 Monate.

**Alarme aufs Handy**
Der Ton und die Meldungen laufen nur, solange die App im Browser geöffnet ist. Für Nachrichten aufs Handy
erstellst du bei Telegram mit dem @BotFather einen Bot und trägst Token und Chat-ID links ein.

**Wichtige Termine**
Fed-Sitzungen, US-Inflation (CPI) und der Arbeitsmarktbericht lösen bei Gold die größten Schwünge aus. Trage sie links
ein, dann sperrt die App 30 Minuten davor und danach neue Signale.

**Grenzen**
Yahoo liefert Daten mit leichter Verzögerung. Für sekundengenaue Signale nutze MetaTrader 5.
Das ist keine Anlageberatung. Kein Signal ist eine Garantie, Handel mit Hebel kann zum Totalverlust führen.
""")


def main():
    cfg = sidebar()
    st.title(" XAUUSD Signalscanner byJul")

    ya, year_err = None, None
    with st.spinner("Lade die letzten 12 Monate ..."):
        try:
            ya = load_year_analysis(cfg["source"], cfg["mt5_symbol"], cfg["mt5_time_offset_hours"])
        except Exception as ex:
            year_err = ex

    t1, t2, t3, t4 = st.tabs(["🎯 Live-Signal", "📅 Jahresanalyse", "🧪 Backtest", "ℹ️ Hilfe"])
    with t1:
        if year_err:
            st.info("Ohne Jahresdaten läuft der Scanner mit weniger Wissen (kein Tagestrend, keine Preiszonen): %s" % year_err)
        try:
            runner = st.fragment(run_every=cfg["refresh"] if cfg["auto"] else None)(live_view)
            runner(cfg, ya)
        except TypeError:   # ältere Streamlit Version ohne Fragmente
            live_view(cfg, ya)
            st.button("🔄 Aktualisieren")
    with t2:
        render_year(ya, year_err)
    with t3:
        render_backtest(cfg, ya)
    with t4:
        render_help()


main()
