#!/usr/bin/env python3
"""
S&P500 Oversold Scanner
=======================

Port fedele della "Aggregated Line" dell'indicatore Pine Script
"Professional Multi-Indicator Oscillator V6.0.5" (aggLineSmooth), applicato a
tutte le aziende dell'S&P500 su piu' timeframe.

Semantica (identica al Pine):
    aggLineSmooth BASSA  = ipervenduto / possibile minimo  -> "sottovalutata" (tecnicamente)
    aggLineSmooth ALTA   = ipercomprato / possibile massimo

Il punteggio di convenienza mostrato e' definito come:
    convenienza = 100 - aggLineSmooth
cosi' i titoli piu' ipervenduti (aggLine piu' bassa) hanno la convenienza piu' alta.

ATTENZIONE: questo misura una condizione TECNICA di ipervenduto, NON la
sottovalutazione fondamentale (P/E, DCF, ...). Non e' un consiglio finanziario.

Uso:
    python sp500_oversold_scanner.py                 # top 10, TF 1d/1wk/1mo
    python sp500_oversold_scanner.py --top 20
    python sp500_oversold_scanner.py --timeframes 1d 1wk
    python sp500_oversold_scanner.py --limit 30      # solo primi 30 ticker (test rapido)
    python sp500_oversold_scanner.py --csv out.csv
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


class ScanCancelled(Exception):
    """Lanciata quando l'utente interrompe l'analisi."""

# ---------------------------------------------------------------------------
# PARAMETRI (default identici agli input del Pine Script)
# ---------------------------------------------------------------------------
RSI_LENGTH = 14
STOCH_LENGTH = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
BB_LENGTH = 20
BB_MULT = 2.0
MA_FAST_LENGTH = 21
MA_SLOW_LENGTH = 50
ADX_LENGTH = 14
SMOOTHING_LENGTH = 3

Z_WINDOW = 100
Z_CLAMP = 2.5

BUY_ZONE = 25.0
SELL_ZONE = 75.0
NEUTRAL = 50.0

CONTEXT_INFLUENCE = 0.25
ADX_LOW = 18.0
ADX_HIGH = 28.0
USE_HTF = True
USE_SQUEEZE = True

# Barre minime richieste perche' i z-score / medie mobili siano affidabili.
MIN_BARS = Z_WINDOW + MA_SLOW_LENGTH  # 150

# Higher timeframe usato per il bias di contesto, per ciascun timeframe base.
# (regola pandas per il resample verso l'alto)
HTF_RULE = {
    "1h": "1D",
    "60m": "1D",
    "1d": "1W",
    "1wk": "1ME",
    "1mo": "1QE",
}

# Periodo di download per timeframe: abbastanza lungo da coprire MIN_BARS.
PERIOD_FOR = {
    "1h": "2y",   # intraday: yfinance limita la storia
    "60m": "2y",
    "1d": "3y",
    "1wk": "10y",
    "1mo": "max",
}


# ---------------------------------------------------------------------------
# HELPERS (equivalenti alle funzioni ta.* del Pine)
# ---------------------------------------------------------------------------
def clamp(v, lo, hi):
    return np.clip(v, lo, hi)


def ema(s: pd.Series, length: int) -> pd.Series:
    # Pine ta.ema: alpha = 2/(length+1)
    return s.ewm(span=length, adjust=False).mean()


def rma(s: pd.Series, length: int) -> pd.Series:
    # Pine ta.rma (Wilder): alpha = 1/length
    return s.ewm(alpha=1.0 / length, adjust=False).mean()


def sma(s: pd.Series, length: int) -> pd.Series:
    return s.rolling(length).mean()


def stdev(s: pd.Series, length: int) -> pd.Series:
    # Pine ta.stdev usa la deviazione standard di popolazione (ddof=0)
    return s.rolling(length).std(ddof=0)


def highest(s: pd.Series, length: int) -> pd.Series:
    return s.rolling(length).max()


def lowest(s: pd.Series, length: int) -> pd.Series:
    return s.rolling(length).min()


def smoothstep(edge0: float, edge1: float, x: pd.Series) -> pd.Series:
    denom = max(edge1 - edge0, 1e-6)
    t = clamp((x - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def peak_score(x: pd.Series, center: float, radius: float) -> pd.Series:
    return clamp(100.0 - (x - center).abs() / max(radius, 1e-6) * 100.0, 0.0, 100.0)


def z_to_100(x: pd.Series, length: int, clamp_sigma: float, invert: bool) -> pd.Series:
    m = sma(x, length)
    sd = stdev(x, length)
    z = np.where(sd > 0.0, (x - m) / sd.replace(0, np.nan), 0.0)
    z = pd.Series(z, index=x.index).fillna(0.0)
    z = clamp(z, -clamp_sigma, clamp_sigma)
    mapped = 50.0 + 50.0 * z / clamp_sigma
    return (100.0 - mapped) if invert else mapped


# ---------------------------------------------------------------------------
# HIGHER TIMEFRAME TREND (bias di contesto)
# ---------------------------------------------------------------------------
def htf_trend_score(close: pd.Series, rule: str | None) -> pd.Series:
    """Ricrea htfTrendScore: 25 se trend HTF rialzista, 75 se ribassista, 50 neutro."""
    if not USE_HTF or rule is None:
        return pd.Series(50.0, index=close.index)
    htf_close = close.resample(rule).last().dropna()
    if len(htf_close) < MA_SLOW_LENGTH:
        return pd.Series(50.0, index=close.index)
    htf_fast = ema(htf_close, MA_FAST_LENGTH)
    htf_slow = ema(htf_close, MA_SLOW_LENGTH)
    htf_dir = np.sign(htf_fast - htf_slow)  # +1 bull, -1 bear, 0 flat
    # allinea al timeframe base senza guardare al futuro (ultimo valore HTF confermato)
    dir_base = htf_dir.reindex(close.index, method="ffill")
    score = pd.Series(50.0, index=close.index)
    score = score.mask(dir_base > 0, 25.0)
    score = score.mask(dir_base < 0, 75.0)
    return clamp(score, 0.0, 100.0)


# ---------------------------------------------------------------------------
# CALCOLO AGGREGATED LINE per un singolo titolo/timeframe
# ---------------------------------------------------------------------------
def aggregated_line(df: pd.DataFrame, htf_rule: str | None) -> pd.Series | None:
    """Ritorna la serie aggLineSmooth (0-100). None se dati insufficienti."""
    df = df.dropna(subset=["Close"]).copy()
    if len(df) < MIN_BARS:
        return None

    close, high, low = df["Close"], df["High"], df["Low"]
    volume = df.get("Volume", pd.Series(np.nan, index=df.index))

    # --- RAW RSI (identico allo standard TradingView) ---
    change = close.diff()
    up = rma(change.clip(lower=0.0), RSI_LENGTH)
    down = rma((-change).clip(lower=0.0), RSI_LENGTH)
    rsi = np.where(down == 0, 100.0, np.where(up == 0, 0.0, 100.0 - 100.0 / (1.0 + up / down)))
    rsi = pd.Series(rsi, index=close.index)
    rsi_score = clamp(100.0 * (rsi - 25.0) / 50.0, 0.0, 100.0)

    # --- Stocastico ---
    ll = lowest(low, STOCH_LENGTH)
    hh = highest(high, STOCH_LENGTH)
    k_raw = np.where((hh - ll) != 0, 100.0 * (close - ll) / (hh - ll), 0.0)
    k_raw = pd.Series(k_raw, index=close.index)
    k = sma(k_raw, 3)
    stoch_score = clamp(k, 0.0, 100.0)

    # --- MACD histogram z-score ---
    macd_line = ema(close, MACD_FAST) - ema(close, MACD_SLOW)
    macd_signal_line = ema(macd_line, MACD_SIGNAL)
    macd_hist = macd_line - macd_signal_line
    macd_score = clamp(z_to_100(macd_hist, Z_WINDOW, Z_CLAMP, False), 0.0, 100.0)

    # --- Bollinger %B + squeeze ---
    bb_basis = sma(close, BB_LENGTH)
    bb_dev = BB_MULT * stdev(close, BB_LENGTH)
    bb_lower = bb_basis - bb_dev
    bb_upper = bb_basis + bb_dev
    bb_score = np.where(bb_upper != bb_lower,
                        (close - bb_lower) / (bb_upper - bb_lower) * 100.0, 50.0)
    bb_score = clamp(pd.Series(bb_score, index=close.index), 0.0, 100.0)

    bb_width = np.where(bb_basis != 0.0, (bb_upper - bb_lower) / bb_basis, 0.0)
    bb_width = pd.Series(bb_width, index=close.index)
    bw_mean = sma(bb_width, Z_WINDOW)
    bw_sd = stdev(bb_width, Z_WINDOW)
    bw_z = np.where(bw_sd > 0.0, (bb_width - bw_mean) / bw_sd.replace(0, np.nan), 0.0)
    bw_z = pd.Series(bw_z, index=close.index).fillna(0.0)
    is_squeeze = pd.Series(USE_SQUEEZE & (bw_z < -1.0), index=close.index)
    bb_score = bb_score.mask(is_squeeze, 50.0)

    # --- Volume flow ---
    vol = volume.fillna(0.0)
    vol_avg = sma(vol, Z_WINDOW).fillna(0.0)
    volume_usable = bool((vol_avg.iloc[-1] > 0.0) and not np.isnan(volume.iloc[-1]))
    vf = np.where(close > close.shift(1), vol,
                  np.where(close < close.shift(1), -vol, 0.0))
    vf = pd.Series(vf, index=close.index)
    obv_raw = z_to_100(vf, Z_WINDOW, Z_CLAMP, False)
    obv_score = clamp(obv_raw, 0.0, 100.0) if volume_usable else pd.Series(50.0, index=close.index)

    # --- Contesto: EMA spread ---
    ma_fast = ema(close, MA_FAST_LENGTH)
    ma_slow = ema(close, MA_SLOW_LENGTH)
    ema_spread = np.where(ma_slow != 0.0, (ma_fast - ma_slow) / ma_slow * 100.0, 0.0)
    ema_spread = pd.Series(ema_spread, index=close.index)
    es_mean = sma(ema_spread, Z_WINDOW)
    es_sd = stdev(ema_spread, Z_WINDOW)
    es_z = np.where(es_sd > 0.0, (ema_spread - es_mean) / es_sd.replace(0, np.nan), 0.0)
    es_z = clamp(pd.Series(es_z, index=close.index).fillna(0.0), -Z_CLAMP, Z_CLAMP)
    ema_trend_score = clamp(50.0 - 50.0 * es_z / Z_CLAMP, 0.0, 100.0)

    # --- Contesto: ADX / DMI ---
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm_raw = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm_raw = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)
    plus_dm_raw = pd.Series(plus_dm_raw, index=close.index)
    minus_dm_raw = pd.Series(minus_dm_raw, index=close.index)
    prev_close = close.shift(1).fillna(close)
    tr = pd.concat([(high - low),
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    atr_w = rma(tr, ADX_LENGTH)
    plus_dm = rma(plus_dm_raw, ADX_LENGTH)
    minus_dm = rma(minus_dm_raw, ADX_LENGTH)
    plus_di = np.where(atr_w != 0.0, 100.0 * plus_dm / atr_w, 0.0)
    minus_di = np.where(atr_w != 0.0, 100.0 * minus_dm / atr_w, 0.0)
    plus_di = pd.Series(plus_di, index=close.index)
    minus_di = pd.Series(minus_di, index=close.index)
    di_sum = plus_di + minus_di
    dx = np.where(di_sum != 0.0, 100.0 * (plus_di - minus_di).abs() / di_sum, 0.0)
    dx = pd.Series(dx, index=close.index)
    adx = rma(dx, ADX_LENGTH)
    trend_blend = smoothstep(ADX_LOW, ADX_HIGH, adx)
    di_balance = np.where(di_sum != 0.0, (plus_di - minus_di) / di_sum, 0.0)
    di_balance = pd.Series(di_balance, index=close.index)
    adx_trend_score = clamp(50.0 - 50.0 * di_balance * trend_blend, 0.0, 100.0)

    # --- Contesto: HTF ---
    htf_score = htf_trend_score(close, htf_rule)

    # --- Aggregazione core ---
    w_rsi, w_stoch, w_macd, w_bb = 0.30, 0.20, 0.18, 0.22
    w_obv = 0.10 if volume_usable else 0.0
    sum_w = w_rsi + w_stoch + w_macd + w_bb + w_obv
    osc_core = (rsi_score * w_rsi + stoch_score * w_stoch + macd_score * w_macd
                + bb_score * w_bb + obv_score * w_obv) / sum_w

    # --- Aggregazione contesto ---
    ctx_w_ema, ctx_w_adx = 0.40, 0.30
    ctx_w_htf = 0.30 if USE_HTF else 0.0
    ctx_sum = ctx_w_ema + ctx_w_adx + ctx_w_htf
    context_score = (ema_trend_score * ctx_w_ema + adx_trend_score * ctx_w_adx
                     + htf_score * ctx_w_htf) / ctx_sum

    context_bias = (context_score - 50.0) * CONTEXT_INFLUENCE
    agg_raw = osc_core + context_bias
    agg_line = np.where(is_squeeze, 50.0 + (agg_raw - 50.0) * 0.92, agg_raw)
    agg_line = clamp(pd.Series(agg_line, index=close.index), 0.0, 100.0)

    agg_smooth = clamp(ema(agg_line, SMOOTHING_LENGTH), 0.0, 100.0)
    return agg_smooth


# ---------------------------------------------------------------------------
# LISTA TITOLI PER MERCATO
# ---------------------------------------------------------------------------
# Suffissi di borsa noti (Yahoo Finance). Usati per normalizzare i ticker:
# a volte le tabelle Wikipedia elencano un titolo con il suffisso di UN'ALTRA
# borsa (es. ArcelorMittal come "MT.AS" nella pagina del CAC 40), quindi va
# rimosso prima di aggiungere quello corretto.
KNOWN_SUFFIXES = (".L", ".DE", ".PA", ".MC", ".AS", ".MI")


def _normalize_ticker(raw: str, suffix: str, dot_to_dash: bool) -> str:
    """Pulisce un ticker e applica il suffisso di borsa corretto.

    Se la tabella indica gia' un simbolo con un suffisso di borsa noto (es.
    ArcelorMittal come "MT.AS" nella pagina del CAC 40, perche' il suo simbolo
    Yahoo primario e' quello di Amsterdam), lo si tiene invariato. Altrimenti si
    convertono i punti di classe azionaria in trattini e si aggiunge il suffisso
    del mercato (es. "BT.A" -> "BT-A.L")."""
    s = raw.strip()
    # Gia' un simbolo Yahoo completo con suffisso di borsa: non toccarlo.
    for suf in KNOWN_SUFFIXES:
        if s.endswith(suf):
            return s
    # Punti interni (classi azionarie) -> trattino per Yahoo Finance.
    s = s.replace(".", "-")
    if suffix and not s.endswith(suffix):
        s += suffix
    return s


def _fetch_wiki_tickers(url: str, col_candidates: list[str],
                        suffix: str = "", dot_to_dash: bool = True,
                        name_candidates: list[str] | None = None) -> list[tuple[str, str]]:
    """Helper generico: scarica una pagina Wikipedia e cerca ticker + nome azienda.

    Ritorna una lista di tuple (ticker, nome). Il nome e' "" se non trovato.
    """
    name_candidates = name_candidates or ["security", "company", "name"]
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=30).read().decode()
    tables = pd.read_html(io.StringIO(html))
    for tbl in tables:
        cols_lower = [str(c).lower() for c in tbl.columns]
        tidx = None
        for cand in col_candidates:
            tidx = next((i for i, c in enumerate(cols_lower) if cand in c), None)
            if tidx is not None:
                break
        if tidx is None:
            continue
        nidx = None
        for cand in name_candidates:
            nidx = next((i for i, c in enumerate(cols_lower) if cand in c), None)
            if nidx is not None:
                break

        tcol = tbl[tbl.columns[tidx]].astype(str).tolist()
        ncol = tbl[tbl.columns[nidx]].astype(str).tolist() if nidx is not None else [""] * len(tcol)
        result = []
        for raw_t, raw_n in zip(tcol, ncol):
            if not raw_t.strip() or raw_t.strip().lower() == "nan":
                continue
            s = _normalize_ticker(raw_t, suffix, dot_to_dash)
            name = raw_n.strip()
            if name.lower() == "nan":
                name = ""
            result.append((s, name))
        if result:
            return result
    raise ValueError(f"Colonna ticker ({col_candidates}) non trovata in {url}")


def sp500_tickers() -> list[tuple[str, str]]:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=30).read().decode()
    tables = pd.read_html(io.StringIO(html))
    df = tables[0]
    syms = df["Symbol"].astype(str).tolist()
    names = df["Security"].astype(str).tolist() if "Security" in df else [""] * len(syms)
    return [(s.replace(".", "-").strip(), n.strip()) for s, n in zip(syms, names)]


def nasdaq100_tickers() -> list[tuple[str, str]]:
    url = "https://www.slickcharts.com/nasdaq100"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    })
    html = urllib.request.urlopen(req, timeout=30).read().decode()
    tables = pd.read_html(io.StringIO(html))
    for tbl in tables:
        cols = [str(c) for c in tbl.columns]
        if "Symbol" in cols:
            name_col = next((c for c in cols if "Company" in c or "Name" in c), None)
            result = []
            for _, r in tbl.iterrows():
                sym = str(r["Symbol"]).strip().replace(".", "-")
                if not sym or sym.lower() == "nan" or not sym[0].isalpha():
                    continue
                name = str(r[name_col]).strip() if name_col else ""
                if name.lower() == "nan":
                    name = ""
                result.append((sym, name))
            if result:
                return result
    raise ValueError(f"Tabella componenti non trovata in {url}")


def djia_tickers() -> list[tuple[str, str]]:
    # La tabella componenti su Wikipedia non e' piu' parsabile da pd.read_html,
    # e il DJIA ha solo 30 titoli che cambiano molto di rado: elenco statico.
    # (aggiornare qui in caso di modifiche all'indice)
    return [
        ("MMM", "3M"), ("AXP", "American Express"), ("AMGN", "Amgen"),
        ("AMZN", "Amazon"), ("AAPL", "Apple"), ("BA", "Boeing"),
        ("CAT", "Caterpillar"), ("CVX", "Chevron"), ("CSCO", "Cisco"),
        ("KO", "Coca-Cola"), ("DIS", "Disney"), ("GS", "Goldman Sachs"),
        ("HD", "Home Depot"), ("HON", "Honeywell"), ("IBM", "IBM"),
        ("JNJ", "Johnson & Johnson"), ("JPM", "JPMorgan Chase"),
        ("MCD", "McDonald's"), ("MRK", "Merck"), ("MSFT", "Microsoft"),
        ("NKE", "Nike"), ("NVDA", "Nvidia"), ("PG", "Procter & Gamble"),
        ("CRM", "Salesforce"), ("SHW", "Sherwin-Williams"),
        ("TRV", "Travelers"), ("UNH", "UnitedHealth Group"),
        ("VZ", "Verizon"), ("V", "Visa"), ("WMT", "Walmart"),
    ]


def ftse100_tickers() -> list[str]:
    return _fetch_wiki_tickers(
        "https://en.wikipedia.org/wiki/FTSE_100_Index",
        ["epic", "ticker", "symbol"],
        suffix=".L",
        dot_to_dash=False,
    )


def dax40_tickers() -> list[str]:
    return _fetch_wiki_tickers(
        "https://en.wikipedia.org/wiki/DAX",
        ["ticker", "symbol"],
        suffix=".DE",
        dot_to_dash=False,
    )


def cac40_tickers() -> list[str]:
    return _fetch_wiki_tickers(
        "https://en.wikipedia.org/wiki/CAC_40",
        ["ticker", "symbol"],
        suffix=".PA",
        dot_to_dash=False,
    )


def ibex35_tickers() -> list[str]:
    return _fetch_wiki_tickers(
        "https://en.wikipedia.org/wiki/IBEX_35",
        ["ticker", "symbol"],
        suffix=".MC",
        dot_to_dash=False,
    )


def aex_tickers() -> list[str]:
    return _fetch_wiki_tickers(
        "https://en.wikipedia.org/wiki/AEX_index",
        ["ticker", "symbol"],
        suffix=".AS",
        dot_to_dash=False,
    )


def ftse_mib_tickers() -> list[str]:
    return _fetch_wiki_tickers(
        "https://en.wikipedia.org/wiki/FTSE_MIB",
        ["ticker", "symbol"],
        suffix=".MI",
        dot_to_dash=False,
    )


MARKETS: dict[str, dict] = {
    "sp500":     {"label": "S&P 500",     "fn": sp500_tickers,    "region": "US"},
    "nasdaq100": {"label": "NASDAQ-100",  "fn": nasdaq100_tickers, "region": "US"},
    "djia":      {"label": "Dow Jones 30","fn": djia_tickers,      "region": "US"},
    "ftse_mib":  {"label": "FTSE MIB",    "fn": ftse_mib_tickers,  "region": "IT"},
    "ftse100":   {"label": "FTSE 100",    "fn": ftse100_tickers,   "region": "UK"},
    "dax40":     {"label": "DAX 40",      "fn": dax40_tickers,     "region": "DE"},
    "cac40":     {"label": "CAC 40",      "fn": cac40_tickers,     "region": "FR"},
    "ibex35":    {"label": "IBEX 35",     "fn": ibex35_tickers,    "region": "ES"},
    "aex":       {"label": "AEX",         "fn": aex_tickers,       "region": "NL"},
}


# Token societari/generici da ignorare quando si confrontano i nomi delle
# aziende per riconoscere lo stesso titolo quotato su borse diverse.
_CORP_TOKENS = {
    "nv", "sa", "plc", "inc", "incorporated", "corp", "corporation", "co",
    "company", "ltd", "limited", "ag", "se", "spa", "srl", "group", "groupe",
    "holding", "holdings", "the", "class", "a", "b", "c",
}


def _normalize_company_name(name: str) -> str:
    """Nome canonico per confrontare la stessa azienda su borse diverse.

    Es. "Ferrovial" e "Ferrovial N.V." -> "ferrovial". Ritorna "" se il nome
    e' vuoto (in tal caso si ricade sulla deduplica per solo ticker)."""
    import re
    # Rimuove prima i punti senza spazi ("N.V." -> "NV") poi separa il resto.
    n = re.sub(r"[^a-z0-9 ]", " ", name.lower().replace(".", ""))
    tokens = [t for t in n.split() if t and t not in _CORP_TOKENS]
    return " ".join(tokens)


def get_tickers_for_markets(markets: list[str]) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Ritorna (lista_ticker_deduplicata, ticker->market_key, ticker->nome_azienda).

    Deduplica se il ticker e' identico OPPURE se il nome azienda e' equivalente:
    - ticker uguale (es. AAPL in S&P 500 e NASDAQ-100) = stessa security;
    - nome uguale con ticker diversi (es. Ferrovial FER.MC vs FER) = stessa
      azienda quotata su borse diverse.
    I due criteri vengono uniti (union-find) cosi' anche lo stesso ticker con
    nomi leggermente diversi tra listini (es. "Honeywell" vs "Honeywell
    International") finisce in un unico gruppo.

    Fra le quotazioni di una stessa azienda si sceglie la BORSA DI ORIGINE: si
    preferisce la quotazione locale (region != "US") rispetto a quella USA. A
    parita' vince l'ordine di selezione dei mercati. Le etichette di tutte le
    borse in cui l'azienda compare vengono accodate."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Passata 1: raccogli le quotazioni e collega ticker <-> nome.
    listings: list[tuple[int, str, str, str]] = []
    idx = 0
    for mkey in markets:
        if mkey not in MARKETS:
            warnings.warn(f"Mercato sconosciuto: {mkey}")
            continue
        try:
            mlist = MARKETS[mkey]["fn"]()
        except Exception as exc:
            warnings.warn(f"Impossibile ottenere ticker per {mkey}: {exc}")
            continue
        for t, name in mlist:
            tkey = "t:" + t
            find(tkey)  # registra il nodo ticker
            norm = _normalize_company_name(name)
            if norm:
                union(tkey, "n:" + norm)
            listings.append((idx, t, name, mkey))
            idx += 1

    # Passata 2: raggruppa per componente connessa (root della union-find).
    groups: dict[str, dict] = {}
    for i, t, name, mkey in listings:
        root = find("t:" + t)
        g = groups.get(root)
        if g is None:
            g = groups[root] = {"order": i, "listings": []}
        g["listings"].append((t, name, mkey))

    # Passata 3: scegli la quotazione della borsa di origine per ogni azienda.
    tickers: list[str] = []
    ticker_market: dict[str, str] = {}
    ticker_name: dict[str, str] = {}
    for _, g in sorted(groups.items(), key=lambda kv: kv[1]["order"]):
        gl = g["listings"]
        # Preferisci le borse non-US (locali/origine), poi l'ordine di apparizione.
        def home_rank(k):
            _, _, mk = gl[k]
            return (0 if MARKETS[mk]["region"] != "US" else 1, k)
        canonical = min(range(len(gl)), key=home_rank)
        ct, cname, _ = gl[canonical]
        # Etichette dei mercati, deduplicate, in ordine di apparizione.
        seen_mk: list[str] = []
        for _, _, mk in gl:
            if mk not in seen_mk:
                seen_mk.append(mk)
        tickers.append(ct)
        ticker_name[ct] = cname
        ticker_market[ct] = ", ".join(MARKETS[m]["label"] for m in seen_mk)
    return tickers, ticker_market, ticker_name


# ---------------------------------------------------------------------------
# SCAN (usato sia dalla CLI sia dalla web UI)
# ---------------------------------------------------------------------------
def run_scan(timeframes=None, weights=None, limit=0, progress_cb=None, markets=None,
             cancel_event=None):
    """Esegue la scansione sui mercati selezionati e ritorna un DataFrame ordinato.

    progress_cb(percent:int, message:str) viene chiamato per aggiornare l'avanzamento 0-100.
    markets: lista di chiavi MARKETS (default ["sp500"])
    cancel_event: threading.Event; se impostato, lancia ScanCancelled quando settato.
    """
    import yfinance as yf

    def check_cancel():
        if cancel_event and cancel_event.is_set():
            raise ScanCancelled()

    tfs = list(timeframes) if timeframes else ["1d", "1wk", "1mo"]
    if weights is None:
        weights = {tf: 1.0 for tf in tfs}
    mkeys = list(markets) if markets else ["sp500"]

    def report(pct, msg):
        if progress_cb:
            progress_cb(int(max(0, min(100, pct))), msg)

    market_labels = ", ".join(MARKETS[m]["label"] for m in mkeys if m in MARKETS)
    report(2, f"Recupero lista titoli ({market_labels}) ...")
    tickers, ticker_market, ticker_name = get_tickers_for_markets(mkeys)
    if limit and limit > 0:
        tickers = tickers[:limit]
    n = len(tickers)
    report(5, f"{n} titoli. Timeframe: {', '.join(tfs)}")

    agg: dict[str, dict[str, float]] = {t: {} for t in tickers}

    # Batch size: intraday intervals sono più fragili in download bulk.
    BATCH_SIZE = {"1h": 50, "60m": 50}

    # 5% -> 97% suddiviso equamente tra i timeframe.
    span = (97 - 5) / max(len(tfs), 1)
    for i, tf in enumerate(tfs):
        check_cancel()
        base = 5 + i * span
        period = PERIOD_FOR.get(tf, "3y")
        report(base, f"Download dati timeframe {tf} (period={period}) ...")

        batch_size = max(BATCH_SIZE.get(tf, len(tickers)), 1)
        batches = [tickers[s:s + batch_size] for s in range(0, len(tickers), batch_size)]
        raw_frames: dict[str, pd.DataFrame] = {}

        for batch in batches:
            check_cancel()
            try:
                data = yf.download(batch, period=period, interval=tf, group_by="ticker",
                                   auto_adjust=True, threads=True, progress=False)
            except Exception as exc:
                warnings.warn(f"Download fallito per batch {tf}: {exc}")
                continue

            if data is None or data.empty:
                warnings.warn(f"Download {tf} ha restituito DataFrame vuoto per batch {batch[:3]}...")
                continue

            for t in batch:
                try:
                    if isinstance(data.columns, pd.MultiIndex):
                        # Gestisce sia (Price, Ticker) sia (Ticker, Price)
                        lvl0 = data.columns.get_level_values(0).unique().tolist()
                        lvl1 = data.columns.get_level_values(1).unique().tolist()
                        if t in lvl1:
                            # struttura (Price, Ticker): swap per ottenere (Ticker, Price)
                            raw_frames[t] = data.xs(t, axis=1, level=1)
                        elif t in lvl0:
                            raw_frames[t] = data[t]
                        # else: ticker non presente nel batch result
                    else:
                        # Un solo ticker restituito come DataFrame piatto
                        if len(batch) == 1:
                            raw_frames[batch[0]] = data
                except Exception:
                    pass

        htf_rule = HTF_RULE.get(tf)
        compute_base = base + span * 0.35
        compute_span = span * 0.65
        ok = 0
        for j, t in enumerate(tickers):
            if j % 50 == 0:
                check_cancel()
            df = raw_frames.get(t)
            if df is not None:
                df = df.dropna(how="all")
                if not df.empty and "Close" in df.columns:
                    series = aggregated_line(df, htf_rule)
                    if series is not None and not series.dropna().empty:
                        agg[t][tf] = float(series.dropna().iloc[-1])
                        ok += 1
            if n and (j % 25 == 0 or j == n - 1):
                report(compute_base + compute_span * (j + 1) / n,
                       f"Calcolo {tf}: {j + 1}/{n} titoli")
        report(compute_base + compute_span, f"Timeframe {tf}: calcolati {ok}/{n} titoli")

    report(98, "Combinazione timeframe e ordinamento ...")
    rows = []
    for t in tickers:
        vals = agg[t]
        if not vals:
            continue
        num = sum(vals[tf] * weights[tf] for tf in vals)
        den = sum(weights[tf] for tf in vals)
        combined = num / den
        row = {"Ticker": t,
               "Nome": ticker_name.get(t, ""),
               "Mercato": ticker_market.get(t, ""),
               "AggLine_combined": round(combined, 2),
               "Convenienza": round(100.0 - combined, 2),
               "TF_usati": ",".join(vals.keys())}
        for tf in tfs:
            row[f"agg_{tf}"] = round(vals[tf], 2) if tf in vals else None
        rows.append(row)

    if not rows:
        report(100, "Nessun titolo calcolato (dati insufficienti).")
        return pd.DataFrame(columns=["Ticker", "AggLine_combined", "Convenienza", "TF_usati"])

    result = pd.DataFrame(rows).sort_values("AggLine_combined", ascending=True).reset_index(drop=True)
    result.insert(0, "Rank", range(1, len(result) + 1))
    report(100, f"Completato: {len(result)} titoli in classifica.")
    return result


# ---------------------------------------------------------------------------
# MAIN (CLI)
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Scanner ipervenduto S&P500 (Aggregated Line del Pine)")
    ap.add_argument("--timeframes", nargs="+", default=["1d", "1wk", "1mo"],
                    help="Timeframe yfinance (es. 1d 1wk 1mo 1h). Default: 1d 1wk 1mo")
    ap.add_argument("--top", type=int, default=10, help="Numero di titoli da mostrare (default 10)")
    ap.add_argument("--limit", type=int, default=0, help="Analizza solo i primi N ticker (test rapido)")
    ap.add_argument("--csv", type=str, default="", help="Salva la classifica completa in CSV")
    ap.add_argument("--weights", nargs="+", type=float, default=None,
                    help="Pesi per combinare i timeframe (stessa lunghezza di --timeframes)")
    args = ap.parse_args()

    tfs = args.timeframes
    if args.weights:
        if len(args.weights) != len(tfs):
            print("ERRORE: --weights deve avere la stessa lunghezza di --timeframes", file=sys.stderr)
            return 2
        weights = dict(zip(tfs, args.weights))
    else:
        weights = {tf: 1.0 for tf in tfs}

    def cli_progress(pct, msg):
        print(f"[{pct:3d}%] {msg}", file=sys.stderr)

    try:
        result = run_scan(tfs, weights, args.limit, progress_cb=cli_progress)
    except Exception as e:
        print(f"ERRORE: {e!r}", file=sys.stderr)
        return 1

    if result.empty:
        return 1

    if args.csv:
        result.to_csv(args.csv, index=False)
        print(f"\nClassifica completa salvata in {args.csv}", file=sys.stderr)

    top = result.head(args.top)
    print(f"\n{'='*70}")
    print(f"TOP {args.top} S&P500 PIU' IPERVENDUTE (dalla piu' conveniente alla meno)")
    print(f"Metrica: Aggregated Line del 'Professional Multi-Indicator Oscillator'")
    print(f"Piu' bassa la AggLine = piu' ipervenduto. Non e' un consiglio finanziario.")
    print(f"{'='*70}")
    cols = ["Rank", "Ticker", "AggLine_combined", "Convenienza", "TF_usati"] + \
           [f"agg_{tf}" for tf in tfs]
    with pd.option_context("display.max_columns", None, "display.width", 120):
        print(top[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
