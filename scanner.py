#!/usr/bin/env python3
"""
Scanner "Trend & RSI Navigator"
===============================

Porta la logica di selezione del Pine Script della cartella `pineOscillator`
("Trend & RSI Navigator", file "Professional Multi-Indicator Oscillator.pine")
e la applica a tutte le azioni dei mercati gestiti, su piu' timeframe.

Il modello e' un sistema **solo long** sul trend (porting fedele di
`pineOscillator/research/reference.py`, verificato a parita' col Pine):

    trend   = SMA(close, 200)                 (giornaliero; scalato su 1W/1M)
    BUY      = il prezzo rientra sopra trend+4% (reclaim) OPPURE rompe il
               massimo delle ultime 55 barre restando sopra il trend (breakout)
    SELL     = il prezzo perde trend-4%
    Esecuzione = Tempo reale (ordine stop): i livelli BUY/SELL sono fissati alla
               chiusura precedente e scattano al tocco di high/low.

A ogni titolo, all'ultima barra, il modello assegna uno **stato**:
    - BUY appena scattato / appena entrata in posizione (ENTRATA);
    - in AVVICINAMENTO al livello BUY (flat, sotto al trigger);
    - gia' LONG da tempo;
    - LONTANO dal BUY, oppure appena USCITO.

La classifica ordina per **Score** (0-100): piu' alto = piu' vicino/migliore
come ingresso in area BUY ora. Lo Score combina la vicinanza al trigger BUY con
un bonus di qualita' (conferma sui timeframe superiori gia' LONG + marcatore
MINIMO recente, che nei test del Pine ha mostrato extra-rendimento a 20 barre).

ATTENZIONE: condizione TECNICA di trend, NON una valutazione fondamentale.
Non e' un consiglio finanziario.

Uso CLI:
    python scanner.py                      # top 15, TF 1d/1wk/1mo
    python scanner.py --top 25 --timeframes 1d 1wk
    python scanner.py --limit 30           # solo primi 30 ticker (test rapido)
    python scanner.py --csv out.csv
"""

from __future__ import annotations

import argparse
import io
import math
import sys
import urllib.request
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


class ScanCancelled(Exception):
    """Lanciata quando l'utente interrompe l'analisi."""


# ---------------------------------------------------------------------------
# PARAMETRI DEL MODELLO (identici al Pine / a research/reference.py)
# ---------------------------------------------------------------------------
# Profilo per classe di asset. I mercati gestiti sono azioni -> "stock".
PROFILE = {
    "stock":  dict(tl=200, bn=55, slope=0,  band=0.04, bx=0.04, brk=True,  stop=None),
    "etf":    dict(tl=200, bn=55, slope=0,  band=0.04, bx=0.04, brk=False, stop=None),
    "crypto": dict(tl=100, bn=55, slope=20, band=0.04, bx=0.0,  brk=True,  stop=3.0),
}
ASSET_KIND = "stock"  # tutti i mercati gestiti sono singole azioni

RSI_LENGTH = 14

# Soglie di classificazione / punteggio.
WATCH_CAP = 10.0          # % massima dal livello BUY per essere "in avvicinamento"
FRESH_BARS = {"1d": 5, "1wk": 3, "1mo": 2}  # barre entro cui una posizione e' "appena entrata"
MIN_RECENT_BARS = 10      # barre entro cui un marcatore MINIMO conta come "recente"

# Giorni di calendario "medi" rappresentati da una barra, per lo scaling del
# profilo sui timeframe superiori (come timeframe.in_seconds() del Pine).
MONTH_DAYS = 2628003 / 86400.0  # timeframe.in_seconds("1M") / 86400
BAR_DAYS = {"1d": 1.0, "1wk": 5.0, "1mo": MONTH_DAYS * 5.0 / 7.0}

# Periodo di download per timeframe: abbastanza lungo da coprire il trend a 200.
PERIOD_FOR = {
    "1d": "3y",
    "1wk": "10y",
    "1mo": "max",
}

# Timeframe gestiti (testati e verificati a parita' col Pine: 1D, 1W, 1M).
# Ordine dal piu' granulare al piu' ampio: il primo presente guida la classifica.
TF_ORDER = ["1d", "1wk", "1mo"]
TF_LABEL = {"1d": "1D", "1wk": "1W", "1mo": "1M"}


# ---------------------------------------------------------------------------
# INDICATORI equivalenti al Pine (base per il modello)
# ---------------------------------------------------------------------------
# Nota: i segnali BUY/SELL dipendono solo da SMA (trend) e dal massimo mobile
# (breakout), entrambi esatti. ATR/RSI/EMA servono al gate "ready" e ai pannelli
# informativi, quindi l'uso di EWM vettoriale per RMA/EMA non sposta i segnali.
def _sma(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n).mean().to_numpy()


def _rma(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()


def _highest(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n).max().to_numpy()


def _lowest(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n).min().to_numpy()


def _rsi(close: np.ndarray, n: int = 14) -> np.ndarray:
    ch = np.diff(close, prepend=np.nan)
    up = _rma(np.maximum(ch, 0.0), n)
    dn = _rma(np.maximum(-ch, 0.0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100.0 - 100.0 / (1.0 + up / dn)
    r = np.where(dn == 0, 100.0, np.where(up == 0, 0.0, r))
    return r


def _atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    pc = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    tr[0] = h[0] - l[0]
    return _rma(tr, n)


def _bars_since_true(x: np.ndarray) -> np.ndarray:
    out = np.full(len(x), 10**9)
    last = -10**9
    for i, v in enumerate(x):
        if v:
            last = i
        out[i] = i - last if last > -10**9 else 10**9
    return out


def _pine_round(x: float) -> int:
    return int(math.floor(x + 0.5))


def _scaled_profile(kind: str, bar_days: float = 1.0) -> dict:
    """Scaling dei parametri sul timeframe (grafici 1D e oltre), come nel Pine."""
    p = dict(PROFILE[kind])
    if bar_days > 1:
        p["tl"] = max(6, _pine_round(p["tl"] / bar_days))
        p["bn"] = max(4, _pine_round(p["bn"] / bar_days))
        if p["slope"]:
            p["slope"] = max(2, _pine_round(p["slope"] / bar_days))
        if p["stop"]:
            p["stop"] = p["stop"] / math.sqrt(bar_days)
    return p


# ---------------------------------------------------------------------------
# MINIMO / MASSIMO (RSI estremo + divergenza + barra di inversione)
# ---------------------------------------------------------------------------
def _bottom_signals(o, h, l, c) -> np.ndarray:
    """Ritorna l'array booleano dei marcatori MINIMO (porting di reference.extremes)."""
    n = len(c)
    r = _rsi(c, 14)
    P = 3
    lo7 = _lowest(l, 2 * P + 1)
    dbull = np.zeros(n, bool)
    ll = lr = lb = None
    for i in range(2 * P, n):
        j = i - P
        if l[j] == lo7[i] and not np.isnan(r[j]):
            if lb is not None and j - lb <= 60 and l[j] < ll and r[j] > lr + 2:
                dbull[i] = True
            ll, lr, lb = l[j], r[j], j
    ph = np.concatenate([[np.nan], h[:-1]])
    bot = (_bars_since_true(r < 30) <= 5) & (_bars_since_true(dbull) <= 10) & (c > ph) & (c > o)
    out = np.zeros(n, bool)
    last = -10**9
    for i in np.where(bot)[0]:
        if i - last >= 10:
            out[i] = True
            last = i
    return out


# ---------------------------------------------------------------------------
# MODELLO TREND: stato all'ultima barra per un titolo/timeframe
# ---------------------------------------------------------------------------
def trend_snapshot(df: pd.DataFrame, bar_days: float = 1.0) -> dict | None:
    """Esegue il modello solo-long (modalita' Tempo reale/tocco) e ritorna lo
    stato all'ultima barra, con i livelli d'ordine per la barra successiva.

    None se i dati sono insufficienti per il trend a `tl` barre.
    """
    df = df.dropna(subset=["Close"]).copy()
    cols = {k: df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close") if k in df}
    if "Close" not in cols:
        return None
    o = cols.get("Open", cols["Close"])
    h = cols.get("High", cols["Close"])
    l = cols.get("Low", cols["Close"])
    c = cols["Close"]
    n = len(c)

    p = _scaled_profile(ASSET_KIND, bar_days)
    tl, bn, bx = p["tl"], p["bn"], p["bx"]
    warm = max(tl, bn, 20)
    if n < warm + 2:
        return None

    trend = _sma(c, tl)
    a = _atr(h, l, c, 14)
    chan = _highest(h, bn)
    band = trend * (1.0 + p["band"])
    brk = p["brk"]

    holding = False
    stop = np.nan
    hc = np.nan
    buy_l = np.nan
    sell_l = np.nan
    entry_price = np.nan
    entry_i = -1
    last_buy_i = -1
    last_sell_i = -1

    for i in range(n):
        ready = i >= warm and not np.isnan(a[i]) and not np.isnan(trend[i])
        if ready:
            if holding:
                hit = (not np.isnan(sell_l)) and l[i] <= sell_l
                if hit:
                    holding = False
                    stop = np.nan
                    last_sell_i = i
                else:
                    hc = max(hc, c[i]) if not np.isnan(hc) else c[i]
                    if p["stop"]:
                        stop = max(stop, hc - p["stop"] * a[i]) if not np.isnan(stop) else hc - p["stop"] * a[i]
            else:
                hit = (not np.isnan(buy_l)) and h[i] >= buy_l
                if hit:
                    holding = True
                    hc = c[i]
                    entry_price = max(o[i], buy_l)
                    entry_i = i
                    last_buy_i = i
                    stop = c[i] - p["stop"] * a[i] if p["stop"] else np.nan
        # Livelli d'ordine per la barra successiva, fissati a questa chiusura.
        buy_l = np.nan
        sell_l = np.nan
        if ready:
            if holding:
                sell_l = trend[i] * (1.0 - bx)
                if not np.isnan(stop):
                    sell_l = max(sell_l, stop)
            else:
                rec = band[i] if c[i] <= band[i] else np.nan
                brk_l = max(chan[i], trend[i]) if brk else np.nan
                if np.isnan(brk_l) or (not np.isnan(rec) and rec <= brk_l):
                    buy_l = rec
                else:
                    buy_l = brk_l

    rsi = _rsi(c, 14)
    bot = _bottom_signals(o, h, l, c)
    bot_idx = np.where(bot)[0]
    min_recent = int((n - 1) - bot_idx[-1]) if len(bot_idx) else None

    return {
        "close": float(c[-1]),
        "trend": float(trend[-1]) if not np.isnan(trend[-1]) else None,
        "in_pos": bool(holding),
        "buy_level": float(buy_l) if not np.isnan(buy_l) else None,
        "sell_level": float(sell_l) if not np.isnan(sell_l) else None,
        "entry_price": float(entry_price) if holding and not np.isnan(entry_price) else None,
        "bars_held": int((n - 1) - entry_i) if holding and entry_i >= 0 else None,
        "bars_since_buy": int((n - 1) - last_buy_i) if last_buy_i >= 0 else None,
        "fresh_buy": bool(last_buy_i == n - 1),
        "fresh_sell": bool(last_sell_i == n - 1),
        "rsi": float(rsi[-1]) if not np.isnan(rsi[-1]) else None,
        "min_recent": min_recent,
        "n_bars": n,
    }


# ---------------------------------------------------------------------------
# CLASSIFICAZIONE + PUNTEGGIO (logica "Vicinanza + qualita'")
# ---------------------------------------------------------------------------
def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _classify(snap: dict, tf: str):
    """Ritorna (stato_leggibile, dist_buy_pct|None, guadagno_pct|None, trend_pct|None)."""
    close = snap["close"]
    trend = snap["trend"]
    trend_pct = (close - trend) / trend * 100.0 if trend else None

    if snap["in_pos"]:
        ext = None
        if snap["entry_price"]:
            ext = (close - snap["entry_price"]) / snap["entry_price"] * 100.0
        bsb = snap["bars_since_buy"]
        if snap["fresh_buy"]:
            stato = "BUY ora"
        elif bsb is not None and bsb <= FRESH_BARS.get(tf, 5):
            stato = f"Entrata {bsb}b fa"
        else:
            held = snap["bars_held"]
            stato = f"LONG {held}b" if held is not None else "LONG"
        return stato, None, ext, trend_pct

    # Flat
    bl = snap["buy_level"]
    dist = (bl - close) / close * 100.0 if bl else None
    if dist is not None and dist <= WATCH_CAP:
        stato = "Avvicinamento"
    elif snap["fresh_sell"]:
        stato = "Uscito"
    else:
        stato = "Lontano"
    return stato, dist, None, trend_pct


def _base_score(stato: str, dist, ext, bsb) -> float:
    """Punteggio base di vicinanza al BUY (0-100), senza bonus di qualita'.

    Trattiamo 'BUY ora' ed 'Entrata' come lo stesso stato (posizione appena
    aperta): piu' recente l'ingresso (bsb basso) e meno estesa sopra il prezzo
    d'ingresso = punteggio piu' alto. Cosi' il valore non satura e l'ordine
    interno resta informativo."""
    if stato == "BUY ora" or stato.startswith("Entrata"):
        return _clamp(92.0 - 1.6 * max(ext or 0.0, 0.0) - 2.5 * (bsb or 0), 58.0, 98.0)
    if stato == "Avvicinamento":
        return _clamp(86.0 * (1.0 - (dist or 0.0) / WATCH_CAP), 0.0, 86.0)
    if stato.startswith("LONG"):
        return _clamp(50.0 - 0.4 * max(ext or 0.0, 0.0), 8.0, 50.0)
    if stato == "Lontano":
        return _clamp(20.0 - ((dist or WATCH_CAP) - WATCH_CAP) * 0.8, 0.0, 20.0)
    return 3.0  # Uscito / altro


def _quality_bonus(snaps: dict, primary: str, used_tfs: list[str]) -> float:
    """Bonus di qualita' (max 12): conferma sui timeframe superiori gia' LONG +
    marcatore MINIMO recente sul timeframe primario."""
    bonus = 0.0
    higher = [t for t in TF_ORDER if t in used_tfs and TF_ORDER.index(t) > TF_ORDER.index(primary)]
    weight = {0: 5.0, 1: 4.0}
    for rank, tf in enumerate(higher):
        s = snaps.get(tf)
        if s and s["in_pos"]:
            bonus += weight.get(rank, 3.0)
    ps = snaps.get(primary)
    if ps and ps.get("min_recent") is not None and ps["min_recent"] <= MIN_RECENT_BARS:
        bonus += 4.0
    return min(bonus, 12.0)


def _short_state(snap: dict | None) -> str:
    if snap is None:
        return "—"
    if snap["in_pos"]:
        return "BUY" if snap["fresh_buy"] else "LONG"
    bl = snap["buy_level"]
    if bl:
        d = (bl - snap["close"]) / snap["close"] * 100.0
        if d <= WATCH_CAP:
            return "vicino"
    return "uscito" if snap["fresh_sell"] else "flat"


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
    """Esegue la scansione sui mercati selezionati e ritorna un DataFrame ordinato
    per Score decrescente (migliori candidati all'ingresso in area BUY in cima).

    progress_cb(percent:int, message:str) aggiorna l'avanzamento 0-100.
    markets: lista di chiavi MARKETS (default ["sp500"]).
    weights: ignorato (compat. con la vecchia firma); l'ordinamento ora e' per Score.
    cancel_event: threading.Event; se impostato, lancia ScanCancelled quando settato.
    """
    import yfinance as yf

    def check_cancel():
        if cancel_event and cancel_event.is_set():
            raise ScanCancelled()

    tfs = [t for t in (timeframes or ["1d", "1wk", "1mo"]) if t in TF_ORDER] or ["1d"]
    # Ordina i timeframe dal piu' granulare al piu' ampio (per primary/confluenza).
    tfs = [t for t in TF_ORDER if t in tfs]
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

    snaps: dict[str, dict[str, dict]] = {t: {} for t in tickers}

    # 5% -> 97% suddiviso equamente tra i timeframe.
    span = (97 - 5) / max(len(tfs), 1)
    for i, tf in enumerate(tfs):
        check_cancel()
        base = 5 + i * span
        period = PERIOD_FOR.get(tf, "3y")
        report(base, f"Download dati timeframe {tf} (period={period}) ...")

        raw_frames: dict[str, pd.DataFrame] = {}
        try:
            data = yf.download(tickers, period=period, interval=tf, group_by="ticker",
                               auto_adjust=True, threads=True, progress=False)
        except Exception as exc:
            warnings.warn(f"Download fallito per {tf}: {exc}")
            data = None

        if data is not None and not data.empty:
            for t in tickers:
                try:
                    if isinstance(data.columns, pd.MultiIndex):
                        lvl0 = data.columns.get_level_values(0).unique().tolist()
                        lvl1 = data.columns.get_level_values(1).unique().tolist()
                        if t in lvl1:
                            raw_frames[t] = data.xs(t, axis=1, level=1)
                        elif t in lvl0:
                            raw_frames[t] = data[t]
                    elif len(tickers) == 1:
                        raw_frames[tickers[0]] = data
                except Exception:
                    pass

        bar_days = BAR_DAYS.get(tf, 1.0)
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
                    snap = trend_snapshot(df, bar_days)
                    if snap is not None:
                        snaps[t][tf] = snap
                        ok += 1
            if n and (j % 25 == 0 or j == n - 1):
                report(compute_base + compute_span * (j + 1) / n,
                       f"Calcolo {tf}: {j + 1}/{n} titoli")
        report(compute_base + compute_span, f"Timeframe {tf}: calcolati {ok}/{n} titoli")

    report(98, "Classificazione e ordinamento ...")
    rows = []
    for t in tickers:
        per_tf = snaps[t]
        if not per_tf:
            continue
        primary = next((tf for tf in tfs if tf in per_tf), None)
        if primary is None:
            continue
        s = per_tf[primary]
        stato, dist, guad, trend_pct = _classify(s, primary)
        base = _base_score(stato, dist, guad, s["bars_since_buy"])
        bonus = _quality_bonus(per_tf, primary, tfs)
        raw = _clamp(base + bonus, 0.0, 100.0)
        score = round(raw, 1)

        confluence = " · ".join(f"{TF_LABEL[tf]}:{_short_state(per_tf.get(tf))}" for tf in tfs)
        min_flag = bool(s.get("min_recent") is not None and s["min_recent"] <= MIN_RECENT_BARS)

        row = {
            "Ticker": t,
            "Nome": ticker_name.get(t, ""),
            "Mercato": ticker_market.get(t, ""),
            "Stato": stato,
            "Score": score,
            "Dist_BUY": round(dist, 2) if dist is not None else None,
            "Guadagno": round(guad, 2) if guad is not None else None,
            "Trend": round(trend_pct, 2) if trend_pct is not None else None,
            "RSI": round(s["rsi"], 1) if s.get("rsi") is not None else None,
            "Prezzo": round(s["close"], 2),
            "Livello_BUY": round(s["buy_level"], 2) if s.get("buy_level") is not None else None,
            "Livello_STOP": round(s["sell_level"], 2) if s.get("sell_level") is not None else None,
            "Conferma": confluence,
            "MIN": min_flag,
            "TF_primario": TF_LABEL[primary],
            # Chiavi d'ordinamento (rimosse prima di restituire il DataFrame).
            "_raw": raw,
            "_bsb": s["bars_since_buy"] if s["bars_since_buy"] is not None else 10**9,
            "_dist": dist if dist is not None else 10**9,
        }
        for tf in tfs:
            row[f"stato_{tf}"] = _short_state(per_tf.get(tf))
        rows.append(row)

    if not rows:
        report(100, "Nessun titolo calcolato (dati insufficienti).")
        return pd.DataFrame(columns=["Ticker", "Stato", "Score"])

    result = pd.DataFrame(rows)
    # Ordine: Score (non arrotondato) desc; a parita', prima l'ingresso piu'
    # recente (bsb asc), poi chi e' piu' vicino al livello BUY (dist asc).
    result = result.sort_values(
        ["_raw", "_bsb", "_dist"], ascending=[False, True, True]
    ).drop(columns=["_raw", "_bsb", "_dist"]).reset_index(drop=True)
    result.insert(0, "Rank", range(1, len(result) + 1))
    report(100, f"Completato: {len(result)} titoli in classifica.")
    return result


# ---------------------------------------------------------------------------
# MAIN (CLI)
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Scanner Trend & RSI Navigator (logica del Pine)")
    ap.add_argument("--timeframes", nargs="+", default=["1d", "1wk", "1mo"],
                    help="Timeframe yfinance tra 1d 1wk 1mo. Default: 1d 1wk 1mo")
    ap.add_argument("--top", type=int, default=15, help="Numero di titoli da mostrare (default 15)")
    ap.add_argument("--limit", type=int, default=0, help="Analizza solo i primi N ticker (test rapido)")
    ap.add_argument("--markets", nargs="+", default=["sp500"],
                    help=f"Mercati tra: {', '.join(MARKETS)}. Default: sp500")
    ap.add_argument("--csv", type=str, default="", help="Salva la classifica completa in CSV")
    args = ap.parse_args()

    def cli_progress(pct, msg):
        print(f"[{pct:3d}%] {msg}", file=sys.stderr)

    try:
        result = run_scan(args.timeframes, None, args.limit, progress_cb=cli_progress,
                          markets=args.markets)
    except Exception as e:
        print(f"ERRORE: {e!r}", file=sys.stderr)
        return 1

    if result.empty:
        return 1

    if args.csv:
        result.to_csv(args.csv, index=False)
        print(f"\nClassifica completa salvata in {args.csv}", file=sys.stderr)

    top = result.head(args.top)
    print(f"\n{'=' * 78}")
    print("MIGLIORI CANDIDATI ALL'INGRESSO IN AREA BUY (Trend & RSI Navigator)")
    print("Score alto = BUY appena scattato o imminente. Non e' un consiglio finanziario.")
    print(f"{'=' * 78}")
    cols = ["Rank", "Ticker", "Stato", "Score", "Dist_BUY", "Guadagno", "Trend", "RSI", "Conferma"]
    cols = [c for c in cols if c in top.columns]
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(top[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
