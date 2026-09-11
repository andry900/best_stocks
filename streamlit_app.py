#!/usr/bin/env python3
"""
UI Streamlit per lo scanner ipervenduto (S&P500 e altri indici).

Avvio locale:
    streamlit run best_stocks/streamlit_app.py

Deploy gratuito: https://share.streamlit.io (collega il repo GitHub e punta
a questo file). La logica di scansione resta interamente in scanner.py.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import scanner

BASE_DIR = Path(__file__).resolve().parent
RESULTS_FILE = BASE_DIR / "results.json"

ALLOWED_TF = ["1h", "1d", "1wk", "1mo"]
TF_LABELS = {"1h": "1 ora", "1d": "1 giorno", "1wk": "1 settimana", "1mo": "1 mese"}


# ---------------------------------------------------------------------------
# Persistenza (stesso formato/file usato dalla versione Flask)
# ---------------------------------------------------------------------------
def load_results():
    if RESULTS_FILE.exists():
        try:
            return json.loads(RESULTS_FILE.read_text())
        except Exception:
            return None
    return None


def save_results(payload):
    try:
        RESULTS_FILE.write_text(json.dumps(payload, indent=2))
    except Exception:
        # Su hosting con filesystem effimero il salvataggio può fallire: non è critico.
        pass


# ---------------------------------------------------------------------------
# Pagina
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Stock Scanner — Titoli ipervenduti",
                   page_icon="📉", layout="wide")

st.title("Stock Scanner — Titoli più ipervenduti")
st.caption(
    "Classifica basata sulla *Aggregated Line* del \"Professional Multi-Indicator "
    "Oscillator\". Valore basso = ipervenduto → punteggio di convenienza alto. "
    "Condizione **tecnica**, non valutazione fondamentale. Non è un consiglio finanziario."
)

if "results" not in st.session_state:
    st.session_state["results"] = load_results()

# ---------------------------------------------------------------------------
# Controlli (sidebar)
# ---------------------------------------------------------------------------
market_options = list(scanner.MARKETS.keys())
market_label = {k: v["label"] for k, v in scanner.MARKETS.items()}

# Valori iniziali delle checkbox (una sola volta per sessione).
if "filters_init" not in st.session_state:
    for k in market_options:
        st.session_state[f"mk_{k}"] = (k == "sp500")
    for t in ALLOWED_TF:
        st.session_state[f"tf_{t}"] = (t in ("1h", "1d"))
    st.session_state["filters_init"] = True


def _toggle_all_markets():
    on = st.session_state["mk_all"]
    for k in market_options:
        st.session_state[f"mk_{k}"] = on


def _toggle_all_tfs():
    on = st.session_state["tf_all"]
    for t in ALLOWED_TF:
        st.session_state[f"tf_{t}"] = on


with st.sidebar:
    st.header("Parametri")

    st.subheader("Mercati")
    st.checkbox("Tutti", key="mk_all", on_change=_toggle_all_markets)
    for k in market_options:
        st.checkbox(market_label.get(k, k), key=f"mk_{k}")
    markets = [k for k in market_options if st.session_state.get(f"mk_{k}")]

    st.subheader("Timeframe")
    st.checkbox("Tutti", key="tf_all", on_change=_toggle_all_tfs)
    for t in ALLOWED_TF:
        st.checkbox(TF_LABELS.get(t, t), key=f"tf_{t}")
    timeframes = [t for t in ALLOWED_TF if st.session_state.get(f"tf_{t}")]

    st.subheader("Mostra")
    top_n = st.selectbox(
        "Numero di titoli",
        options=[10, 20, 50, 0],
        index=0,
        format_func=lambda n: "Tutti" if n == 0 else f"Top {n}",
        label_visibility="collapsed",
    )

    run_clicked = st.button("Avvia analisi", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Esecuzione scansione (foreground, con barra di avanzamento)
# ---------------------------------------------------------------------------
if run_clicked:
    if not markets:
        st.sidebar.error("Seleziona almeno un mercato.")
    elif not timeframes:
        st.sidebar.error("Seleziona almeno un timeframe.")
    else:
        weights = {tf: 1.0 for tf in timeframes}
        progress_bar = st.progress(0, text="Avvio …")

        def progress_cb(pct, msg):
            progress_bar.progress(int(max(0, min(100, pct))), text=msg)

        try:
            df = scanner.run_scan(timeframes, weights, 0,
                                  progress_cb=progress_cb, markets=markets)
            records = json.loads(df.to_json(orient="records"))
            payload = {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "timeframes": timeframes,
                "markets": markets,
                "count": len(records),
                "rows": records,
            }
            save_results(payload)
            st.session_state["results"] = payload
            progress_bar.progress(100, text=f"Completato: {len(records)} titoli.")
        except Exception as e:
            st.error(f"Errore durante l'analisi: {type(e).__name__}: {e}")

# ---------------------------------------------------------------------------
# Risultati
# ---------------------------------------------------------------------------
data = st.session_state.get("results")

if not data or not data.get("rows"):
    st.info('Nessun dato ancora. Imposta i parametri nella barra laterale e premi "Avvia analisi".')
    st.stop()

rows = data["rows"]
used_tfs = data.get("timeframes", [])
used_mks = data.get("markets", [])
multi_market = len(used_mks) > 1

mk_labels = ", ".join(market_label.get(m, m) for m in used_mks)
st.markdown(
    f"**Ultima analisi:** {data.get('generated_at', '—').replace('T', ' ')} · "
    f"{data.get('count', len(rows))} titoli · Mercati: {mk_labels} · TF: {', '.join(used_tfs)}"
)

query = st.text_input("Cerca ticker o nome", placeholder="es. AAPL, Apple …").strip().lower()

df = pd.DataFrame(rows)
if query:
    mask = (
        df["Ticker"].astype(str).str.lower().str.contains(query, na=False)
        | df.get("Nome", pd.Series("", index=df.index)).astype(str).str.lower().str.contains(query, na=False)
    )
    df = df[mask]

if top_n and top_n > 0:
    df = df.head(top_n)

# Colonne da mostrare: solo i TF usati; Mercato solo se multi-mercato.
display_cols = ["Rank", "Ticker", "Nome"]
if multi_market:
    display_cols.append("Mercato")
display_cols += ["Convenienza", "AggLine_combined"]
display_cols += [f"agg_{tf}" for tf in used_tfs if f"agg_{tf}" in df.columns]
display_cols = [c for c in display_cols if c in df.columns]

col_config = {
    "Rank": st.column_config.NumberColumn("#", width="small"),
    "Ticker": st.column_config.TextColumn("Ticker"),
    "Nome": st.column_config.TextColumn("Nome"),
    "Mercato": st.column_config.TextColumn("Mercato"),
    "Convenienza": st.column_config.NumberColumn("Convenienza (0–100)", format="%.2f"),
    "AggLine_combined": st.column_config.NumberColumn("Agg combinata", format="%.2f"),
}
for tf in used_tfs:
    col_config[f"agg_{tf}"] = st.column_config.NumberColumn(tf, format="%.2f")


def conv_color(val):
    """Sfondo cella Convenienza: rosso (0, pessimo) -> giallo (50) -> verde (100, ottimo)."""
    if val is None or pd.isna(val):
        return ""
    v = max(0.0, min(100.0, float(val))) / 100.0
    # rosso #e5615e -> giallo/arancio #e0a34a -> verde #35c28e
    if v < 0.5:
        t = v / 0.5
        r, g, b = 229 + (224 - 229) * t, 97 + (163 - 97) * t, 94 + (74 - 94) * t
    else:
        t = (v - 0.5) / 0.5
        r, g, b = 224 + (53 - 224) * t, 163 + (194 - 163) * t, 74 + (142 - 74) * t
    return f"background-color: rgba({int(r)},{int(g)},{int(b)},0.9); color: #08101f;"


if df.empty:
    st.warning(f'Nessun risultato per "{query}".' if query else "Nessun titolo in classifica.")
else:
    styled = df[display_cols].style.map(conv_color, subset=["Convenienza"])
    st.dataframe(
        styled,
        column_config=col_config,
        hide_index=True,
        use_container_width=True,
    )

st.caption(
    "Metrica: `AggLine_combined` = media (pesi uguali) della Aggregated Line sui timeframe "
    "selezionati; più bassa = più ipervenduto. `Convenienza` = 100 − AggLine. Dati da Yahoo "
    "Finance (`auto_adjust`), possono differire lievemente dal grafico TradingView. Titoli con "
    "storico insufficiente su un timeframe usano solo i timeframe disponibili. Uso informativo/educativo."
)
