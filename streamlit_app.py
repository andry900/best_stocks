#!/usr/bin/env python3
"""
UI Streamlit — Scanner "Trend & RSI Navigator".

Mostra i titoli che stanno entrando in area BUY secondo il modello di trend del
Pine Script (`pineOscillator`): BUY appena scattati, posizioni appena aperte e
titoli in avvicinamento al livello d'ingresso, ordinati per Score (0-100).

Avvio locale:
    streamlit run best_stocks/streamlit_app.py

Deploy gratuito: https://share.streamlit.io (collega il repo GitHub e punta a
questo file). La logica di scansione resta interamente in scanner.py.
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

ALLOWED_TF = ["1d", "1wk", "1mo"]
TF_LABELS = {"1d": "1 giorno", "1wk": "1 settimana", "1mo": "1 mese"}

# Stati considerati "candidati all'acquisto" (ingresso ora o imminente).
def _is_candidate(stato: str) -> bool:
    s = str(stato or "")
    return s == "BUY ora" or s.startswith("Entrata") or s == "Avvicinamento"


# ---------------------------------------------------------------------------
# Persistenza (stesso file della versione Flask)
# ---------------------------------------------------------------------------
def load_results():
    if RESULTS_FILE.exists():
        try:
            data = json.loads(RESULTS_FILE.read_text())
        except Exception:
            return None
        # Ignora i risultati salvati nel vecchio formato (oscillatore).
        rows = data.get("rows") if isinstance(data, dict) else None
        if rows and "Score" not in rows[0]:
            return None
        return data
    return None


def save_results(payload):
    try:
        RESULTS_FILE.write_text(json.dumps(payload, indent=2))
    except Exception:
        # Su hosting con filesystem effimero il salvataggio puo' fallire: non e' critico.
        pass


# ---------------------------------------------------------------------------
# Pagina
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Scanner BUY — Trend & RSI Navigator",
                   page_icon="📈", layout="wide")

st.title("Scanner BUY — Trend & RSI Navigator")
st.caption(
    "Titoli che stanno **entrando in area BUY** secondo il modello di trend del Pine "
    '"Trend & RSI Navigator". BUY = il prezzo rientra sopra il trend (+4%) o rompe il '
    "massimo delle ultime 55 barre restando sopra il trend. In cima i segnali appena "
    "scattati e quelli più vicini/migliori. Condizione **tecnica**, non valutazione "
    "fondamentale. Non è un consiglio finanziario."
)

if "results" not in st.session_state:
    st.session_state["results"] = load_results()

# ---------------------------------------------------------------------------
# Controlli (sidebar)
# ---------------------------------------------------------------------------
market_options = list(scanner.MARKETS.keys())
market_label = {k: v["label"] for k, v in scanner.MARKETS.items()}

if "filters_init" not in st.session_state:
    for k in market_options:
        st.session_state[f"mk_{k}"] = (k == "sp500")
    for t in ALLOWED_TF:
        st.session_state[f"tf_{t}"] = True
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
    st.caption("Il 1° selezionato guida la classifica; i superiori danno conferma.")
    st.checkbox("Tutti", key="tf_all", on_change=_toggle_all_tfs)
    for t in ALLOWED_TF:
        st.checkbox(TF_LABELS.get(t, t), key=f"tf_{t}")
    timeframes = [t for t in ALLOWED_TF if st.session_state.get(f"tf_{t}")]

    st.subheader("Mostra")
    only_candidates = st.checkbox("Solo candidati all'acquisto", value=True,
                                  help="Mostra solo BUY appena scattati, posizioni appena aperte e titoli in avvicinamento. Togli la spunta per vedere anche i già-LONG e i titoli lontani dal BUY.")
    top_n = st.selectbox(
        "Numero di titoli",
        options=[10, 20, 50, 0],
        index=1,
        format_func=lambda n: "Tutti" if n == 0 else f"Top {n}",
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
        progress_bar = st.progress(0, text="Avvio …")

        def progress_cb(pct, msg):
            progress_bar.progress(int(max(0, min(100, pct))), text=msg)

        try:
            df = scanner.run_scan(timeframes, None, 0,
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

df = pd.DataFrame(rows)

# Riepilogo rapido per stato.
if "Stato" in df.columns:
    n_buy = int((df["Stato"] == "BUY ora").sum())
    n_entrata = int(df["Stato"].astype(str).str.startswith("Entrata").sum())
    n_vicino = int((df["Stato"] == "Avvicinamento").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("BUY appena scattati", n_buy)
    c2.metric("Appena entrate", n_entrata)
    c3.metric("In avvicinamento", n_vicino)

if only_candidates and "Stato" in df.columns:
    df = df[df["Stato"].map(_is_candidate)]

query = st.text_input("Cerca ticker o nome", placeholder="es. AAPL, Apple …").strip().lower()
if query:
    mask = (
        df["Ticker"].astype(str).str.lower().str.contains(query, na=False)
        | df.get("Nome", pd.Series("", index=df.index)).astype(str).str.lower().str.contains(query, na=False)
    )
    df = df[mask]

if top_n and top_n > 0:
    df = df.head(top_n)

# Colonne da mostrare.
display_cols = ["Rank", "Ticker", "Nome"]
if multi_market:
    display_cols.append("Mercato")
display_cols += ["Stato", "Score", "Dist_BUY", "Guadagno", "Trend", "RSI",
                 "Prezzo", "Livello_BUY", "Livello_STOP", "MIN", "Conferma"]
display_cols = [c for c in display_cols if c in df.columns]

col_config = {
    "Rank": st.column_config.NumberColumn("#", width="small"),
    "Ticker": st.column_config.TextColumn("Ticker"),
    "Nome": st.column_config.TextColumn("Nome"),
    "Mercato": st.column_config.TextColumn("Mercato"),
    "Stato": st.column_config.TextColumn("Stato", help="BUY ora / Entrata Nb fa / Avvicinamento / LONG Nb / Lontano / Uscito"),
    "Score": st.column_config.ProgressColumn("Score", help="0-100: più alto = ingresso in area BUY più vicino/migliore",
                                             format="%.0f", min_value=0, max_value=100),
    "Dist_BUY": st.column_config.NumberColumn("Dist. BUY %", help="% che il prezzo deve salire per scattare il BUY (solo titoli flat)", format="%.2f"),
    "Guadagno": st.column_config.NumberColumn("Guadagno %", help="Guadagno non realizzato dall'ingresso (solo posizioni già aperte)", format="%.2f"),
    "Trend": st.column_config.NumberColumn("Trend %", help="Distanza % del prezzo dalla linea di trend (SMA)", format="%.2f"),
    "RSI": st.column_config.NumberColumn("RSI", format="%.0f"),
    "Prezzo": st.column_config.NumberColumn("Prezzo", format="%.2f"),
    "Livello_BUY": st.column_config.NumberColumn("Livello BUY", help="Prezzo di scatto dell'ordine BUY (stop)", format="%.2f"),
    "Livello_STOP": st.column_config.NumberColumn("Livello STOP", help="Prezzo di uscita (trend -4% o stop) per le posizioni aperte", format="%.2f"),
    "MIN": st.column_config.CheckboxColumn("MIN", help="Marcatore MINIMO recente (RSI<30 + divergenza + inversione)"),
    "Conferma": st.column_config.TextColumn("Conferma TF", help="Stato del modello su ciascun timeframe selezionato"),
}


def score_color(val):
    """Sfondo cella Score: rosso (0) -> giallo (50) -> verde (100)."""
    if val is None or pd.isna(val):
        return ""
    v = max(0.0, min(100.0, float(val))) / 100.0
    if v < 0.5:
        t = v / 0.5
        r, g, b = 229 + (224 - 229) * t, 97 + (163 - 97) * t, 94 + (74 - 94) * t
    else:
        t = (v - 0.5) / 0.5
        r, g, b = 224 + (53 - 224) * t, 163 + (194 - 163) * t, 74 + (142 - 74) * t
    return f"background-color: rgba({int(r)},{int(g)},{int(b)},0.9); color: #08101f;"


if df.empty:
    st.warning('Nessun titolo con i filtri attuali. Togli "Solo candidati all\'acquisto" o cambia ricerca.'
               if (only_candidates or query) else "Nessun titolo in classifica.")
else:
    st.dataframe(
        df[display_cols],
        column_config=col_config,
        hide_index=True,
        use_container_width=True,
    )

st.caption(
    "**Score** = vicinanza al trigger BUY + qualità (conferma su timeframe superiori già LONG + "
    "marcatore MINIMO recente). **Stato**: *BUY ora* = scattato all'ultima barra; *Entrata Nb fa* = "
    "posizione aperta di recente; *Avvicinamento* = flat, sotto al livello BUY entro il 10%; *LONG Nb* = "
    "in posizione da tempo; *Lontano*/*Uscito* = non candidati. Modalità *Tempo reale* (ordini stop). "
    "Dati da Yahoo Finance (`auto_adjust`), possono differire lievemente dal grafico TradingView. "
    "Uso informativo/educativo — non è un consiglio finanziario."
)
