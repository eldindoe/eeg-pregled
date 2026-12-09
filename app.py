"""
Veb-aplikacija (druga verzija): jednostavan interaktivni pregled EEG snimaka iz skupa CHB-MIT.

Pokretanje (u folderu gdje je i eeg_prototip.py):
    python3 -m pip install streamlit plotly
    python3 -m streamlit run app.py
"""
import re

import mne
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from eeg_prototip import PACIJENT, preuzmi, procitaj_napade

st.set_page_config(page_title="EEG pregled", layout="wide")
st.title("Interaktivni pregled EEG snimaka")
st.caption("Edukativni alat za vizuelizaciju javnog skupa CHB-MIT. "
           "Ne postavlja dijagnozu i ne predviđa napade.")

with st.expander("Šta gledam? (objašnjenje za početnike)", expanded=True):
    st.markdown("""
**Šta je EEG?** Elektroencefalogram je zapis električne aktivnosti mozga. Elektrode se postave na glavu, a uređaj crta linije koje se stalno mijenjaju.

**Šta je na grafiku?**
- Svaka obojena linija je jedan **kanal**, tj. razlika napona između dvije elektrode (npr. `FP1-F7`).
- Slova u imenu govore gdje je elektroda: **FP** čelo, **F** prednji dio glave, **T** slepoočnica, **P** tjeme, **O** potiljak. Neparni brojevi su lijeva strana glave, a parni desna.
- Vodoravna osa je vrijeme u sekundama od početka snimka. Veća visina linije znači jači signal.
- **Crveni pravougaonik** je interval napada, onako kako je zapisan u skupu podataka.

**Šta se može primijetiti?** Uporedi signal prije napada, tokom napada i poslije njega. Neki kanali se promijene ranije ili jače od drugih, a ponekad razlika nije jasno vidljiva golim okom, i to je normalno.

**Kako koristiti sajt?**
1. U lijevom meniju izaberi snimak.
2. Izaberi stranu glave čije kanale želiš da vidiš (ili ručni izbor).
3. Prevlačenjem mišem zumiraš dio signala, a dvoklikom se vraćaš na prvobitni prikaz.
4. U dijelu **Napredno** možeš promijeniti filter, dužinu prozora i početak prikaza.

*Ovo je edukativni alat za pregled javnih, anonimizovanih snimaka. Ne postavlja dijagnozu, ne predviđa napade i ne zamjenjuje ljekara.*
""")


@st.cache_data
def ucitaj_summary():
    """Čita summary fajl i vraća rječnik: ime snimka -> lista napada (početak, kraj) u sekundama."""
    tekst = preuzmi(f"{PACIJENT}-summary.txt").read_text(encoding="utf-8", errors="ignore")
    imena = re.findall(r"File Name:\s*(\S+)", tekst)
    return {ime: procitaj_napade(tekst, ime) for ime in imena}


@st.cache_data(show_spinner="Učitavam i filtriram snimak...")
def ucitaj_signal(ime_snimka, f_od, f_do):
    """Učitava EDF snimak, filtrira ga i vraća signal u mikrovoltima."""
    raw = mne.io.read_raw_edf(preuzmi(ime_snimka), preload=True, verbose="ERROR")
    raw.filter(f_od, f_do, verbose="ERROR")
    return (raw.get_data() * 1e6).astype(np.float32), raw.ch_names, raw.info["sfreq"]


def strana_kanala(ime):
    """Vraća 'lijeva', 'desna' ili 'sredina' prema elektrodama u imenu kanala (ili None)."""
    dijelovi = ime.upper().split("-")[:2]
    if len(dijelovi) < 2:
        return None
    oznake = []
    for d in dijelovi:
        if re.fullmatch(r"[A-Z]+Z", d):
            oznake.append("Z")
        elif re.fullmatch(r"[A-Z]+\d+", d):
            oznake.append(int(re.search(r"\d+", d).group()) % 2)
        else:
            return None
    if all(o == "Z" for o in oznake):
        return "sredina"
    if all(o == 1 for o in oznake):
        return "lijeva"
    if all(o == 0 for o in oznake):
        return "desna"
    return None


try:
    napadi_po_snimku = ucitaj_summary()
except SystemExit as greska:
    st.error(str(greska))
    st.stop()

# --- Bočni meni ---------------------------------------------------------------
st.sidebar.header("Podešavanja")
samo_napadi = st.sidebar.checkbox("Prikaži samo snimke sa napadom", value=True)
lista = [i for i, n in napadi_po_snimku.items() if n] if samo_napadi else list(napadi_po_snimku)
snimak = st.sidebar.selectbox("Snimak", lista,
                              index=lista.index("chb01_03.edf") if "chb01_03.edf" in lista else 0)
kanal_okvir = st.sidebar.container()
napredno = st.sidebar.expander("Napredno")
with napredno:
    f_od, f_do = st.slider("Filter (Hz)", 0.5, 70.0, (0.5, 40.0))
    duzina = st.slider("Dužina prozora (s)", 10, 300, 100)

podaci, kanali, fs = ucitaj_signal(snimak, f_od, f_do)
napadi = napadi_po_snimku[snimak]
ukupno = int(podaci.shape[1] / fs)

with kanal_okvir:
    strana = st.radio("Kanali", ["Lijeva strana glave", "Desna strana glave", "Sredina", "Ručni izbor"])
    if strana == "Ručni izbor":
        izabrani = st.multiselect("Izaberi kanale", kanali, default=kanali[:4])
    else:
        trazena = {"Lijeva strana glave": "lijeva", "Desna strana glave": "desna",
                   "Sredina": "sredina"}[strana]
        izabrani = [k for k in kanali if strana_kanala(k) == trazena]

najdalje = max(1, ukupno - duzina)
pocetno = min(max(0, napadi[0][0] - 30), najdalje) if napadi else 0
with napredno:
    pocetak = st.slider("Početak prozora (s)", 0, najdalje, pocetno)

if not izabrani:
    st.warning("Nema kanala za ovaj izbor u ovom snimku. Probaj drugu stranu glave ili ručni izbor.")
    st.stop()

# --- Grafik -------------------------------------------------------------------
od, do = int(pocetak * fs), int((pocetak + duzina) * fs)
t = np.arange(od, do) / fs
indeksi = [kanali.index(k) for k in izabrani]
razmak = float(np.percentile(np.abs(podaci[indeksi, od:do]), 99.5)) * 2.5 or 1.0

fig = go.Figure()
for i, (k, idx) in enumerate(zip(izabrani, indeksi)):
    fig.add_trace(go.Scattergl(x=t, y=podaci[idx, od:do] + i * razmak,
                               mode="lines", name=k, line=dict(width=1)))
for p, kr in napadi:
    fig.add_vrect(x0=p, x1=kr, fillcolor="red", opacity=0.2, line_width=0,
                  annotation_text="napad", annotation_position="top left")
fig.update_xaxes(range=[pocetak, pocetak + duzina], title="Vrijeme (s)")
fig.update_yaxes(tickmode="array", tickvals=[i * razmak for i in range(len(izabrani))],
                 ticktext=izabrani)
fig.update_layout(height=120 + 70 * len(izabrani), showlegend=False,
                  margin=dict(l=60, r=20, t=30, b=40))
st.plotly_chart(fig)

# --- Informacije o snimku -----------------------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Kanala u snimku", len(kanali))
c2.metric("Frekvencija uzorkovanja", f"{fs:.0f} Hz")
c3.metric("Trajanje", f"{ukupno} s")

if napadi:
    st.info("Napad u ovom snimku: " + ", ".join(f"{p}–{k} s" for p, k in napadi))
    p, kr = napadi[0]
    prije = podaci[indeksi, int(max(0, p - 30) * fs):int(p * fs)]
    tokom = podaci[indeksi, int(p * fs):int(kr * fs)]
    if prije.size and tokom.size:
        rms_prije = float(np.sqrt(np.mean(prije.astype(np.float64) ** 2)))
        rms_tokom = float(np.sqrt(np.mean(tokom.astype(np.float64) ** 2)))
        if rms_prije > 0:
            omjer = rms_tokom / rms_prije
            if omjer >= 1.05:
                opis = f"otprilike {omjer:.1f} puta veća"
            elif omjer <= 0.95:
                opis = f"otprilike {1 / omjer:.1f} puta manja"
            else:
                opis = "približno ista"
            st.success(f"Na izabranim kanalima je jačina signala tokom prvog napada {opis} "
                       f"nego u 30 sekundi prije njega.")
            st.caption("Ovo je jednostavna mjera jačine signala (RMS) na izabranim kanalima. "
                       "Nije dijagnoza i ne mora biti ista na svakom snimku.")
else:
    st.info("U ovom snimku nema označenih napada.")
