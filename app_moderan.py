"""
"""
import csv
import io
import os
import random
import re
import tempfile

import mne
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.signal import butter, sosfiltfilt, welch

from eeg_prototip import PACIJENT, preuzmi, procitaj_napade

st.set_page_config(page_title="EEG pregled", layout="wide")

# --- Dizajn: tamni "EEG monitor" stil, cijan akcenat, hero zaglavlje, kartice ---------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, label, p, li { font-family: 'Fira Sans', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #12306b55 0%, transparent 60%), #0B1220; }
.block-container { padding-top: 4.5rem; max-width: 1300px; }
section[data-testid="stSidebar"] { background: #0F172A; border-right: 1px solid #1E293B; }
.hero { background: linear-gradient(135deg, #0E7490 0%, #1E3A8A 55%, #312E81 100%); border-radius: 20px;
        padding: 28px 32px; margin-bottom: 18px; box-shadow: 0 10px 40px rgba(34, 211, 238, 0.15); }
.hero h1 { color: #FFFFFF; font-size: 2.4rem; margin: 8px 0 4px; letter-spacing: -0.02em;
           font-weight: 700; padding: 0; }
.hero p { color: #CFFAFE; margin: 0; font-size: 1.05rem; }
.badge { display: inline-block; background: rgba(255,255,255,.15); color: #E0F2FE;
         border: 1px solid rgba(255,255,255,.3); border-radius: 999px; padding: 3px 12px;
         font-size: .75rem; letter-spacing: .08em; font-weight: 600; }
div[data-testid="stMetric"] { background: #111C33; border: 1px solid #1E3A5F; border-left: 4px solid #22D3EE;
                              border-radius: 14px; padding: 14px 18px; }
div[data-testid="stMetricValue"] { font-family: 'Fira Code', monospace; color: #22D3EE; }
div[data-testid="stMetricLabel"] { color: #94A3B8; }
div[data-testid="stExpander"] { background: #0F1A30; border: 1px solid #1E3A5F; border-radius: 14px; }
div[data-testid="stPlotlyChart"] { background: #0F1A30; border: 1px solid #1E3A5F; border-radius: 14px;
                                   padding: 8px; box-shadow: 0 8px 30px rgba(0,0,0,.35); }
div[data-testid="stAlert"] { border-radius: 14px; }
section[data-testid="stSidebar"] > div { padding-top: 0.5rem; }
.side-title { font-size: 1.25rem; font-weight: 700; color: #F1F5F9; margin: 0 0 1rem; }
.side-label { font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: #22D3EE;
              font-weight: 600; margin: .25rem 0 .5rem; }
section[data-testid="stSidebar"] label p { color: #CBD5E1; font-size: .92rem; }
section[data-testid="stSidebar"] hr { margin: 1.1rem 0; border-color: #1E293B; }
section[data-testid="stSidebar"] div[data-testid="stExpander"] { background: #0B1428; border: 1px solid #1E293B; }
.band-card { background: #111C33; border: 1px solid #1E3A5F; border-radius: 14px; padding: 12px 14px 8px; }
.band-top { display: flex; justify-content: space-between; align-items: center; }
.band-name { font-weight: 600; color: #E2E8F0; }
.band-range { font-family: 'Fira Code', monospace; font-size: .72rem; color: #22D3EE;
              border: 1px solid rgba(34,211,238,.4); border-radius: 999px; padding: 1px 8px; }
.band-opis { font-size: .78rem; color: #94A3B8; margin-top: 2px; }
.band-val { font-family: 'Fira Code', monospace; font-size: 1.6rem; color: #22D3EE;
            text-shadow: 0 0 12px rgba(34,211,238,.5); margin-top: 4px; }
button[data-baseweb="tab"] { color: #94A3B8; font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] { color: #22D3EE; }
*:focus-visible { outline: 2px solid #F59E0B !important; outline-offset: 2px; }
</style>
<div class="hero">
  <span class="badge">EDUKATIVNI ALAT</span>
  <h1>Interaktivni pregled EEG snimaka</h1>
  <p>Pregledaj javne snimke moždane aktivnosti i vidi gdje je bio napad. Ne postavlja dijagnozu i ne predviđa napade.</p>
</div>
""", unsafe_allow_html=True)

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


@st.cache_data(show_spinner="Učitavam i filtriram snimak...")
def ucitaj_signal_iz_fajla(sadrzaj, ime, f_od, f_do):
    """Isto kao ucitaj_signal, ali za fajl koji je korisnik učitao (privremeni fajl se briše)."""
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(ime)[1], delete=False) as f:
        f.write(sadrzaj)
        putanja = f.name
    try:
        raw = mne.io.read_raw(putanja, preload=True, verbose="ERROR")
        raw.filter(f_od, min(f_do, raw.info["sfreq"] / 2 - 1), verbose="ERROR")
        return (raw.get_data() * 1e6).astype(np.float32), raw.ch_names, raw.info["sfreq"]
    finally:
        os.unlink(putanja)


def csv_tekst(zaglavlje, redovi):
    """Pravi CSV tekst od zaglavlja i redova."""
    izlaz = io.StringIO()
    pisac = csv.writer(izlaz)
    pisac.writerow(zaglavlje)
    pisac.writerows(redovi)
    return izlaz.getvalue()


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


BANDOVI = {"Delta": (0.5, 4), "Theta": (4, 8), "Alfa": (8, 13), "Beta": (13, 30), "Gama": (30, 40)}
OPISI = {"Delta": "dubok san", "Theta": "pospanost, lagan san", "Alfa": "opuštena budnost",
         "Beta": "budnost, aktivnost", "Gama": "visoka aktivnost, slab signal"}


def snaga_po_opsezima(segment, fs):
    """Relativna snaga (%) po frekvencijskim opsezima za segment oblika (kanali, uzorci)."""
    if segment.shape[1] < 16:
        return {ime: 0.0 for ime in BANDOVI}
    f, psd = welch(segment.astype(np.float64), fs=fs, nperseg=min(int(2 * fs), segment.shape[1]), axis=-1)
    psd = psd.mean(axis=0)
    ukupno = psd[(f >= 0.5) & (f < 40)].sum() or 1.0
    return {ime: float(psd[(f >= lo) & (f < hi)].sum() / ukupno * 100) for ime, (lo, hi) in BANDOVI.items()}


def signal_opsega(signal, fs, lo, hi, tacaka=600):
    """Signal jednog kanala propušten kroz opseg lo-hi Hz, prorijeđen za crtanje."""
    sos = butter(4, [lo, min(hi, fs / 2 - 1)], btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, signal.astype(np.float64))
    return y[::max(1, len(y) // tacaka)]


def izaberi_nasumicno(izbor, iskljuci_filter):
    """Poziva se klikom na dugme: postavlja nasumičan snimak iz liste kao izabrani."""
    st.session_state["snimak_izbor"] = random.choice(izbor)
    if iskljuci_filter:
        st.session_state["samo_napadi"] = False


# --- Bočni meni ---------------------------------------------------------------
st.sidebar.markdown('<div class="side-title">Podešavanja</div>', unsafe_allow_html=True)
izvor = st.sidebar.radio("Izvor snimka", ["Skup CHB-MIT", "Moj EEG fajl"])
if izvor == "Skup CHB-MIT":
    try:
        napadi_po_snimku = ucitaj_summary()
    except SystemExit as greska:
        st.error(str(greska))
        st.stop()
    st.sidebar.markdown('<div class="side-label">1 · Snimak</div>', unsafe_allow_html=True)
    samo_napadi = st.sidebar.checkbox("Samo snimci sa napadom", value=True, key="samo_napadi")
    lista = [i for i, n in napadi_po_snimku.items() if n] if samo_napadi else list(napadi_po_snimku)
    if st.session_state.get("snimak_izbor") not in lista:
        st.session_state["snimak_izbor"] = "chb01_03.edf" if "chb01_03.edf" in lista else lista[0]
    snimak = st.sidebar.selectbox("Snimak", lista, label_visibility="collapsed", key="snimak_izbor")
    sa_napadom = [i for i, n in napadi_po_snimku.items() if n]
    bez_napada = [i for i, n in napadi_po_snimku.items() if not n]
    st.sidebar.button("Nasumičan snimak sa napadom", on_click=izaberi_nasumicno,
                      args=(sa_napadom, False))
    st.sidebar.button("Nasumičan snimak bez napada", on_click=izaberi_nasumicno,
                      args=(bez_napada, True))
    st.sidebar.caption("Svi snimci su od pacijenata sa epilepsijom. "
                       "\"Bez napada\" ne znači zdrav mozak, nego da u tom snimku nije zabilježen napad.")
else:
    st.sidebar.markdown('<div class="side-label">1 · Snimak</div>', unsafe_allow_html=True)
    fajl = st.sidebar.file_uploader("Učitaj EEG snimak", type=["edf", "bdf", "fif"])
    st.sidebar.caption("Fajl se ne čuva trajno. EEG je zdravstveni podatak, pa ne učitavaj snimke "
                       "drugih osoba bez njihove dozvole.")
    napad_od = st.sidebar.number_input("Početak napada (s), ako ga znaš", min_value=0, value=0)
    napad_do = st.sidebar.number_input("Kraj napada (s)", min_value=0, value=0)
    if fajl is None:
        st.info("Učitaj EEG fajl (EDF, BDF ili FIF) u lijevom meniju. Ako znaš kada je bio napad, "
                "upiši početak i kraj u sekundama.")
        st.stop()
st.sidebar.divider()
kanal_okvir = st.sidebar.container()
st.sidebar.divider()
napredno = st.sidebar.expander("3 · Napredno")
with napredno:
    f_od, f_do = st.slider("Filter (Hz)", 0.5, 70.0, (0.5, 40.0))
    duzina = st.slider("Dužina prozora (s)", 10, 300, 100)

if izvor == "Skup CHB-MIT":
    podaci, kanali, fs = ucitaj_signal(snimak, f_od, f_do)
    napadi = napadi_po_snimku[snimak]
    osnova = snimak.rsplit(".", 1)[0]
else:
    try:
        podaci, kanali, fs = ucitaj_signal_iz_fajla(fajl.getvalue(), fajl.name, f_od, f_do)
    except Exception as greska:
        st.error(f"Fajl nije moguće učitati: {greska}")
        st.stop()
    napadi = [(int(napad_od), int(napad_do))] if napad_do > napad_od else []
    osnova = fajl.name.rsplit(".", 1)[0]
ukupno = int(podaci.shape[1] / fs)

with kanal_okvir:
    st.markdown('<div class="side-label">2 · Kanali</div>', unsafe_allow_html=True)
    ima_strana = any(strana_kanala(k) for k in kanali)
    opcije = ["Lijeva strana glave", "Desna strana glave", "Sredina", "Ručni izbor"] if ima_strana \
        else ["Ručni izbor"]
    strana = st.radio("Kanali", opcije, label_visibility="collapsed")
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
od, do = int(pocetak * fs), min(int((pocetak + duzina) * fs), podaci.shape[1])
t = np.arange(od, do) / fs
indeksi = [kanali.index(k) for k in izabrani]
razmak = float(np.percentile(np.abs(podaci[indeksi, od:do]), 99.5)) * 2.5 or 1.0

korak = int(10 * fs)
broj = podaci.shape[1] // korak
if broj > 1:
    blokovi = podaci[indeksi, :broj * korak].astype(np.float64).reshape(len(indeksi), broj, korak)
    jacina = np.sqrt((blokovi ** 2).mean(axis=(0, 2)))
    pregled = go.Figure()
    pregled.add_trace(go.Scatter(x=np.arange(broj) * 10 + 5, y=jacina, mode="lines", fill="tozeroy",
                                 line=dict(width=1.5, color="#22D3EE"), fillcolor="rgba(34,211,238,0.12)",
                                 hovertemplate="%{x:.0f} s: %{y:.1f} µV<extra></extra>"))
    for pn, kn in napadi:
        pregled.add_vrect(x0=pn, x1=kn, fillcolor="#EF4444", opacity=0.3, line_width=0)
    pregled.add_vrect(x0=pocetak, x1=pocetak + duzina, line_width=1, line_color="#F59E0B",
                      fillcolor="#F59E0B", opacity=0.15)
    pregled.update_xaxes(range=[0, broj * 10], title="Vrijeme u snimku (s)")
    pregled.update_yaxes(title="Jačina (µV)")
    pregled.update_layout(height=170, showlegend=False, margin=dict(l=60, r=20, t=10, b=40),
                          template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(family="Fira Sans, sans-serif", color="#CBD5E1"))
    st.caption("Pregled cijelog snimka: jačina signala po 10 sekundi na izabranim kanalima. Crveno je napad, "
               "žuto je prozor koji gledaš. Ovo nije detekcija napada.")
    st.plotly_chart(pregled)

fig = go.Figure()
for i, (k, idx) in enumerate(zip(izabrani, indeksi)):
    fig.add_trace(go.Scattergl(x=t, y=podaci[idx, od:do] + i * razmak,
                               mode="lines", name=k, line=dict(width=1)))
for p, kr in napadi:
    fig.add_vrect(x0=p, x1=kr, fillcolor="#EF4444", opacity=0.25, line_width=0,
                  annotation_text="napad", annotation_position="top left")
fig.update_xaxes(range=[pocetak, pocetak + duzina], title="Vrijeme (s)")
fig.update_yaxes(tickmode="array", tickvals=[i * razmak for i in range(len(izabrani))],
                 ticktext=izabrani)
fig.update_layout(height=120 + 70 * len(izabrani), showlegend=False,
                  margin=dict(l=60, r=20, t=30, b=40),
                  template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  colorway=["#22D3EE", "#34D399", "#A78BFA", "#38BDF8", "#2DD4BF", "#818CF8"],
                  font=dict(family="Fira Sans, sans-serif", color="#CBD5E1"))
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


# --- Opsezi i poređenje prije/tokom napada -------------------------------------
tab_opsezi, tab_poredjenje = st.tabs(["Opsezi u prozoru", "Prije i tokom napada"])

with tab_opsezi:
    segment = podaci[indeksi, od:do]
    if segment.shape[1] < 64:
        st.info("Prozor je prekratak za prikaz opsega.")
    else:
        snaga = snaga_po_opsezima(segment, fs)
        for kol, (ime, (lo, hi)) in zip(st.columns(len(BANDOVI)), BANDOVI.items()):
            kol.markdown(f'<div class="band-card"><div class="band-top"><span class="band-name">{ime}</span>'
                         f'<span class="band-range">{lo}–{hi} Hz</span></div>'
                         f'<div class="band-opis">({OPISI[ime]})</div>'
                         f'<div class="band-val">{snaga[ime]:.1f} %</div></div>', unsafe_allow_html=True)
            y = signal_opsega(segment[0], fs, lo, hi)
            mini = go.Figure()
            mini.add_trace(go.Scatter(y=y, mode="lines", hoverinfo="skip",
                                      line=dict(width=6, color="rgba(34,211,238,0.18)")))
            mini.add_trace(go.Scatter(y=y, mode="lines", hoverinfo="skip", line=dict(width=1.5, color="#22D3EE")))
            mini.update_xaxes(visible=False)
            mini.update_yaxes(visible=False)
            mini.update_layout(height=90, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            kol.plotly_chart(mini, key=f"mini_{ime}")
        st.caption("Veliki broj je udio snage tog opsega u prozoru koji gledaš (0,5–40 Hz, prosjek izabranih kanala). "
                   "Linija je signal prvog izabranog kanala u tom opsegu. Gama je ograničena filterom na 40 Hz. "
                   "Tekst u zagradi je gruba, opšta veza opsega sa stanjem i ne tumači konkretan snimak.")
        st.download_button("Preuzmi opsege prozora (CSV)",
                           csv_tekst(["opseg", "od_hz", "do_hz", "udio_snage_procenat"],
                                     [[ime, lo, hi, f"{snaga[ime]:.3f}"] for ime, (lo, hi) in BANDOVI.items()]),
                           file_name=f"{osnova}_opsezi.csv", mime="text/csv")
        izlaz = io.StringIO()
        np.savetxt(izlaz, np.column_stack([t, segment.T]), delimiter=",", fmt="%.4f", comments="",
                   header=",".join(["vrijeme_s"] + list(izabrani)))
        st.download_button("Preuzmi isječak signala (CSV, µV)", izlaz.getvalue(),
                           file_name=f"{osnova}_isjecak.csv", mime="text/csv")

with tab_poredjenje:
    if not napadi:
        st.info("Ovaj snimak nema označen napad, pa nema šta da se poredi. Izaberi snimak sa napadom.")
    else:
        p0, k0 = napadi[0]
        prije_seg = podaci[indeksi, int(max(0, p0 - 30) * fs):int(p0 * fs)]
        tokom_seg = podaci[indeksi, int(p0 * fs):int(k0 * fs)]
        if prije_seg.shape[1] < 64 or tokom_seg.shape[1] < 64:
            st.info("Premalo signala prije ili tokom napada za poređenje.")
        else:
            a, b = snaga_po_opsezima(prije_seg, fs), snaga_po_opsezima(tokom_seg, fs)
            oznake = [f"{i}<br>({OPISI[i]})" for i in BANDOVI]
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(name="30 s prije napada", x=oznake, y=[a[i] for i in BANDOVI],
                                  marker_color="#22D3EE", text=[f"{a[i]:.1f}" for i in BANDOVI],
                                  textposition="outside"))
            fig2.add_trace(go.Bar(name="Tokom napada", x=oznake, y=[b[i] for i in BANDOVI],
                                  marker_color="#EF4444", text=[f"{b[i]:.1f}" for i in BANDOVI],
                                  textposition="outside"))
            fig2.update_layout(barmode="group", template="plotly_dark", height=380,
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               yaxis_title="Udio snage (%)", legend=dict(orientation="h", y=1.12),
                               margin=dict(l=60, r=20, t=40, b=40),
                               font=dict(family="Fira Sans, sans-serif", color="#CBD5E1"))
            st.plotly_chart(fig2)
            razlika = {i: b[i] - a[i] for i in BANDOVI}
            naj = max(razlika, key=lambda i: abs(razlika[i]))
            st.success(f"Najveća razlika prije i tokom napada je u opsegu {naj}: {razlika[naj]:+.1f} procentnih poena.")
            st.caption("Poređenje prvog napada u snimku na izabranim kanalima. Ovo je jednostavan opis signala, "
                       "a ne dijagnoza, i ne mora biti isto na svakom snimku.")
            st.download_button("Preuzmi poređenje (CSV)",
                               csv_tekst(["opseg", "prije_napada_procenat", "tokom_napada_procenat", "razlika"],
                                         [[i, f"{a[i]:.3f}", f"{b[i]:.3f}", f"{razlika[i]:.3f}"] for i in BANDOVI]),
                               file_name=f"{osnova}_poredjenje.csv", mime="text/csv")


# --- Animacije (GSAP + ScrollTrigger) -----------------------------------------
# Skripta se učitava u nevidljivom okviru, a animira elemente stranice. Poštuje "reduced motion".
GSAP_SKRIPTA = """
<script>
(function () {
  var P = window.parent, D = P.document;
  function ucitaj(src) {
    return new Promise(function (resolve, reject) {
      var s = D.createElement("script");
      s.src = src; s.onload = resolve; s.onerror = reject;
      D.head.appendChild(s);
    });
  }
  async function pokreni() {
    if (!P.gsap) await ucitaj("https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/gsap.min.js");
    if (!P.ScrollTrigger) await ucitaj("https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/ScrollTrigger.min.js");
    var gsap = P.gsap, ScrollTrigger = P.ScrollTrigger;
    gsap.registerPlugin(ScrollTrigger);
    ScrollTrigger.getAll().forEach(function (t) { t.kill(); });

    var scroller = null;
    ['[data-testid="stMain"]', 'section.main', '.main'].forEach(function (sel) {
      var el = D.querySelector(sel);
      if (!scroller && el && el.scrollHeight > el.clientHeight + 5) scroller = el;
    });

    var kartice = ['div[data-testid="stMetric"]', 'div[data-testid="stPlotlyChart"]',
                   'div[data-testid="stAlert"]'].join(",");

    var mm = gsap.matchMedia();
    mm.add("(prefers-reduced-motion: no-preference)", function () {
      if (!P.__heroGotov) {
        P.__heroGotov = true;
        gsap.timeline({ defaults: { ease: "power3.out" } })
          .from(".hero", { autoAlpha: 0, y: -24, duration: 0.8 })
          .from(".hero .badge, .hero h1, .hero p", { autoAlpha: 0, y: 14, duration: 0.6, stagger: 0.12 }, "-=0.4");
      }
      if (scroller) {
        gsap.set(kartice, { autoAlpha: 0, y: 40 });
        ScrollTrigger.batch(kartice, {
          scroller: scroller, start: "top 92%", once: true,
          onEnter: function (batch) {
            gsap.to(batch, { autoAlpha: 1, y: 0, duration: 0.7, stagger: 0.12,
                             ease: "power3.out", overwrite: true, clearProps: "transform" });
          }
        });
        ScrollTrigger.refresh();
      } else {
        gsap.from(kartice, { autoAlpha: 0, y: 40, duration: 0.7, stagger: 0.12,
                             ease: "power3.out", clearProps: "transform" });
      }
    });
  }
  pokreni().catch(function () {});
})();
</script>
"""
try:
    import streamlit.components.v1 as components
    components.html(GSAP_SKRIPTA, height=0)
except Exception:
    pass  # ako animacije ne rade, sajt radi normalno bez njih
