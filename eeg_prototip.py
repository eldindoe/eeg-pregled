"""
Prototip: učitavanje CHB-MIT EEG snimka, čitanje anotacija napada i prikaz signala.

Pokretanje:
    pip install mne matplotlib numpy
    python eeg_prototip.py

Skripta radi četiri koraka (isto ćeš objašnjavati u videu):
    1. pribavljanje podataka (EDF snimak + summary fajl sa anotacijama)
    2. čitanje anotacija napada iz summary fajla
    3. obrada signala (učitavanje u MNE, filtriranje)
    4. prikaz signala sa označenim intervalom napada
"""
import re
import shutil
import ssl
import urllib.request
from pathlib import Path

import certifi

import matplotlib.pyplot as plt
import mne

# --- Podešavanja (možeš mijenjati) -------------------------------------------
PACIJENT = "chb01"
SNIMAK = "chb01_03.edf"          # snimak za koji pogledaj da li summary fajl navodi napad
BAZA_URL = "https://physionet.org/files/chbmit/1.0.0"
FOLDER = Path("podaci")           # ovdje se čuvaju preuzeti fajlovi
BROJ_KANALA = 4                   # koliko kanala prikazujemo
MARGINA_S = 30                    # koliko sekundi prije/poslije napada prikazujemo
FILTER_OD, FILTER_DO = 0.5, 40.0  # propusnik opsega u Hz
# -----------------------------------------------------------------------------


def preuzmi(ime_fajla: str) -> Path:
    """Preuzima fajl sa PhysioNet-a ako već nije na disku. Pacijent se čita iz imena fajla (npr. chb01_03.edf)."""
    FOLDER.mkdir(exist_ok=True)
    putanja = FOLDER / ime_fajla
    if putanja.exists():
        return putanja
    pacijent = re.match(r"chb\d+", ime_fajla).group(0)
    url = f"{BAZA_URL}/{pacijent}/{ime_fajla}"
    print(f"Preuzimam {url} ...")
    try:
        # certifi daje sertifikate, jer ih Python na Macu često nema (SSL greška)
        kontekst = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, context=kontekst) as odgovor, open(putanja, "wb") as izlaz:
            shutil.copyfileobj(odgovor, izlaz)
    except Exception as greska:
        putanja.unlink(missing_ok=True)
        raise SystemExit(
            f"Preuzimanje nije uspjelo ({greska}).\n"
            f"Preuzmi fajl ručno sa PhysioNet stranice skupa CHB-MIT i stavi ga u folder '{FOLDER}'."
        )
    return putanja


def procitaj_napade(summary_tekst: str, snimak: str):
    """Iz summary fajla vraća listu (početak_s, kraj_s) napada za zadati snimak."""
    napadi, trenutni, pocetak = [], None, None
    for linija in summary_tekst.splitlines():
        m = re.match(r"\s*File Name:\s*(\S+)", linija)
        if m:
            trenutni, pocetak = m.group(1), None
            continue
        if trenutni != snimak:
            continue
        m = re.match(r"\s*Seizure(?: \d+)? Start Time:\s*(\d+)", linija)
        if m:
            pocetak = int(m.group(1))
            continue
        m = re.match(r"\s*Seizure(?: \d+)? End Time:\s*(\d+)", linija)
        if m and pocetak is not None:
            napadi.append((pocetak, int(m.group(1))))
            pocetak = None
    return napadi


def obradi(putanja_edf: Path) -> mne.io.BaseRaw:
    """Učitava EDF snimak i primjenjuje propusnik opsega."""
    raw = mne.io.read_raw_edf(putanja_edf, preload=True, verbose="ERROR")
    raw.filter(FILTER_OD, FILTER_DO, verbose="ERROR")
    return raw


def nacrtaj(raw, napadi, naslov, izlaz="prvi_grafik.png"):
    """Crta prvih nekoliko kanala oko prvog napada (ili prvih 60 s ako napada nema)."""
    fs = raw.info["sfreq"]
    ukupno_s = raw.n_times / fs
    if napadi:
        od = max(0, napadi[0][0] - MARGINA_S)
        do = min(ukupno_s, napadi[0][1] + MARGINA_S)
    else:
        od, do = 0, min(60, ukupno_s)

    kanali = raw.ch_names[:BROJ_KANALA]
    podaci, vrijeme = raw[kanali, int(od * fs):int(do * fs)]
    podaci = podaci * 1e6  # volti -> mikrovolti

    razmak = float(abs(podaci).max()) * 1.5 or 1.0
    fig, osa = plt.subplots(figsize=(12, 5))
    for i, ime in enumerate(kanali):
        osa.plot(vrijeme, podaci[i] + i * razmak, linewidth=0.7)  # vrijeme je već u sekundama od početka snimka
    osa.set_yticks([i * razmak for i in range(len(kanali))])
    osa.set_yticklabels(kanali)
    for (p, k) in napadi:
        osa.axvspan(p, k, alpha=0.25, color="red", label="napad")
    osa.set_xlabel("Vrijeme (s)")
    osa.set_title(naslov)
    if napadi:
        osa.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(izlaz, dpi=150)
    print(f"Grafik sačuvan kao {izlaz}")
    plt.show()


def main():
    summary = preuzmi(f"{PACIJENT}-summary.txt")
    edf = preuzmi(SNIMAK)

    napadi = procitaj_napade(summary.read_text(encoding="utf-8", errors="ignore"), SNIMAK)
    print(f"Snimak {SNIMAK}: pronađeno napada: {len(napadi)} {napadi}")

    raw = obradi(edf)
    print(f"Kanala: {len(raw.ch_names)}, frekvencija uzorkovanja: {raw.info['sfreq']} Hz, "
          f"trajanje: {raw.n_times / raw.info['sfreq']:.0f} s")

    nacrtaj(raw, napadi, f"EEG snimak {SNIMAK} sa označenim intervalom napada")


if __name__ == "__main__":
    main()
