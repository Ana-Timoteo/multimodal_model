"""
detect.py

Testa uma gravação: desliza 1 s, calcula o score DF (CCP) de cada segundo e
classifica por ponto-em-polígono.

`CCP.m` + `test_recordings.m`.

Dado o modelo treinado (dfa_model.npz + masks.npz), testa uma gravação:
  1) Desliza uma janela de 1 s (salto de 1 s, como increment_shift=round(S_R*1)).
  2) Para cada segundo: 2DFT -> corta linhas 4:60 -> normaliza pela amplitude
     (max da coluna 0 da 2DFT CORTADA, fiel ao CCP.m) -> produto interno (CCP)
     com cada imagem discriminante -> (df_x, df_y).
  3) Classifica cada ponto por ponto-em-polígono nas 4 máscaras.
  4) Decisão final: há vespa se algum segundo cair (só) na máscara da vespa.

Uso:
    python detect.py "audio/29-06-23.wav"
    python detect.py "audio/29-06-23.wav" --periodos periodos.csv
    python detect.py "audio/29-06-23.wav" --start 906 --end 915

Lê:    resultados/dfa_model.npz, resultados/masks.npz
Grava: resultados/fig_<nome>.png
"""

import os
import csv
import argparse
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from two_dft import two_dft, CROP, SR, MF, TR
from masking import in_polygon, CLASSES

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
os.makedirs(RESULTS, exist_ok=True)

MIN_VESPA = 1   # nº mín. de segundos de vespa p/ período contar como positivo


"""Desliza 1 s e devolve df_x, df_y por segundo (fiel ao CCP.m)."""
def ccp_scores(signal, sr, new_dfa, new_dfa2):
    """df_x, df_y e tempo (s) de cada janela de 1 s (salto de 1 s)."""
    spec1 = new_dfa.flatten(order="F")
    spec2 = new_dfa2.flatten(order="F")
    win = round(sr)
    dfx, dfy, t = [], [], []
    for i in range(0, len(signal) - win, win):
        _, tdft, _ = two_dft(signal[i:i + win], MF, TR, sr)
        tdft_c = np.abs(tdft[CROP, :])
        v = (tdft_c / tdft_c[:, 0].max()).flatten(order="F")
        dfx.append(v @ spec1); dfy.append(v @ spec2); t.append(i / sr)
    return np.array(dfx), np.array(dfy), np.array(t)


def classify(dfx, dfy, masks):
    """Classe de cada ponto: só se cair numa única máscara."""
    inside = {c: in_polygon(dfx, dfy, masks[c]) for c in CLASSES}
    out = []
    for i in range(len(dfx)):
        hits = [c for c in CLASSES if inside[c][i]]
        out.append(hits[0] if len(hits) == 1 else "nenhuma")
    return np.array(out)


def events(labels):
    """Comprimentos das corridas consecutivas de 'vespa'."""
    runs, n = [], 0
    for lab in labels:
        if lab == "vespa":
            n += 1
        else:
            if n:
                runs.append(n)
            n = 0
    if n:
        runs.append(n)
    return runs


def period_report(t, labels, csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    print(f"\n{'rotulo':18s} {'janela(s)':14s} {'verdade':9s} {'detetada':9s} {'vespa_s':8s} match")
    print("-" * 70)
    ok = 0
    for r in rows:
        a, b, pres = float(r["start"]), float(r["end"]), int(r["presente"])
        vespa_s = int(np.sum(labels[(t >= a) & (t < b)] == "vespa"))
        det = vespa_s >= MIN_VESPA
        match = det == bool(pres); ok += match
        print(f"{(r.get('rotulo') or f'{a:.0f}-{b:.0f}')[:18]:18s} "
              f"{f'{a:.0f}-{b:.0f}':14s} {('vespa' if pres else 'sem vespa'):9s} "
              f"{('sim' if det else 'nao'):9s} {vespa_s:<8d} {'OK' if match else 'X'}")
    print("-" * 70)
    print(f"Exatidão por período: {ok}/{len(rows)} ({100 * ok / len(rows):.1f}%)")


def run(wav, start=None, end=None, periodos=None):
    sig, sr = sf.read(wav, always_2d=True)
    sig = sig[:, 0].astype(np.float64)
    offset = start or 0.0
    if start is not None:
        sig = sig[int(start * sr):int(end * sr) if end else len(sig)]

    m = np.load(os.path.join(RESULTS, "dfa_model.npz"), allow_pickle=True)
    mk = np.load(os.path.join(RESULTS, "masks.npz"), allow_pickle=True)
    masks = {c: mk[f"poly_{c}"] for c in CLASSES}

    dfx, dfy, t = ccp_scores(sig, sr, m["new_dfa"], m["new_dfa2"])
    t = t + offset
    labels = classify(dfx, dfy, masks)

    print(f"\nsegundos analisados: {len(labels)}")
    for c in CLASSES + ["nenhuma"]:
        print(f"  {c:8s}: {int(np.sum(labels == c)):4d} s")
    runs = events(labels)
    print(f"\neventos de vespa: {len(runs)}" + (f" | maior = {max(runs)} s" if runs else ""))
    n = int(np.sum(labels == "vespa"))
    print(f">>> VESPA {'DETETADA' if n else 'NÃO detetada'} ({n} s)")

    if periodos:
        period_report(t, labels, periodos)
    graphic(dfx, dfy, labels, masks, wav)
    return dfx, dfy, labels


def graphic(dfx, dfy, labels, masks, wav):
    edge = {"vespa": "red", "abelha": "blue", "inverno": "black", "verao": "cyan"}
    cor = {"vespa": "red", "abelha": "blue", "inverno": "gray",
           "verao": "cyan", "nenhuma": "lightgray"}
    fig, ax = plt.subplots(figsize=(8, 7))
    for c in CLASSES:
        p = np.vstack([masks[c], masks[c][0]])
        ax.plot(p[:, 0], p[:, 1], color=edge[c], lw=1, alpha=.6)
    for c, col in cor.items():
        sel = labels == c
        if sel.any():
            ax.scatter(dfx[sel], dfy[sel], marker="*", s=90, color=col,
                       edgecolor="k", linewidth=.3, label=f"teste: {c}")
    ax.set(xlabel="DF score 1", ylabel="DF score 2", title="Deteção nas máscaras")
    ax.legend(); ax.grid(True)
    name = os.path.splitext(os.path.basename(wav))[0]
    out = os.path.join(RESULTS, f"fig_{name}.png")
    fig.tight_layout(); fig.savefig(out, dpi=130)
    print(f"figura guardada em {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--periodos")
    a = ap.parse_args()
    run(a.wav, a.start, a.end, a.periodos)
