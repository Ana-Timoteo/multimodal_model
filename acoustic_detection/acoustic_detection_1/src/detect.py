"""
detect.py

Testa uma gravação: desliza 1 s, calcula o score DF (CCP) de cada segundo e
classifica por ponto-em-polígono.

Relatório por segundo + eventos de vespa (sempre). Se passares --periodos
<csv> (colunas start,end,presente,rotulo), faz também a tabela por período,
comparável às Tabelas 1/2 do paper, com exatidão.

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

Lê:    results/dfa_model.npz, results/masks.npz
Grava: results/fig_<nome>.png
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

#RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
#os.makedirs(RESULTS, exist_ok=True)
#MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
#os.makedirs(MODELS, exist_ok=True)
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(SRC_DIR)
PROJECT_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))
DATA_AUDIO = os.path.join(PROJECT_ROOT, "data", "audio")
RESULTS = os.path.join(MODULE_DIR, "results")
MODELS = os.path.join(MODULE_DIR, "models")
TIMEFRAMES = os.path.join(MODULE_DIR, "data_timeframes")
os.makedirs(RESULTS, exist_ok=True)

MIN_HORNET = 1   # nº mínimo de segundos de vespa p/ um período contar como positivo
# 1 s é o mínimo para não ser um falso positivo ridículo, e é um valor razoável

# Desliza uma janela de 1 s (salto de 1 s) e calcula o score DF de cada segundo.
# Devolve as coordenadas DF (df_x, df_y) e o tempo (s) de cada janela.
def ccp_scores(signal, sr, new_dfa, new_dfa2):
    spectrum_1 = new_dfa.flatten(order="F")
    spectrum_2 = new_dfa2.flatten(order="F")
    window_length = round(sr)

    df_x = []
    df_y = []
    times = []
    last_start = len(signal) - window_length
    for start in range(0, last_start, window_length):
        section = signal[start:start + window_length]
        _, two_d_transform, _ = two_dft(section, MF, TR, sr)
        cropped = np.abs(two_d_transform[CROP, :])
        scaled = cropped / cropped[:, 0].max()
        vector = scaled.flatten(order="F")
        df_x.append(vector @ spectrum_1)
        df_y.append(vector @ spectrum_2)
        times.append(start / sr)

    df_x = np.array(df_x)
    df_y = np.array(df_y)
    times = np.array(times)
    return df_x, df_y, times


# Classifica cada ponto: fica numa classe só se cair numa única máscara.
# Devolve um array de rótulos (strings).
def classify(df_x, df_y, masks):
    inside = {}
    for class_name in CLASSES:
        inside[class_name] = in_polygon(df_x, df_y, masks[class_name])

    labels = []
    for index in range(len(df_x)):
        hit_classes = []
        for class_name in CLASSES:
            if inside[class_name][index]:
                hit_classes.append(class_name)
        if len(hit_classes) == 1:
            labels.append(hit_classes[0])
        else:
            labels.append("other")
    labels = np.array(labels)
    return labels


# Conta os comprimentos das corridas de segundos consecutivos de 'vespa'.
# Devolve a lista de comprimentos.
def hornet_events(labels):
    runs = []
    current = 0
    for label in labels:
        if label == "asian_hornet":
            current = current + 1
        else:
            if current > 0:
                runs.append(current)
            current = 0
    if current > 0:
        runs.append(current)
    return runs


# Lê um CSV de períodos e compara a deteção com a verdade conhecida.
# Imprime uma tabela ao estilo das Tabelas 1/2 e a exatidão por período.
def period_report(times, labels, csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))

    print(f"\n{'rotulo':18s} {'janela(s)':14s} {'verdade':9s} "
          f"{'detetada':9s} {'asian_hornet_s':8s} match")
    print("-" * 70)

    correct = 0
    for row in rows:
        start = float(row["start"])
        end = float(row["end"])
        present = int(row["presente"])

        in_period = (times >= start) & (times < end)
        hornet_seconds = int(np.sum(labels[in_period] == "asian_hornet"))
        detected = hornet_seconds >= MIN_HORNET
        is_match = detected == bool(present)
        if is_match:
            correct = correct + 1

        label = row.get("rotulo") or f"{start:.0f}-{end:.0f}"
        window_text = f"{start:.0f}-{end:.0f}"
        truth_text = "asian_hornet" if present else "without asian_hornet"
        detected_text = "sim" if detected else "no"
        match_text = "OK" if is_match else "X"
        print(f"{label[:18]:18s} {window_text:14s} {truth_text:9s} "
              f"{detected_text:9s} {hornet_seconds:<8d} {match_text}")

    accuracy = 100 * correct / len(rows)
    print("-" * 70)
    print(f"Exatidão por período: {correct}/{len(rows)} ({accuracy:.1f}%)")


# Analisa uma gravação: calcula scores DF, classifica e imprime os relatórios.
# Devolve as coordenadas DF e os rótulos.
def run(wav_path, start=None, end=None, periods_csv=None):
    #data, sr = sf.read(wav_path, always_2d=True)
    wav_path = os.path.join(DATA_AUDIO, wav_path)
    if periods_csv is not None:
        periods_csv = os.path.join(TIMEFRAMES, periods_csv)
    data, sr = sf.read(wav_path, always_2d=True)

    signal = data[:, 0].astype(np.float64)

    offset = 0.0
    if start is not None:
        offset = float(start)
        low = int(start * sr)
        if end is not None:
            high = int(end * sr)
        else:
            high = len(signal)
        signal = signal[low:high]

    #model = np.load(os.path.join(MODELS, "dfa_model.npz"), allow_pickle=True)
    #masks_file = np.load(os.path.join(MODELS, "masks.npz"), allow_pickle=True)
    model = np.load(os.path.join(MODELS, "dfa_model.npz"), allow_pickle=True)
    masks_file = np.load(os.path.join(MODELS, "masks.npz"), allow_pickle=True)

    masks = {}
    for class_name in CLASSES:
        masks[class_name] = masks_file["poly_" + class_name]

    df_x, df_y, times = ccp_scores(signal, sr, model["new_dfa"], model["new_dfa2"])
    times = times + offset
    labels = classify(df_x, df_y, masks)

    # relatório por segundo (sempre)
    print(f"\nsegundos analisados: {len(labels)}")
    for class_name in CLASSES + ["nenhuma"]:
        count = int(np.sum(labels == class_name))
        print(f"  {class_name:8s}: {count:4d} s")

    runs = hornet_events(labels)
    if len(runs) > 0:
        print(f"\neventos de asian_hornet: {len(runs)} | maior = {max(runs)} s")
    else:
        print(f"\neventos de asian_hornet: 0")

    total_hornet = int(np.sum(labels == "asian_hornet"))
    if total_hornet > 0:
        print(f">>> ASIAN HORNET detetada ({total_hornet} s)")
    else:
        print(f">>> ASIAN HORNET NÃO detetada ({total_hornet} s)")

    # relatório por período (Tabelas 1/2)
    if periods_csv is not None:
        period_report(times, labels, periods_csv)

    plot_detection(df_x, df_y, labels, masks, wav_path)
    return df_x, df_y, labels


# Desenha os pontos de teste projetados sobre as máscaras das classes.
def plot_detection(df_x, df_y, labels, masks, wav_path):
    edge_color = {"asian_hornet": "red", "bee": "blue",
                  "winter": "black", "summer": "cyan"}
    point_color = {"asian_hornet": "red", "bee": "blue", "winter": "gray",
                   "summer": "cyan", "nenhuma": "lightgray"}

    figure, axis = plt.subplots(figsize=(8, 7))

    # contorno de cada máscara
    for class_name in CLASSES:
        polygon = masks[class_name]
        closed = np.vstack([polygon, polygon[0]])
        axis.plot(closed[:, 0], closed[:, 1],
                  color=edge_color[class_name], lw=1, alpha=0.6)

    # pontos de teste, coloridos por classe atribuída
    for class_name in point_color:
        selected = labels == class_name
        if selected.any():
            axis.scatter(df_x[selected], df_y[selected], marker="*", s=90,
                         color=point_color[class_name], edgecolor="k",
                         linewidth=0.3, label=f"teste: {class_name}")

    axis.set(xlabel="DF score 1", ylabel="DF score 2",
             title="Deteção nas máscaras")
    axis.legend()
    axis.grid(True)

    name = os.path.splitext(os.path.basename(wav_path))[0]
    out_path = os.path.join(RESULTS, f"fig_{name}.png")
    figure.tight_layout()
    figure.savefig(out_path, dpi=130)
    print(f"figura guardada em {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    parser.add_argument("--periodos")
    args = parser.parse_args()
    run(args.wav, args.start, args.end, args.periodos)
