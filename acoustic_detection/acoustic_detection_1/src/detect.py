"""
detect.py

Runs detection on a WAV recording: slides a 1-second window, computes the
DF score (CCP) for each second, and classifies by point-in-polygon.

Reads:  models/dfa_model.npz, models/masks.npz
Writes: results/fig_<name>.png
        results/predictions_<name>.csv               (full recording, with --export)
        results/predictions_<name>_seg_<s>-<e>.csv   (segment, with --export --start/--end)

Usage:
    python detect.py <wav_file>
    python detect.py <wav_file> --export
    python detect.py <wav_file> --start 60 --end 120
    python detect.py <wav_file> --start 60 --end 120 --export

Arguments:
    wav_file        Name of the WAV file inside data/audio/ (e.g. 29-06-23.wav)
    --export        Save per-second predictions to results/
                    Required before running evaluate.py
    --start <s>     Start time in seconds (analyse only a segment of the recording)
    --end   <s>     End time in seconds (used together with --start)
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

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(SRC_DIR)
PROJECT_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))
DATA_AUDIO = os.path.join(PROJECT_ROOT, "data", "audio")
RESULTS = os.path.join(MODULE_DIR, "results")
MODELS = os.path.join(MODULE_DIR, "models")
os.makedirs(RESULTS, exist_ok=True)


# Desliza uma janela de 1 s (salto de 1 s) e calcula o score DF de cada segundo.
# Devolve as coordenadas DF (df_x, df_y) e o tempo (s) de cada janela.
## ADD mean_vector
def ccp_scores(signal, sr, new_dfa, new_dfa2,mean_vector):
    spectrum_1 = new_dfa.flatten(order="F") # transforma a matriz 2D em vetor 1D 
    spectrum_2 = new_dfa2.flatten(order="F") # 2D -> 1D imagem para vetor
    window_length = round(sr) # sr 48000 amostras = 1 segundo

    df_x = []
    df_y = []
    times = []
    last_start = len(signal) - window_length
    for start in range(0, last_start, window_length):
        section = signal[start:start + window_length]
        _, two_d_transform, _ = two_dft(section, MF, TR, sr)

        cropped = np.abs(two_d_transform[CROP, :]) # corta a 2DFT para frequências 75..1475 Hz
        dc_full_max = np.abs(two_d_transform[:, 0]).max()   # max da coluna DC COMPLETA
        scaled = cropped / dc_full_max # para ser relativo e n depender força do sinal

        # add change
        # vector = scaled.flatten(order="F")
        # df_x.append(vector @ spectrum_1)
        # df_y.append(vector @ spectrum_2)
        # times.append(start / sr)

        vector = scaled.flatten(order="F") # 2D -> 1D
        vector_centered = vector - mean_vector

        df_x.append(vector_centered @ spectrum_1)  # (n_freq, n_frames)
        df_y.append(vector_centered @ spectrum_2) # (n_freq, n_rep)
        times.append(start / sr)

    df_x = np.array(df_x)
    df_y = np.array(df_y)
    times = np.array(times)
    return df_x, df_y, times


# Classifica cada ponto: fica numa classe só se cair numa única máscara.
# Pontos fora de todas as máscaras ou em múltiplas são classificados como "other".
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


# Grava as previsões por segundo num CSV para uso posterior em evaluate.py.
# Cada linha corresponde a um segundo do áudio: tempo, coordenadas DF e classe prevista.
def save_predictions(df_x, df_y, times, labels, file_path):
    with open(file_path, "w", newline="", encoding="utf-8") as file_obj:
        writer = csv.writer(file_obj)
        writer.writerow(["time_s", "df1", "df2", "predicted_class", "hornet_detected"])
        for i in range(len(times)):
            if labels[i] == "asian_hornet":
                hornet_flag = 1
            else:
                hornet_flag = 0
            writer.writerow([
                f"{times[i]:.3f}",
                f"{df_x[i]:.6f}",
                f"{df_y[i]:.6f}",
                labels[i],
                hornet_flag,
            ])
    print(f"Predictions saved to {file_path}")


# Analisa uma gravação: calcula scores DF, classifica e imprime o resumo por segundo.
# Devolve as coordenadas DF e os rótulos classificados.
def run(wav_path, start=None, end=None, export=False):
    wav_path = os.path.join(DATA_AUDIO, wav_path)
    audio_name = os.path.splitext(os.path.basename(wav_path))[0]
    data, sr = sf.read(wav_path, always_2d=True)

    signal = data[:, 0].astype(np.float64)

    # usar o segmento do áudio se start/end forem fornecidos
    offset = 0.0
    if start is not None:
        offset = float(start)
        low = int(start * sr)
        if end is not None:
            high = int(end * sr)
        else:
            high = len(signal)
        signal = signal[low:high]

    # carregar o modelo DFA e as máscaras das classes
    model = np.load(os.path.join(MODELS, "dfa_model.npz"), allow_pickle=True)
    masks_file = np.load(os.path.join(MODELS, "masks.npz"), allow_pickle=True)

    # criar dic
    masks = {}
    for class_name in CLASSES:
        masks[class_name] = masks_file["poly_" + class_name]

    # audio -> 2DFT -> scores DF -> classifica
    ## ADD mean_vector
    df_x, df_y, times = ccp_scores(signal, sr, model["new_dfa"], model["new_dfa2"], model["mean_vector"])
    times = times + offset
    labels = classify(df_x, df_y, masks)

    # cada ponto recebe uma classe 
    print(f"Seconds analyzed: {len(labels)}")
    for class_name in CLASSES + ["other"]:
        count = int(np.sum(labels == class_name))
        print(f"  {class_name}: {count} s")

    plot_detection(df_x, df_y, labels, masks, wav_path)

    if export:
        # construir o sufixo de segmento se foi analisado apenas um intervalo
        if start is not None and end is not None:
            segment_suffix = f"_seg_{int(start)}-{int(end)}"
        elif start is not None:
            segment_suffix = f"_seg_{int(start)}-end"
        else:
            segment_suffix = ""
        predictions_file_path = os.path.join(RESULTS, f"predictions_{audio_name}{segment_suffix}.csv")
        save_predictions(df_x, df_y, times, labels, predictions_file_path)

    return df_x, df_y, labels


# Desenha os pontos de teste projetados sobre as máscaras das classes.
def plot_detection(df_x, df_y, labels, masks, wav_path):
    edge_color = {"asian_hornet": "red", "bee": "blue",
                  "winter": "black", "summer": "cyan"}
    point_color = {"asian_hornet": "red", "bee": "blue", "winter": "gray",
                   "summer": "cyan", "other": "lightgray"}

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
                         linewidth=0.3, label=f"test: {class_name}")

    axis.set(xlabel="DF score 1", ylabel="DF score 2",
             title="Detection result")
    axis.legend()
    axis.grid(True)

    name = os.path.splitext(os.path.basename(wav_path))[0]
    out_path = os.path.join(RESULTS, f"fig_{name}.png")
    figure.tight_layout()
    figure.savefig(out_path, dpi=130)
    print(f"Figure saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Asian hornet detection on a WAV recording."
    )
    parser.add_argument(
        "wav",
        help="Name of the WAV file inside data/audio/ (e.g. 29-06-23.wav)",
    )
    parser.add_argument(
        "--start",
        type=float,
        help="Start time in seconds (analyse only a segment of the recording)",
    )
    parser.add_argument(
        "--end",
        type=float,
        help="End time in seconds (used together with --start)",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Save per-second predictions to results/predictions_<name>.csv",
    )
    args = parser.parse_args()
    run(args.wav, args.start, args.end, args.export)
