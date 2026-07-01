"""
app.py  (dashboard)

Dashboard simples (Flask) para testar o modelo de deteção acústica em tempo real.

Ao clicar no botão, grava alguns segundos do microfone, corre o modelo treinado
(acoustic_detection_1) e mostra no site se há presença de vespa asiática.
Tb permite testar um ficheiro .wav de data/audio/, para validar sem precisar
de uma vespa real à frente do microfone.

Corre:  python app.py
Abre:   http://127.0.0.1:5000
        http://raspberrypi.local:5000
        http://<IP-do-Pi>:5000
"""







import os
import sys
import io
import base64

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify

SRC_DIR = os.path.dirname(os.path.abspath(__file__))   # dashboard/src
DASHBOARD_DIR = os.path.dirname(SRC_DIR)               # dashboard
PROJECT_ROOT = os.path.dirname(DASHBOARD_DIR)          # multimodal_model
PROJECT_ROOT = os.path.dirname(DASHBOARD_DIR)
MODULE_DIR = os.path.join(PROJECT_ROOT, "acoustic_detection", "acoustic_detection_1")
SRC = os.path.join(MODULE_DIR, "src")
MODELS = os.path.join(MODULE_DIR, "models")
DATA_AUDIO = os.path.join(PROJECT_ROOT, "data", "audio")

# importar o núcleo do módulo acústico (sem reescrever)
sys.path.insert(0, SRC)
import two_dft as tdft_module
from masking import in_polygon   # reutiliza o ponto-em-polígono do módulo

# o nome da função pode ser two_dft ou two_d_ft conforme a tua versão
if hasattr(tdft_module, "two_dft"):
    TWO_DFT = tdft_module.two_dft
else:
    TWO_DFT = tdft_module.two_d_ft
CROP = tdft_module.CROP
SR = tdft_module.SR
MF = tdft_module.MF
TR = tdft_module.TR

HORNET = "asian_hornet"   # nome da classe da vespa

app = Flask(__name__)
_model = None             # modelo carregado uma vez (cache)


# Carrega o modelo treinado (dfa + máscaras) uma única vez.
# Devolve um dicionário com as imagens discriminantes, as máscaras e os nomes.
def load_model():
    global _model
    if _model is not None:
        return _model

    dfa = np.load(os.path.join(MODELS, "dfa_model.npz"), allow_pickle=True)
    masks_file = np.load(os.path.join(MODELS, "masks.npz"), allow_pickle=True)

    # nomes das classes vêm das chaves poly_<classe> das máscaras
    class_names = []
    for key in masks_file.files:
        if key.startswith("poly_"):
            class_names.append(key[len("poly_"):])

    masks = {}
    for name in class_names:
        masks[name] = masks_file["poly_" + name]

    _model = {
        "new_dfa": dfa["new_dfa"],
        "new_dfa2": dfa["new_dfa2"],
        "masks": masks,
        "names": class_names,
    }
    return _model


# Corre o modelo num sinal: desliza 1 s, calcula o score DF e classifica.
# Devolve um dicionário com o resultado e o gráfico (base64).
def detect_signal(signal):
    model = load_model()
    spectrum_1 = model["new_dfa"].flatten(order="F")
    spectrum_2 = model["new_dfa2"].flatten(order="F")
    window_length = round(SR)

    df_x = []
    df_y = []
    last_start = len(signal) - window_length
    for start in range(0, last_start, window_length):
        section = signal[start:start + window_length]
        _, two_d_transform, _ = TWO_DFT(section, MF, TR, SR)
        cropped = np.abs(two_d_transform[CROP, :])
        scaled = cropped / cropped[:, 0].max()
        vector = scaled.flatten(order="F")
        df_x.append(vector @ spectrum_1)
        df_y.append(vector @ spectrum_2)
    df_x = np.array(df_x)
    df_y = np.array(df_y)

    labels = classify(df_x, df_y, model)

    counts = {}
    for name in model["names"]:
        counts[name] = int(np.sum(labels == name))
    counts["nenhuma"] = int(np.sum(labels == "nenhuma"))

    hornet_seconds = counts.get(HORNET, 0)
    plot = make_plot(df_x, df_y, labels, model)

    result = {
        "hornet_detected": hornet_seconds > 0,
        "hornet_seconds": hornet_seconds,
        "total_seconds": int(len(labels)),
        "counts": counts,
        "plot": plot,
    }
    return result


# Classifica cada segundo: fica numa classe só se cair numa única máscara.
def classify(df_x, df_y, model):
    inside = {}
    for name in model["names"]:
        inside[name] = in_polygon(df_x, df_y, model["masks"][name])

    labels = []
    for index in range(len(df_x)):
        hit_classes = []
        for name in model["names"]:
            if inside[name][index]:
                hit_classes.append(name)
        if len(hit_classes) == 1:
            labels.append(hit_classes[0])
        else:
            labels.append("nenhuma")
    labels = np.array(labels)
    return labels


# Desenha as máscaras e os pontos de teste; devolve a imagem em base64.
def make_plot(df_x, df_y, labels, model):
    palette = ["red", "blue", "black", "cyan", "orange", "green", "magenta"]

    figure, axis = plt.subplots(figsize=(6, 5))
    for index in range(len(model["names"])):
        name = model["names"][index]
        polygon = model["masks"][name]
        if len(polygon) < 3:
            continue
        closed = np.vstack([polygon, polygon[0]])
        axis.plot(closed[:, 0], closed[:, 1],
                  color=palette[index % len(palette)], lw=1, alpha=0.6)

    for index in range(len(model["names"])):
        name = model["names"][index]
        selected = labels == name
        if selected.any():
            axis.scatter(df_x[selected], df_y[selected], marker="*", s=70,
                         color=palette[index % len(palette)], edgecolor="k",
                         linewidth=0.3, label=name)
    selected = labels == "nenhuma"
    if selected.any():
        axis.scatter(df_x[selected], df_y[selected], marker="*", s=70,
                     color="lightgray", edgecolor="k", linewidth=0.3,
                     label="nenhuma")

    axis.set(xlabel="DF score 1", ylabel="DF score 2", title="Deteção nas máscaras")
    axis.legend(fontsize=8)
    axis.grid(True)
    figure.tight_layout()

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110)
    plt.close(figure)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("ascii")
    image_uri = "data:image/png;base64," + encoded
    return image_uri


# Grava segundos do microfone a 48 kHz.
def record_microphone(seconds):
    import sounddevice as sd   # importado aqui para a app arrancar sem hardware
    frames = int(seconds * SR)
    recording = sd.rec(frames, samplerate=SR, channels=1, dtype="float64")
    sd.wait()
    signal = recording[:, 0]
    return signal


# Lê um ficheiro .wav de data/audio/ 
def load_wav(filename):
    import soundfile as sf
    import scipy.signal
    path = os.path.join(DATA_AUDIO, filename)
    data, sr = sf.read(path, always_2d=True)
    signal = data[:, 0].astype(np.float64)
    if sr != SR:
        new_length = int(round(len(signal) * SR / sr))
        signal = scipy.signal.resample(signal, new_length)
    return signal


# Página principal.
@app.route("/")
def index():
    page = render_template("index.html")
    return page


# Recebe o pedido de deteção (microfone ou ficheiro) e devolve o resultado.
@app.route("/detect", methods=["POST"])
def detect():
    data = request.get_json()
    mode = data.get("mode", "mic")

    if mode == "file":
        filename = data.get("filename", "")
        try:
            signal = load_wav(filename)
        except Exception as error:
            return jsonify({"error": f"Não consegui ler '{filename}': {error}"})
    else:
        seconds = float(data.get("seconds", 5))
        try:
            signal = record_microphone(seconds)
        except Exception as error:
            return jsonify({"error": f"Falha a gravar do microfone: {error}"})

    try:
        result = detect_signal(signal)
    except Exception as error:
        return jsonify({"error": f"Falha na deteção: {error}"})
    return jsonify(result)


if __name__ == "__main__":
    #app.run(debug=True, port=5000)
    app.run(host="0.0.0.0", port=5000)
