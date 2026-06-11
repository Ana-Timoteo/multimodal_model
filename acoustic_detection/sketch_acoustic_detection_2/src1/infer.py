"""
infer.py — Detecção em tempo real de Vespa velutina via microfone
Usa Random Forest com features PSD (Herrera et al. 2023)

Alertas:
  confiança > 0.70 → aviso de possível vespa
  confiança > 0.85 → alerta de vespa detetada!
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import sounddevice as sd

# ── Importa extractor de features ────────────────────────────────────────────
sys.path.append(str(Path(__file__).resolve().parent))
from features import psd_peak_valley_feature

# ── Configuração ──────────────────────────────────────────────────────────────
SR = 9603
N_SAMPLES = 1024          # 106.7 ms por bloco

VESPA_CLASS = 0           # índice no LABEL_MAP
CONF_ALERT = 0.70
CONF_HIGH = 0.85

BASE = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE / "models"

CLASS_NAMES = ["V. velutina", "A. mellifera", "Fundo"]


# ── Carregamento de modelos ───────────────────────────────────────────────────

def _load_models() -> tuple:
    rf_path = MODELS_DIR / "rf_vespa.joblib"
    sc_path = MODELS_DIR / "rf_scaler.joblib"

    if not rf_path.exists() or not sc_path.exists():
        print("[ERRO] Modelos não encontrados. Corre train_rf.py primeiro.")
        sys.exit(1)

    rf = joblib.load(rf_path)
    scaler = joblib.load(sc_path)
    print("Modelos carregados.")
    return rf, scaler


# ── Callback de stream ────────────────────────────────────────────────────────

def _make_callback(rf, scaler):
    """Devolve a função de callback já com os modelos em closure."""

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[stream] {status}", flush=True)

        y = indata[:, 0].copy()  # mono float32

        feat = psd_peak_valley_feature(y).reshape(1, -1)
        feat_sc = scaler.transform(feat)
        proba = rf.predict_proba(feat_sc)[0]
        pred = int(np.argmax(proba))
        conf = float(proba[pred])

        if pred == VESPA_CLASS and conf >= CONF_ALERT:
            if conf >= CONF_HIGH:
                print(
                    f"\n{'*'*52}\n"
                    f"*** VESPA VELUTINA DETETADA! *** confiança: {conf:.1%}\n"
                    f"{'*'*52}",
                    flush=True,
                )
            else:
                print(
                    f"[ALERTA] Possível vespa velutina  confiança: {conf:.1%}",
                    flush=True,
                )

    return callback


# ── Ponto de entrada ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    rf, scaler = _load_models()

    print(f"Stream de microfone: {SR} Hz, blocos de {N_SAMPLES} amostras ({N_SAMPLES/SR*1000:.0f} ms)")
    print("Ctrl+C para terminar.\n")

    callback = _make_callback(rf, scaler)

    try:
        with sd.InputStream(
            samplerate=SR,
            blocksize=N_SAMPLES,
            channels=1,
            dtype="float32",
            callback=callback,
        ):
            while True:
                sd.sleep(500)
    except KeyboardInterrupt:
        print("\nStream terminado.")
