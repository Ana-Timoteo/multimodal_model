"""
train_rf.py — Random Forest para detecção de Vespa velutina
Features PSD (Herrera et al. 2023) | 3 classes: vespa / abelha / fundo

Fluxo:
  1. Carrega psd_features.csv de train/ e test/
  2. StandardScaler fitado APENAS no treino
  3. Random Forest + CV 10-fold no treino
  4. Avaliação final no teste
  5. Guarda modelo, scaler, matriz de confusão e gráfico de importância
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

# ── Configuração ──────────────────────────────────────────────────────────────
N_CLASSES = 3
CLASS_NAMES = ["V. velutina", "A. mellifera", "Fundo"]

LABEL_MAP = {"vespa": 0, "abelha": 1, "fundo": 2}

BASE = Path(__file__).resolve().parent.parent
FEAT_DIR = BASE / "data" / "features"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)

PSD_FEAT_NAMES = [
    "F1", "P1", "F2", "P2", "F3", "P3", "F4", "P4",
    "V1_f", "V1_p", "V2_f", "V2_p", "V3_f", "V3_p",
]


# ── I/O ───────────────────────────────────────────────────────────────────────

def _load(split: str) -> tuple:
    path = FEAT_DIR / split / "psd_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"Ficheiro não encontrado: {path}\nCorre features.py primeiro.")
    df = pd.read_csv(path)
    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].values.astype(int)
    return X, y


# ── Visualizações ─────────────────────────────────────────────────────────────

def _plot_confusion(cm: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=11)
    ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            color = "white" if cm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color=color, fontsize=12)
    ax.set_xlabel("Predito", fontsize=12)
    ax.set_ylabel("Real", fontsize=12)
    ax.set_title(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Guardada: {out_path.name}")


def _plot_importance(model: RandomForestClassifier) -> None:
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(range(len(imp)), imp[order], color="steelblue", edgecolor="white")
    ax.set_xticks(range(len(imp)))
    ax.set_xticklabels([PSD_FEAT_NAMES[i] for i in order], rotation=45, ha="right")
    ax.set_title("Feature Importance — Random Forest (PSD)", fontsize=13)
    ax.set_ylabel("Importância Média Decrescente")
    plt.tight_layout()
    out = MODELS_DIR / "rf_feature_importance.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Guardada: {out.name}")


# ── Pipeline principal ────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("A carregar features PSD...")
    X_train, y_train = _load("train")
    X_test, y_test = _load("test")
    print(f"  Treino : {X_train.shape}  | classes: {np.bincount(y_train)}")
    print(f"  Teste  : {X_test.shape}   | classes: {np.bincount(y_test)}")

    # StandardScaler fitado APENAS no treino
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )

    # Cross-validation 10-fold APENAS no treino
    print("\nCV 10-fold no treino...")
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_acc = cross_val_score(rf, X_tr, y_train, cv=cv, scoring="accuracy")
    cv_f1 = cross_val_score(rf, X_tr, y_train, cv=cv, scoring="f1_macro")
    print(f"  Accuracy : {cv_acc.mean():.3f} ± {cv_acc.std():.3f}")
    print(f"  F1-macro : {cv_f1.mean():.3f} ± {cv_f1.std():.3f}")

    # Treino final com todos os dados de treino
    rf.fit(X_tr, y_train)

    # Avaliação no conjunto de teste
    y_pred = rf.predict(X_te)
    print("\n── Classification Report (teste) ──────────────────────────────")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=3))

    # Detecção de vespa: precision / recall individuais
    proba = rf.predict_proba(X_te)
    vespa_conf = proba[:, 0]
    print(f"Confiança média nas amostras de vespa: "
          f"{vespa_conf[y_test == 0].mean():.3f}")

    # Matriz de confusão normalizada
    cm = confusion_matrix(y_test, y_pred, normalize="true")
    _plot_confusion(
        cm,
        title="Matriz de Confusão Normalizada — RF (PSD)",
        out_path=MODELS_DIR / "rf_confusion_matrix.png",
    )

    # Importância das features
    _plot_importance(rf)

    # Guardar artefactos
    joblib.dump(rf, MODELS_DIR / "rf_vespa.joblib")
    joblib.dump(scaler, MODELS_DIR / "rf_scaler.joblib")
    print(f"\nModelo guardado em {MODELS_DIR / 'rf_vespa.joblib'}")
    print(f"Scaler guardado em {MODELS_DIR / 'rf_scaler.joblib'}")
