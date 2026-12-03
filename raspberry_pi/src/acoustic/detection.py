import os

import numpy as np

from config import ACOUSTIC_MODEL_DIR
from acoustic.two_dft import two_dft, CROP
from acoustic.masking_infer import in_polygon, CLASSES


# Carrega o modelo DFA (as duas imagens discriminantes ja projetadas em
# vetor, e o vetor medio usado para centrar os dados) e as mascaras de
# cada classe. So deve ser chamado uma vez, no arranque do worker.
def load_model():
    dfa_path = os.path.join(ACOUSTIC_MODEL_DIR, "dfa_model.npz")
    masks_path = os.path.join(ACOUSTIC_MODEL_DIR, "masks.npz")

    dfa_data = np.load(dfa_path, allow_pickle=True)
    masks_data = np.load(masks_path, allow_pickle=True)

    masks = {}
    for class_name in CLASSES:
        masks[class_name] = masks_data["poly_" + class_name]

    model = {
        "spectrum_1": dfa_data["dfa_spec1"],
        "spectrum_2": dfa_data["dfa_spec2"],
        "mean_vector": dfa_data["mean_vector"],
        "masks": masks,
    }
    return model


# Classifica 1 segundo de audio (signal com sample_rate amostras).
# Mesma logica do detect.py: calcula a 2DFT, normaliza pela amplitude
# DC, projeta nas duas imagens discriminantes, e testa em que mascara
# o ponto (df_x, df_y) cai.
# Devolve a classe prevista ("asian_hornet", "bee", "winter", "summer"
# ou "other", se nao cair numa unica mascara), as coordenadas DF, e uma
# confianca aproximada em % (so' preenchida quando label="asian_hornet",
# None caso contrario -- ver _mask_confidence).
def classify_window(signal, sample_rate, model):
    _, two_d_transform, _ = two_dft(signal, sr=sample_rate)

    cropped = np.abs(two_d_transform[CROP, :])
    dc_full_max = np.abs(two_d_transform[:, 0]).max()
    scaled = cropped / dc_full_max

    vector = scaled.flatten(order="F")
    vector_centered = vector - model["mean_vector"]

    df_x = vector_centered @ model["spectrum_1"]
    df_y = vector_centered @ model["spectrum_2"]

    hit_classes = []
    for class_name in CLASSES:
        polygon = model["masks"][class_name]
        is_inside = in_polygon([df_x], [df_y], polygon)[0]
        if is_inside:
            hit_classes.append(class_name)

    if len(hit_classes) == 1:
        label = hit_classes[0]
    else:
        label = "other"

    confidence_pct = None
    if label == "asian_hornet":
        confidence_pct = _mask_confidence(df_x, df_y, model["masks"]["asian_hornet"])

    return label, df_x, df_y, confidence_pct


# Confianca aproximada, so' faz sentido dentro da classe ja atribuida:
# quanto mais perto do centro da mascara, mais "tipico" o som foi;
# quanto mais perto do limite, mais marginal a classificacao. Nao e'
# uma probabilidade real (o modelo nao da' isso), so' uma referencia
# relativa dentro da propria mascara.
def _mask_confidence(point_x, point_y, polygon):
    centroid = polygon.mean(axis=0)
    vertex_distances = np.sqrt(((polygon - centroid) ** 2).sum(axis=1))
    max_radius = vertex_distances.max()

    if max_radius <= 0:
        return 100.0

    point_distance = np.sqrt((point_x - centroid[0]) ** 2 + (point_y - centroid[1]) ** 2)
    confidence = max(0.0, min(1.0, 1 - point_distance / max_radius))

    return confidence * 100
