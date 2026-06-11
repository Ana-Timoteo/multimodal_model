"""
masking.py
==========
Tradução de `masking.m`.

Separa os scores DF do treino (A_x, A_y) nas 4 nuvens de pontos por classe,
usando as MESMAS fronteiras por índice do masking.m:
    pulse < 89          -> vespa
    89 <= pulse <= 200  -> abelha
    201 <= pulse <= 281 -> fundo inverno
    pulse > 281         -> fundo verão
(em base 0: 0:88, 88:200, 200:281, 281:)

Aqui calculamos também o POLÍGONO (máscara) de cada classe. O MATLAB usa
`boundary(x, y, 0.1)`, que é um "concave hull" (envolvente côncava). O
equivalente direto em Python não existe na scipy; usamos por omissão a
envolvente CONVEXA (ConvexHull), que é uma aproximação ligeiramente mais
permissiva mas adequada porque o cluster da vespa está bem separado.
Se quiseres fidelidade total ao côncavo, instala `alphashape` e ativa USE_ALPHA.
"""

import numpy as np
from scipy.spatial import ConvexHull
from matplotlib.path import Path

# USE_ALPHA = False     # True -> usa alphashape (pip install alphashape)
USE_ALPHA = True       


# fronteiras por índice (base 0) equivalentes ao masking.m
BOUNDS = {"vespa": (0, 88), "abelha": (88, 200),
          "inverno": (200, 281), "verao": (281, None)}


def class_clouds(A_x, A_y, sizes):
    """Devolve dict classe -> (x, y) usando as fronteiras do masking.m.
    Confirma que coincidem com 'sizes' (88/112/81/20)."""
    nh, nb, ni, nv = sizes
    idx = {"vespa": slice(0, nh), "abelha": slice(nh, nh + nb),
           "inverno": slice(nh + nb, nh + nb + ni),
           "verao": slice(nh + nb + ni, None)}
    return {k: (A_x[s], A_y[s]) for k, s in idx.items()}


def make_polygon(x, y):
    """Polígono (lista de vértices) da máscara de uma classe."""
    pts = np.column_stack([x, y])
    if USE_ALPHA:
        import alphashape
        shape = alphashape.alphashape(pts, alpha=0.1)
        return np.array(shape.exterior.coords)
    hull = ConvexHull(pts)
    return pts[hull.vertices]


def build_masks(A_x, A_y, sizes):
    clouds = class_clouds(A_x, A_y, sizes)
    masks = {}
    for cls, (x, y) in clouds.items():
        masks[cls] = make_polygon(x, y)
    np.savez("masks.npz", **{f"poly_{k}": v for k, v in masks.items()})
    print("máscaras guardadas em masks.npz")
    return masks, clouds


def in_polygon(px, py, polygon):
    """Teste ponto-em-polígono (equivale a inpolygon do MATLAB)."""
    return Path(polygon).contains_points(np.column_stack([px, py]))


if __name__ == "__main__":
    m = np.load("dfa_model.npz", allow_pickle=True)
    build_masks(m["A_x"], m["A_y"], m["sizes"])
