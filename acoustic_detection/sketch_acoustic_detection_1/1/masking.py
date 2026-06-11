"""
masking.py

Define a máscara (polígono) de cada classe a partir dos scores DF do treino.

Separa os scores DF (A_x, A_y) nas 4 nuvens de pontos por classe, usando as
fronteiras por índice (88/112/81/20):
    0 : 88     -> vespa
    88 : 200   -> abelha
    200 : 281  -> fundo inverno
    281 : fim  -> fundo verão

Usa alphashape (casco CÔNCAVO) para mais rigor que o casco convexo — fica mais
próximo do boundary(...,0.1) do MATLAB. O alpha é escolhido automaticamente por
classe (o maior que ainda dá um único polígono com todos os pontos). Se não der
(ex.: nuvens pequenas), recai no casco convexo.

  USE_ALPHA = True   -> côncavo (alphashape).  False -> convexo (ConvexHull).
  ALPHA = None       -> alpha automático.      número -> alpha fixo.

Requer: pip install alphashape

Lê:    resultados/dfa_model.npz
Grava: resultados/masks.npz
"""

import os
import numpy as np
import alphashape

from scipy.spatial import ConvexHull
from matplotlib.path import Path
from shapely.geometry import Point

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
os.makedirs(RESULTS, exist_ok=True)

CLASSES = ["vespa", "abelha", "inverno", "verao"]

USE_ALPHA = True
ALPHA = None   # None = automático; ou um número para fixar
ALPHA_SWEEP = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20]


def convex_polygon(pts):
    """Casco convexo: os vértices que envolvem todos os pontos."""
    hull = ConvexHull(pts)
    output = pts[hull.vertices]
    return output


def single_polygon(pts, a):
    """Tenta o alphashape com um alpha 'a'.
    Devolve os vértices do polígono, ou None se a forma não servir (partiu-se,
    ficou vazia, ou não contém todos os pontos)."""
    s = alphashape.alphashape(pts, a)

    # tem de ser UM polígono e não estar vazio
    if s.geom_type != "Polygon" or s.is_empty:
        return None

    # todos os pontos têm de estar dentro (com uma folga minúscula)
    zona = s.buffer(1e-6)
    todos_dentro = True
    for p in pts:
        if not zona.contains(Point(p)):
            todos_dentro = False
            break
    if not todos_dentro:
        return None

    output = np.array(s.exterior.coords)
    return output


def alpha_polygon(pts):
    """Casco côncavo via alphashape. Alpha fixo (se ALPHA != None) ou automático.
    Recai no convexo se nenhum alpha servir."""
    # caso 1: alpha fixo escolhido por ti
    if ALPHA is not None:
        poly = single_polygon(pts, ALPHA)
        if poly is not None:
            output = poly
        else:
            output = convex_polygon(pts)
        return output

    # caso 2: automático -> maior alpha que ainda dá um polígono único válido
    melhor = convex_polygon(pts)
    for a in ALPHA_SWEEP:
        try:
            poly = single_polygon(pts, a)
        except Exception:
            break
        if poly is None:
            break
        melhor = poly
    output = melhor
    return output


def make_polygon(pts):
    """Escolhe côncavo ou convexo conforme USE_ALPHA."""
    if USE_ALPHA:
        output = alpha_polygon(pts)
    else:
        output = convex_polygon(pts)
    return output


def class_clouds(A_x, A_y, sizes):
    """Devolve dict classe -> (x, y) usando as fronteiras por índice (88/112/81/20)."""
    nh, nb, ni, nv = sizes

    cortes = {
        "vespa":   slice(0, nh),                  # 0 : 88
        "abelha":  slice(nh, nh + nb),            # 88 : 200
        "inverno": slice(nh + nb, nh + nb + ni),  # 200 : 281
        "verao":   slice(nh + nb + ni, None),     # 281 : fim
    }

    output = {}
    for nome in cortes:
        corte = cortes[nome]
        output[nome] = (A_x[corte], A_y[corte])
    return output


def build_masks(A_x, A_y, sizes):
    """Calcula um polígono (máscara) por classe e grava em masks.npz."""
    clouds = class_clouds(A_x, A_y, sizes)

    masks = {}
    for nome in CLASSES:
        x, y = clouds[nome]
        pontos = np.column_stack([x, y])
        masks[nome] = make_polygon(pontos)
        print(f"  {nome:8s}: {len(masks[nome])} vértices")

    # preparar os arrays a guardar (um por classe, com prefixo 'poly_')
    a_guardar = {}
    for nome in masks:
        a_guardar["poly_" + nome] = masks[nome]
    np.savez(os.path.join(RESULTS, "masks.npz"), **a_guardar)
    print("máscaras guardadas em resultados/masks.npz")

    output = masks
    return output


def in_polygon(px, py, polygon):
    """Teste ponto-em-polígono (equivale ao inpolygon do MATLAB)."""
    caminho = Path(polygon)
    output = caminho.contains_points(np.column_stack([px, py]))
    return output


if __name__ == "__main__":
    m = np.load(os.path.join(RESULTS, "dfa_model.npz"), allow_pickle=True)
    build_masks(m["A_x"], m["A_y"], m["sizes"])