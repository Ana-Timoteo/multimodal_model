"""
masking_infer.py

Versao minima do masking.py original, so com o necessario para classificar
um ponto (df_x, df_y) ja calculado. A criacao das mascaras (alphashape,
ConvexHull) so acontece no PC, durante o treino — aqui so se le o
masks.npz ja pronto e testa-se se um ponto cai dentro de cada poligono.
"""

import numpy as np
from matplotlib.path import Path

CLASSES = ["asian_hornet", "bee", "winter", "summer"]


# Teste ponto-em-poligono: devolve um array de booleanos, um por ponto.
def in_polygon(points_x, points_y, polygon):
    path = Path(polygon)
    inside = path.contains_points(np.column_stack([points_x, points_y]))
    return inside
