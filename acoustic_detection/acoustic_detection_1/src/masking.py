"""
masking.py

Define a máscara (polígono) de cada classe a partir dos scores DF do treino.

Separa os scores DF (A_x, A_y) nas 4 nuvens de pontos por classe, usando as
fronteiras por índice (88/112/81/20):
    0 : 88     -> vespa
    88 : 200   -> abelha
    200 : 281  -> fundo inverno
    281 : fim  -> fundo verão

Usa alphashape (casco CÔNCAVO) para mais rigor que o casco convexo. O alpha é
escolhido automaticamente por classe (o maior que ainda dá um único polígono
com todos os pontos). Se não der, recai no casco convexo.

  USE_ALPHA = True   -> côncavo (alphashape).  False -> convexo (ConvexHull).
  ALPHA = None       -> alpha automático.      número -> alpha fixo.

Lê:    resultados/dfa_model.npz
Grava: resultados/masks.npz
"""







import os
import numpy as np
import alphashape
import matplotlib.pyplot as plt

from scipy.spatial import ConvexHull
from matplotlib.path import Path
from shapely.geometry import Point

#MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
#os.makedirs(MODELS, exist_ok=True)
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(SRC_DIR)
MODELS = os.path.join(MODULE_DIR, "models")
os.makedirs(MODELS, exist_ok=True)

CLASSES = ["asian_hornet", "bee", "winter", "summer"]

USE_ALPHA = True
ALPHA = None   # None = automático; ou um número para fixar
ALPHA_SWEEP = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20]


# Casco convexo: linha esticada que envolvem todos os pontos.
def convex_polygon(points):
    hull = ConvexHull(points)
    polygon = points[hull.vertices]
    return polygon


# Casco côncavo: linha que envolve todos os pontos, ajustada concavidades da nuvem de pontos.
# Devolve os vértices do polígono, ou None se a forma não servir (partiu-se em
# vários polígonos, ficou vazia, ou não contém todos os pontos).
def concave_polygon(points, alpha):
    shape = alphashape.alphashape(points, alpha)

    # tem de ser UM polígono e não estar vazio
    if shape.geom_type != "Polygon" or shape.is_empty:
        return None

    # todos os pontos têm de estar dentro (com uma folga minúscula)
    # se algum ponto estiver fora, o polígono não serve
    region = shape.buffer(1e-6)
    all_inside = True
    for point in points:
        if not region.contains(Point(point)):
            all_inside = False
            break
    if not all_inside:
        return None

    polygon = np.array(shape.exterior.coords) # devolve os vértices do polígono (x, y)
    return polygon


# Casco côncavo via alphashape: alpha fixo (se ALPHA != None) ou automático.
# Recai no casco convexo se nenhum alpha servir.
def alpha_polygon(points):
    if ALPHA is not None:
        polygon = concave_polygon(points, ALPHA)
        print(f"  Fixed alpha: {ALPHA}")
        if polygon is None:
            polygon = convex_polygon(points)
            print("  Invalid fixed alpha, using a convex hull instead.")
        return polygon

    # automático: maior alpha que ainda dá um polígono único válido
    best_alpha = None
    best_polygon = convex_polygon(points) # maior polígono possível, caso nenhum alpha sirva
    for alpha in ALPHA_SWEEP:
        try:
            polygon = concave_polygon(points, alpha)
        except Exception:
            break
        if polygon is None:
            break
        best_polygon = polygon
        best_alpha = alpha
    print(f"  Automatic alpha: {best_alpha}")
    return best_polygon


# Escolhe casco côncavo ou convexo conforme USE_ALPHA.
def make_polygon(points):
    if USE_ALPHA:
        polygon= alpha_polygon(points)
    else:
        polygon = convex_polygon(points)
    return polygon


# Separa os scores DF nas nuvens de cada classe, pelas fronteiras por índice.
# Devolve um dicionário classe -> (x, y).
def class_clouds(a_x, a_y, data_sizes):
    n_hornet, n_bee, n_winter, n_summer = data_sizes

    slices_by_class = {
        "asian_hornet":   slice(0, n_hornet),                                  # 0 : 88
        "bee":  slice(n_hornet, n_hornet + n_bee),                   # 88 : 200
        "winter": slice(n_hornet + n_bee, n_hornet + n_bee + n_winter),  # 200 : 281
        "summer":   slice(n_hornet + n_bee + n_winter, None),            # 281 : fim
    }

    clouds = {}
    for class_name in slices_by_class:
        class_slice = slices_by_class[class_name]
        clouds[class_name] = (a_x[class_slice], a_y[class_slice])
    return clouds


# Calcula um polígono (máscara) por classe e grava em masks.npz.
# Devolve o dicionário classe -> polígono.
def build_masks(a_x, a_y, data_sizes):
    clouds = class_clouds(a_x, a_y, data_sizes)

    masks = {}
    for class_name in CLASSES:
        x, y = clouds[class_name]
        points = np.column_stack([x, y])
        masks[class_name] = make_polygon(points)
        print(f"  {class_name:8s}: {len(masks[class_name])} vertices")

    # preparar os arrays a guardar (um por classe, com prefixo 'poly_')
    arrays_to_save = {}
    for class_name in masks:
        arrays_to_save["poly_" + class_name] = masks[class_name]

    np.savez(os.path.join(MODELS, "masks.npz"), **arrays_to_save)
    print("maskings stored in models/masks.npz")

    return masks


# Teste ponto-em-polígono 
def in_polygon(points_x, points_y, polygon):
    path = Path(polygon)
    inside = path.contains_points(np.column_stack([points_x, points_y]))
    return inside

def plot_masks(a_x, a_y, data_sizes, masks):
    clouds = class_clouds(a_x, a_y, data_sizes)

    figure = plt.figure(figsize=(8, 6))
    scatter_axis = figure.add_subplot(1, 1, 1)

    colors = ["red", "blue", "black", "cyan"]
    names = ["asian_hornet", "bee", "winter", "summer"]

    for index, class_name in enumerate(CLASSES):
        x, y = clouds[class_name]
        scatter_axis.scatter(x, y, c=colors[index], label=names[index], s=10)
        polygon = masks[class_name]
        scatter_axis.plot(polygon[:, 0], polygon[:, 1], c=colors[index], lw=2)

    scatter_axis.set(xlabel="DF score 1", ylabel="DF score 2",
                     title="Masks")
    scatter_axis.legend()
    scatter_axis.grid(True)

    out_path = os.path.join(MODELS, "fig_masks.png")
    figure.savefig(out_path, dpi=130)
    print("figure saved in models/fig_masks.png")

    plt.close(figure)

if __name__ == "__main__":
    model = np.load(os.path.join(MODELS, "dfa_model.npz"), allow_pickle=True)

    a_x = model["A_x"]
    a_y = model["A_y"]
    sizes = model["data_sizes"]

    masks = build_masks(a_x, a_y, sizes)
    plot_masks(a_x, a_y, sizes, masks)
