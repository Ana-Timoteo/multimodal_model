"""
web_page.py

Monta a pagina web a partir dos ficheiros separados da pasta design/:

    design/index.html      -- esqueleto: header, barra das abas e a lista
                              de ficheiros de estilo e de JavaScript
    design/tabs/*.html     -- o painel de cada aba, um ficheiro por aba
    design/style.css       -- estilos
    design/js/*.js         -- JavaScript, um ficheiro por area

O index.html tem um marcador por aba (<!--TAB:visual-->, etc.) que e'
substituido aqui pelo conteudo do ficheiro dessa aba. O CSS e o
JavaScript nao passam por aqui: sao pedidos pelo browser em /static,
que o main.py serve diretamente da pasta design/.

Os ficheiros sao lidos a cada pedido da pagina, por isso basta gravar
e recarregar o browser para ver as alteracoes -- nao e' preciso
reiniciar a app.

O {{ version }} do index.html e' substituido pela data da alteracao
mais recente entre os ficheiros de estilo e de JavaScript. Como vai no
fim do endereco (style.css?v=...), muda sempre que editas um deles e o
browser e' obrigado a ir buscar a versao nova em vez de usar a que
tinha em cache.
"""

import os
from pathlib import Path

DESIGN_DIR = Path(__file__).parent / "design"
INDEX_PATH = DESIGN_DIR / "index.html"
TABS_DIR = DESIGN_DIR / "tabs"

# Nome de cada aba (o marcador no index.html e o ficheiro em tabs/ usam
# este mesmo nome).
TAB_NAMES = ("visual", "acoustic", "combined", "classification")


# Data da alteracao mais recente (em segundos) entre o CSS e o
# JavaScript, usada para obrigar o browser a nao usar a cache antiga.
def get_static_version():
    latest_time = 0.0

    for folder_path, _subfolder_names, file_names in os.walk(DESIGN_DIR):
        for file_name in file_names:
            if not file_name.endswith((".css", ".js")):
                continue

            file_time = os.path.getmtime(os.path.join(folder_path, file_name))

            if file_time > latest_time:
                latest_time = file_time

    return str(int(latest_time))


# Devolve o HTML completo da pagina, com os paineis das abas ja
# inseridos.
def render_index():
    page_content = INDEX_PATH.read_text(encoding="utf-8")

    for tab_name in TAB_NAMES:
        tab_path = TABS_DIR / f"{tab_name}.html"
        tab_content = tab_path.read_text(encoding="utf-8")

        marker = f"<!--TAB:{tab_name}-->"

        if marker not in page_content:
            raise RuntimeError(f"Marker {marker} not found in {INDEX_PATH}")

        page_content = page_content.replace(marker, tab_content)

    page_content = page_content.replace("{{ version }}", get_static_version())

    return page_content
