"""
classification/

Aba Classificacao: classificacao manual de videos ja gravados (YOLO de X
em X frames), a pedido e com os modos de deteccao desligados.

  controller.py      processo principal: lista de videos da pen, pedidos,
                     historico e estado (usado pelas rotas do main.py)
  state.py           fila e estado partilhados com o worker do YOLO
  worker_jobs.py     o trabalho em si, dentro do worker do YOLO
  annotate_video.py  YOLO de X em X frames e o video com as caixas

O main.py usa as funcoes abaixo como classification.start(...), etc.
"""

from classification.controller import (
    list_videos, list_history, get_status, is_running, start, cancel,
)
