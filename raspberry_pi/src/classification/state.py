"""
classification/state.py

Estado partilhado da classificacao manual entre o processo principal
(rotas do site, ver controller.py) e o worker do YOLO (ver worker_jobs.py).

Usa o mesmo Manager da deteccao visual, para nao criar mais um processo
no Pi. Tem de ser importado antes de os workers serem criados (o
main.py importa-o no arranque), para eles herdarem a fila.
"""

import multiprocessing

from visual.detection_state import manager


# CLASSIFICACAO MANUAL (aba Classificacao)
# O pedido e' feito no processo principal (rota do site) e o trabalho
# corre no worker do YOLO, que ja tem o modelo carregado. So' ha um
# pedido de cada vez (uma lista de videos e o passo em frames).
classification_queue = multiprocessing.Queue(maxsize=1)

classification_status = manager.dict()
classification_status["running"] = False
classification_status["cancel_requested"] = False
classification_status["started_at"] = None
classification_status["frame_step"] = None
classification_status["total_videos"] = 0
classification_status["done_videos"] = 0
classification_status["current_video"] = None
classification_status["current_frame"] = 0
classification_status["current_total_frames"] = 0
classification_status["last_error"] = None

# Tempos medidos neste Pi (usados na estimativa). None ate haver a
# primeira medicao; ate la usam-se os valores do config.
classification_status["seconds_per_inference"] = None
classification_status["seconds_per_frame"] = None
