"""
event_log.py

Registo central de notificacoes da plataforma, para o painel de
notificacoes do header: deteccoes das abas, inicio/fim de gravacoes,
ficheiros prontos e erros de qualquer modulo.

Pode ser chamado de qualquer processo (principal ou workers). Cada
chamada a add_event() poe a notificacao numa multiprocessing.Queue;
so' o processo principal a le (dentro de get_events, chamado pela rota
/events), atribui-lhe um id sequencial e guarda-a numa lista em
memoria com tamanho maximo.

Nota: a fila e' criada no import deste modulo. Os workers sao criados
com fork (o metodo por omissao no Linux, de que o resto do projeto ja
depende tambem por causa dos Manager()), por isso herdam esta mesma
fila -- desde que o main.py importe este modulo antes de os criar.
"""

import multiprocessing
import queue
import threading
import time
from collections import deque
from datetime import datetime

from config import EVENT_LOG_MAX_SIZE, EVENT_LOG_QUEUE_MAX_SIZE, EVENT_LOG_REPEAT_SECONDS

# Niveis aceites. "detection" sao as deteccoes das abas; "error" sao os
# erros de qualquer modulo; "info" e' tudo o resto.
EVENT_LEVELS = ("info", "detection", "error")

# Fila partilhada entre processos (quem escreve: qualquer processo).
_incoming_events = multiprocessing.Queue(maxsize=EVENT_LOG_QUEUE_MAX_SIZE)

# Lista guardada (so' e' usada no processo principal, que e' quem le).
_stored_events = deque(maxlen=EVENT_LOG_MAX_SIZE)

# As rotas do FastAPI correm em threads diferentes; este lock garante
# que duas leituras ao mesmo tempo nao atribuem o mesmo id duas vezes.
_stored_events_lock = threading.Lock()

_next_event_id = 1

# Ultima notificacao enviada POR ESTE PROCESSO (cada processo tem a sua
# copia destas variaveis), para nao repetir no painel o mesmo erro a
# cada segundo -- por ex. um microfone desligado, ou uma rota que falha
# sempre que o browser a chama.
_last_event_key = None
_last_event_time = 0.0


# Regista uma notificacao. source e' quem a gerou ("system",
# "recording", "visual", "acoustic", "combined"); level e' um dos
# EVENT_LEVELS; message e' o texto mostrado no painel.
def add_event(source, level, message):
    global _last_event_key, _last_event_time

    if level not in EVENT_LEVELS:
        print("WARNING: unknown event level, using 'info':", level)
        level = "info"

    event = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "level": level,
        "message": message,
    }

    # Mantem o print, para a notificacao continuar a aparecer no
    # terminal/journal do Pi, como os prints antigos.
    print(f"Event [{source}/{level}]:", message)

    # Igual a anterior e ha pouco tempo: fica so' no terminal.
    event_key = (source, level, message)
    now = time.time()

    if event_key == _last_event_key and now - _last_event_time < EVENT_LOG_REPEAT_SECONDS:
        return

    _last_event_key = event_key
    _last_event_time = now

    # put_nowait em vez de put: se a fila estiver cheia, um worker nunca
    # pode ficar bloqueado a espera so' por causa de uma notificacao.
    try:
        _incoming_events.put_nowait(event)
    except queue.Full:
        print("WARNING: event queue is full, event discarded:", message)


# Passa para a lista guardada todas as notificacoes que ja chegaram pela
# fila, atribuindo a cada uma um id sequencial. Tem de ser chamada com
# o _stored_events_lock ja adquirido.
def _move_incoming_events():
    global _next_event_id

    while True:
        try:
            event = _incoming_events.get_nowait()
        except queue.Empty:
            break

        event["id"] = _next_event_id
        _next_event_id = _next_event_id + 1

        _stored_events.append(event)


# Devolve as notificacoes com id maior que after_id, da mais antiga
# para a mais recente. Com after_id=0 devolve todas as que estao
# guardadas (usado quando a pagina abre).
def get_events(after_id=0):
    selected_events = []

    with _stored_events_lock:
        _move_incoming_events()

        for event in _stored_events:
            if event["id"] > after_id:
                selected_events.append(event)

    return selected_events
