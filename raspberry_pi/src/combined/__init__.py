"""
combined/ -- pacote do modo combinado:

  event_engine.py     - os quatro modos de validacao cruzada
  manual_recording.py - gravacao combinada manual do header (audio +
                        video ao mesmo tempo), independente dos modos

Este __init__.py reexporta a API publica, para o main.py poder fazer
"import combined as combined_controller" sem se importar com a divisao
interna em ficheiros.
"""

from combined.event_engine import (
    COMBINED_MODES, is_active, get_mode, get_summary, get_history, start, stop
)
from combined.manual_recording import (
    is_manual_recording_active, start_manual_recording, stop_manual_recording
)
