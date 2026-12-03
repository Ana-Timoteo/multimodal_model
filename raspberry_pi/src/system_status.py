"""
system_status.py

Le a temperatura e a utilizacao da CPU do Raspberry Pi, e a ocupacao
da pen de dados, para os indicadores no topo do site. Guarda tambem os
valores maximos de temperatura e CPU vistos desde o arranque da app
(nao persiste entre reinicios).
"""

import os
import shutil

THERMAL_ZONE_PATH = "/sys/class/thermal/thermal_zone0/temp"
CPU_STAT_PATH = "/proc/stat"

_last_cpu_times = None
_max_temperature_c = None
_max_cpu_usage_pct = None


# Devolve a temperatura da CPU em graus Celsius (float).
def get_cpu_temperature():
    with open(THERMAL_ZONE_PATH, "r") as temp_file:
        raw_value = temp_file.read().strip()

    temperature_c = int(raw_value) / 1000.0
    return temperature_c


def _read_cpu_times():
    with open(CPU_STAT_PATH, "r") as stat_file:
        line = stat_file.readline()

    values = list(map(int, line.split()[1:]))
    idle = values[3] + values[4]  # idle + iowait
    total = sum(values)
    return idle, total


# Devolve a percentagem de uso da CPU desde a ultima vez que esta
# funcao foi chamada (media entre as duas leituras). Devolve None na
# primeira chamada, porque ainda nao ha um intervalo para comparar.
def get_cpu_usage_percent():
    global _last_cpu_times

    idle, total = _read_cpu_times()

    if _last_cpu_times is None:
        _last_cpu_times = (idle, total)
        return None

    previous_idle, previous_total = _last_cpu_times
    _last_cpu_times = (idle, total)

    delta_idle = idle - previous_idle
    delta_total = total - previous_total

    if delta_total <= 0:
        return None

    return (1 - delta_idle / delta_total) * 100


# Le a temperatura e o uso da CPU de uma vez, e atualiza os maximos
# vistos desde o arranque da app.
def get_status():
    global _max_temperature_c, _max_cpu_usage_pct

    temperature_c = get_cpu_temperature()
    cpu_usage_pct = get_cpu_usage_percent()

    if _max_temperature_c is None or temperature_c > _max_temperature_c:
        _max_temperature_c = temperature_c

    if cpu_usage_pct is not None and (_max_cpu_usage_pct is None or cpu_usage_pct > _max_cpu_usage_pct):
        _max_cpu_usage_pct = cpu_usage_pct

    return {
        "temperature_c": temperature_c,
        "max_temperature_c": _max_temperature_c,
        "cpu_usage_pct": cpu_usage_pct,
        "max_cpu_usage_pct": _max_cpu_usage_pct,
    }


# Encontra o ponto de montagem do sistema de ficheiros onde esta o
# caminho (por ex. /mnt/data para /mnt/data/dataset). Sobe na arvore de
# pastas ate encontrar um ponto de montagem; no pior caso chega a "/".
def find_mount_point(path):
    current_path = os.path.realpath(path)

    while not os.path.ismount(current_path):
        current_path = os.path.dirname(current_path)

    return current_path


# Devolve a ocupacao do disco onde esta o caminho (a pen de dados).
# is_external_drive fica False se o caminho estiver no mesmo sistema de
# ficheiros que "/" -- ou seja, a pen nao esta montada e os ficheiros
# estao a ir para o cartao SD.
def get_disk_usage(path):
    mount_point = find_mount_point(path)
    usage = shutil.disk_usage(mount_point)

    # Mesma conta que o "df": ocupado / (ocupado + livre). Em ext4 o
    # total inclui espaco reservado ao root, que nunca fica disponivel,
    # por isso usar o total daria uma percentagem mais baixa que a real.
    usable_bytes = usage.used + usage.free
    used_pct = usage.used / usable_bytes * 100

    disk_usage = {
        "disk_used_pct": used_pct,
        "disk_used_gb": usage.used / 1e9,
        "disk_total_gb": usable_bytes / 1e9,
        "disk_mount_point": mount_point,
        "is_external_drive": mount_point != "/",
    }
    return disk_usage
