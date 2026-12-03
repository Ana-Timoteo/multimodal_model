from fastapi import FastAPI, Request, Query
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import multiprocessing
import os
import queue
import time
from typing import List
import uvicorn

from auth import verify_token
from config import (
    API_TOKEN, VISUAL_DATA_DIR, ACOUSTIC_DATA_DIR, COMBINED_DATA_DIR, PERMANENT_DATA_DIR,
    VISUAL_MIN_DETECTION_INTERVAL_SECONDS, ACOUSTIC_MIN_DETECTION_INTERVAL_SECONDS,
    TEMP_LOW_C, TEMP_WARNING_C, TEMP_CRITICAL_C, CPU_WARNING_PCT, CPU_CRITICAL_PCT,
    DISK_WARNING_PCT, DISK_CRITICAL_PCT
)

# O event_log tem de ser importado antes de os workers serem criados
# (no lifespan), para eles herdarem a fila de notificacoes.
import event_log
import video_files
import camera
import recording
import second_microphone
import sensor_monitor
from visual import take_controller as visual_takes
import recording_files
import system_status
import web_page

import visual.detection_scheduler as visual_scheduler
from visual.detection_state import (
    wait_for_result, detection_status, results_store, detection_history, manager
)
from visual.detection_worker import run_worker as run_visual_worker
from visual import live_detections
import classification

from acoustic.detection_state import (
    acoustic_status, acoustic_history, audio_stream_queue, manager as acoustic_manager
)
from acoustic.detection_worker import run_worker as run_acoustic_worker

import combined as combined_controller

# O acoustic_worker_process ja corre sempre, desde o arranque -- o modo
# combinado (abaixo) so liga a flag "detection_enabled" e o buffer de
# frames da camara, nao precisa de arrancar mais nenhum processo.

# Processos worker, criados uma unica vez no arranque da app. Correm
# sempre, do inicio ao fim da execucao do main.py -- ligar/desligar
# cada modo (visual, acustico, gravacao) nunca cria nem mata processos,
# so muda flags partilhadas que os workers ja consultam sozinhos.
visual_worker_process = None
acoustic_worker_process = None

# Quanto tempo, no maximo, o desligar espera pelas conversoes de video
# que estejam a decorrer.
SHUTDOWN_CONVERSION_WAIT_SECONDS = 30


# WORKER ACUSTICO (funcoes usadas pelo sensor_monitor.py)
# O worker termina quando o microfone e' desligado; o sensor_monitor.py
# usa estas duas funcoes para o voltar a arrancar quando o microfone
# voltar.
def is_acoustic_worker_alive():
    return acoustic_worker_process is not None and acoustic_worker_process.is_alive()


def restart_acoustic_worker():
    global acoustic_worker_process

    old_process = acoustic_worker_process

    if old_process is not None:
        if old_process.is_alive():
            old_process.terminate()
            old_process.join(timeout=3)

            if old_process.is_alive():
                old_process.kill()
                old_process.join()
        else:
            old_process.join(timeout=1)

    acoustic_worker_process = multiprocessing.Process(target=run_acoustic_worker, daemon=True)
    acoustic_worker_process.start()


# CICLO DE VIDA DA APP
@asynccontextmanager
async def lifespan(app: FastAPI):
    global visual_worker_process, acoustic_worker_process

    camera.start_camera()

    # Avisa logo no painel se a pen de dados nao estiver montada -- nesse
    # caso as pastas de PERMANENT_DATA_DIR foram criadas no cartao SD e
    # tudo o que for gravado vai para la.
    disk_usage = system_status.get_disk_usage(PERMANENT_DATA_DIR)

    if not disk_usage["is_external_drive"]:
        event_log.add_event(
            "system", "error",
            f"Data drive not mounted: files in {PERMANENT_DATA_DIR} are going to the SD card."
        )

    # Os videos fragmentados que tenham sobrado de uma sessao
    # interrompida NAO sao convertidos no arranque: aparecem no site como
    # "interrompidos", com um botao para os converter a pedido.

    visual_worker_process = multiprocessing.Process(target=run_visual_worker, daemon=True)
    visual_worker_process.start()

    acoustic_worker_process = multiprocessing.Process(target=run_acoustic_worker, daemon=True)
    acoustic_worker_process.start()

    # Thread que junta as deteccoes ao vivo aos takes de video (so'
    # depois de os workers existirem, para nao ser herdada por eles).
    live_detections.start()

    # Avisa no site quando o microfone ou a camara deixam de funcionar,
    # e volta a abrir o microfone quando ele voltar.
    sensor_monitor.start(is_acoustic_worker_alive, restart_acoustic_worker)

    event_log.add_event("system", "info", "System started.")

    yield

    camera.signal_shutdown()

    # Primeiro a vigilancia, para nao voltar a arrancar o worker
    # acustico enquanto a app esta a fechar.
    sensor_monitor.stop()

    # Parar o modo combinado primeiro -- ainda pode estar a usar a
    # camara (buffer circular, takes) e a fila de deteccao visual.
    if combined_controller.is_active():
        try:
            combined_controller.stop()
        except Exception as e:
            print("Warning: error stopping combined mode on shutdown:", e)

    # Parar os modos continuos da aba Visual. Sem isto, o modo video
    # deixava o encoder e o buffer circular ligados e o picam2.stop()
    # ficava preso ao desligar (o systemd acabava por matar a app).
    visual_was_video_mode = detection_status["mode"] == "continuous_video"
    visual_scheduler.stop_scheduler()

    if visual_was_video_mode or visual_takes.is_active():
        try:
            visual_takes.stop()
        except Exception as e:
            print("Warning: error stopping continuous video mode on shutdown:", e)

    # Uma classificacao a meio para (o video a meio e' apagado).
    classification.cancel()

    # Parar a gravacao manual do header, se houver (a conversao do
    # video comeca em background; ver a espera mais abaixo).
    if recording.get_recording_state()["type"] is not None:
        try:
            recording.stop_recording()
        except Exception as e:
            event_log.add_event("recording", "error", f"Error stopping recording on shutdown: {e}")

    # Da uns segundos as conversoes que estejam a decorrer (com "-c copy"
    # demoram segundos). As que nao acabarem a tempo ficam na pen como
    # gravacoes "interrompidas", que se podem converter no site.
    conversion_deadline = time.time() + SHUTDOWN_CONVERSION_WAIT_SECONDS

    while len(video_files.get_active_conversions()) > 0 and time.time() < conversion_deadline:
        time.sleep(0.5)

    # Parar os processos workers. terminate() sozinho nao basta -- sem
    # join() a seguir, o processo fica "zombie" e e' o proprio
    # multiprocessing que tenta lhe dar join() no atexit do interpretador,
    # o que ficava preso a espera (obrigando a um Ctrl+C extra).
    for worker_process, worker_name in (
        (visual_worker_process, "visual"),
        (acoustic_worker_process, "acoustic"),
    ):
        if worker_process is not None and worker_process.is_alive():
            worker_process.terminate()
            worker_process.join(timeout=5)

            if worker_process.is_alive():
                print(f"{worker_name} worker did not stop in time -- forcing.")
                worker_process.kill()
                worker_process.join()

    camera.stop_camera()

    manager.shutdown()
    acoustic_manager.shutdown()

    print("Aplicacao encerrada.")

    # Forca a saida imediata do processo, sem esperar pelo atexit do
    # Python -- o multiprocessing tenta, sozinho, dar join() outra vez
    # aos processos (incluindo os dos Manager()), e isso ficava preso
    # aqui mesmo depois de toda a limpeza acima ja ter terminado bem.
    # Chegados aqui, ja fizemos toda a limpeza que importa (workers
    # mortos, camara parada, managers desligados), por isso e' seguro
    # sair de imediato.
    os._exit(0)


app = FastAPI(lifespan=lifespan)

# Imagens anotadas e takes da aba Visual, para a tabela de historico
# poder ver e descarregar (mesma ideia das gravacoes do header).
app.mount("/visual/files", StaticFiles(directory=VISUAL_DATA_DIR), name="visual_files")

# Takes da aba Audio, para a tabela de historico poder ouvir e
# descarregar.
app.mount("/acoustic/files", StaticFiles(directory=ACOUSTIC_DATA_DIR), name="acoustic_files")

# Ficheiros dos eventos do modo combinado (video, audio e notas).
app.mount("/combined/files", StaticFiles(directory=COMBINED_DATA_DIR), name="combined_files")

# Ficheiros da pagina web (style.css e js/*.js). O HTML nao e' servido
# por aqui -- e' montado pelo web_page.py a partir do index.html e dos
# paineis das abas.
app.mount("/static", StaticFiles(directory=str(web_page.DESIGN_DIR)), name="static")

# Toda a pasta de dados da pen, para a aba Classificacao (videos
# originais, .json das deteccoes ao vivo e videos classificados).
app.mount("/data/files", StaticFiles(directory=PERMANENT_DATA_DIR), name="data_files")

# Gravacoes manuais da pen (pasta main/), para a tabela de gravacoes
# poder ver, ouvir e descarregar. O StaticFiles do proprio FastAPI ja
# trata dos pedidos por partes (o browser so' descarrega o bocado do
# video que precisa) e ja impede pedir ficheiros fora desta pasta.
app.mount(
    "/recordings/files",
    StaticFiles(directory=recording_files.get_recordings_root()),
    name="recordings",
)


# PAGINA WEB
# O HTML e' montado a cada pedido a partir do design/index.html e dos
# paineis das abas (ver web_page.py).
@app.get("/", response_class=HTMLResponse)
def index():
    page_content = web_page.render_index()
    return page_content


# LIGAR/DESLIGAR O STREAM
@app.get("/video_feed/start")
def start_video_feed(request: Request):
    verify_token(request)
    camera.start_stream()
    event_log.add_event("system", "info", "Camera stream on.")
    response_body = JSONResponse({"success": True})
    return response_body


@app.get("/video_feed/stop")
def stop_video_feed(request: Request):
    verify_token(request)
    camera.stop_stream()
    event_log.add_event("system", "info", "Camera stream off.")
    response_body = JSONResponse({"success": True})
    return response_body


# VIDEO FEED (stream de baixa resolucao, stream "lores")
@app.get("/video_feed")
def video_feed():
    stream_response = StreamingResponse(
        camera.generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, private",
            "Pragma": "no-cache",
            "Age": "0"
        }
    )
    return stream_response


# LIGAR/DESLIGAR O STREAM DE AUDIO
# O acoustic_worker_process ja esta a correr desde o arranque da app;
# isto so liga a flag que ele consulta a cada segundo, tal como a
# deteccao acustica.
@app.get("/audio_feed/start")
def start_audio_feed(request: Request):
    verify_token(request)
    acoustic_status["audio_stream_enabled"] = True
    event_log.add_event("system", "info", "Microphone stream on.")
    response_body = JSONResponse({"success": True})
    return response_body


@app.get("/audio_feed/stop")
def stop_audio_feed(request: Request):
    verify_token(request)
    acoustic_status["audio_stream_enabled"] = False
    event_log.add_event("system", "info", "Microphone stream off.")
    response_body = JSONResponse({"success": True})
    return response_body


# AUDIO FEED — UM BLOCO DE CADA VEZ (~1s de audio em .wav)
# O browser vai chamando isto em ciclo (ver pollAudioChunk no
# index2.html) e toca os blocos em sequencia com a Web Audio API.
# Nao e' um stream HTTP continuo como o /video_feed -- um pedido por
# bloco e' mais simples e mais compativel entre browsers para audio.
@app.get("/audio_feed/chunk")
def audio_feed_chunk():
    try:
        chunk_bytes = audio_stream_queue.get(timeout=2)
        return Response(content=chunk_bytes, media_type="audio/wav")

    except queue.Empty:
        return Response(status_code=204)


# TEMPERATURA, USO DE CPU E OCUPACAO DA PEN (indicadores no topo da pagina)
@app.get("/system/status")
def system_status_route(request: Request):
    verify_token(request)

    try:
        status = system_status.get_status()
        disk_usage = system_status.get_disk_usage(PERMANENT_DATA_DIR)

        response_body = JSONResponse({
            "success": True,
            "temperature_c": status["temperature_c"],
            "max_temperature_c": status["max_temperature_c"],
            "cpu_usage_pct": status["cpu_usage_pct"],
            "max_cpu_usage_pct": status["max_cpu_usage_pct"],
            "disk_used_pct": disk_usage["disk_used_pct"],
            "disk_used_gb": disk_usage["disk_used_gb"],
            "disk_total_gb": disk_usage["disk_total_gb"],
            "disk_is_external_drive": disk_usage["is_external_drive"],
            "temperature_thresholds": {
                "low": TEMP_LOW_C,
                "warning": TEMP_WARNING_C,
                "critical": TEMP_CRITICAL_C,
            },
            "cpu_thresholds": {
                "warning": CPU_WARNING_PCT,
                "critical": CPU_CRITICAL_PCT,
            },
            "disk_thresholds": {
                "warning": DISK_WARNING_PCT,
                "critical": DISK_CRITICAL_PCT,
            },
        })
        return response_body

    except Exception as e:
        event_log.add_event("system", "error", f"Error reading system status: {e}")
        response_body = JSONResponse({"success": False, "error": str(e)})
        return response_body


# NOTIFICACOES (painel central do header)
# O browser guarda o id da ultima notificacao que ja mostrou e pede so'
# as seguintes (after_id). Ao abrir a pagina, after_id=0 devolve todas
# as que estao guardadas.
@app.get("/events")
def events_route(request: Request, after_id: int = 0):
    verify_token(request)

    events_list = event_log.get_events(after_id)
    return JSONResponse({"events": events_list})


# ESTADO GERAL (de onde a pagina desenha todos os botoes toggle)
# Assim os botoes mostram sempre o estado real do Pi, mesmo depois de
# recarregar a pagina ou com a pagina aberta em dois dispositivos.
# As horas sao em segundos (time.time()); server_time permite ao
# browser calcular os cronometros sem depender do relogio do
# dispositivo.
@app.get("/state")
def state_route(request: Request):
    verify_token(request)

    recording_state = recording.get_recording_state()

    state_body = {
        "server_time": time.time(),
        "stream": {
            "camera": camera.stream_active,
            "microphone": acoustic_status["audio_stream_enabled"],
        },
        "recording": {
            "type": recording_state["type"],
            "started_at": recording_state["started_at"],
            # 2.o microfone: se esta configurado no config.py e se esta
            # a gravar agora (caixa "+ 2.º microfone" do header).
            "second_microphone_configured": second_microphone.is_configured(),
            "second_microphone_active": recording_state["second_microphone"],
        },
        "tabs": {
            "visual": {
                "active": detection_status["running"],
                "mode": detection_status["mode"],
            },
            "acoustic": {
                "active": acoustic_status["detection_enabled"],
            },
            "combined": {
                "active": combined_controller.is_active(),
                "mode": combined_controller.get_mode(),
            },
            "classification": {
                "active": classification.is_running(),
            },
        },
        # Videos a ser convertidos agora: o site mostra o aviso "nao
        # desligar" e o botao fisico espera por eles antes de parar.
        "processing": video_files.get_active_conversions(),
        # Microfone e camara: o site mostra a faixa vermelha e toca um
        # aviso quando um deles falha (ver sensor_monitor.py).
        "sensors": sensor_monitor.get_status(),
    }
    return JSONResponse(state_body)


# AUTOFOCUS PONTUAL
# Nota: a camara ja corre em AfMode Continuous desde o arranque
# (ver camera.start_camera). O index2.html ja nao tem botao para
# isto; a rota fica so para testes manuais via curl, se precisares
# de forcar um ciclo de foco pontual.
@app.get("/autofocus")
def autofocus(request: Request):
    verify_token(request)

    try:
        camera.run_autofocus()
        response_body = JSONResponse({"success": True})
        return response_body

    except Exception as e:
        event_log.add_event("system", "error", f"Error in autofocus: {e}")
        response_body = JSONResponse({"success": False, "error": str(e)})
        return response_body


# GRAVACOES MANUAIS DO HEADER (Gravar Video / Audio / Combinado)
# type e' "video", "audio" ou "combined". So' pode haver uma ativa de
# cada vez; se ja houver outra, devolve success False com a mensagem.
# second_microphone=true grava tambem o 2.o microfone (so' audio e
# combinado; ver second_microphone.py).
@app.get("/recording/start")
def recording_start_route(request: Request, type: str,
                          use_second_microphone: bool = Query(False, alias="second_microphone")):
    verify_token(request)

    try:
        file_names = recording.start_recording(type, use_second_microphone)
        response_body = JSONResponse({"success": True, "files": file_names})
        return response_body

    except Exception as e:
        event_log.add_event("recording", "error", f"Could not start {type} recording: {e}")
        response_body = JSONResponse({"success": False, "message": str(e)})
        return response_body


# Para a gravacao do header que estiver ativa.
@app.get("/recording/stop")
def recording_stop_route(request: Request):
    verify_token(request)

    try:
        recording.stop_recording()
        response_body = JSONResponse({"success": True})
        return response_body

    except Exception as e:
        event_log.add_event("recording", "error", f"Could not stop recording: {e}")
        response_body = JSONResponse({"success": False, "message": str(e)})
        return response_body


# CONVERTER UMA GRAVACAO INTERROMPIDA (botao "Converter")
# path e' o caminho do fragmentado relativo a pasta de dados da pen
# (ex.: "main/combined/main_combined_20260927_115252_frag.mp4"). Nunca
# sai dessa pasta, e so' aceita fragmentados parados (nem a gravar,
# nem ja a converter).
@app.get("/files/convert")
def convert_interrupted_route(request: Request, path: str):
    verify_token(request)

    data_root = os.path.realpath(PERMANENT_DATA_DIR)
    fragment_path = os.path.realpath(os.path.join(data_root, path))

    if not fragment_path.startswith(data_root + os.sep):
        return JSONResponse({"success": False, "message": "Caminho inválido."})

    if fragment_path in camera.get_recording_fragment_paths():
        return JSONResponse({"success": False, "message": "Este vídeo ainda está a ser gravado."})

    try:
        video_files.convert_interrupted_video(fragment_path)
        return JSONResponse({"success": True})

    except Exception as e:
        return JSONResponse({"success": False, "message": str(e)})


# GRAVACOES JA GUARDADAS (tabela do header)
@app.get("/recordings/list")
def recordings_list_route(request: Request):
    verify_token(request)

    try:
        recordings = recording_files.list_recordings()
        return JSONResponse({"success": True, "recordings": recordings})

    except Exception as e:
        event_log.add_event("recording", "error", f"Error listing recordings: {e}")
        return JSONResponse({"success": False, "error": str(e)})


# ABA VISUAL
# Tres modos, nunca mais do que um ligado: "single" (uma imagem),
# "continuous_image" (imagens de X em X segundos) e "continuous_video"
# (video continuo com takes a volta das deteccoes). Os modos do
# combinado usam o mesmo YOLO, por isso bloqueiam-se uns aos outros.
VISUAL_CONTINUOUS_MODES = ("continuous_image", "continuous_video")


# Erro a devolver se outra parte do site ja estiver a usar o YOLO.
def get_visual_busy_message():
    if combined_controller.is_active():
        return "A deteção de imagem está a ser usada pelo modo combinado."

    if classification.is_running():
        return "A classificação de vídeos está a correr (aba Classificação)."

    return None


# MODO VISUAL — DETECAO DE UMA IMAGEM (botao "Deteção Imagem")
@app.get("/detection/visual/single")
def detection_visual_single(request: Request):
    verify_token(request)

    busy_message = get_visual_busy_message()

    if busy_message is not None:
        return JSONResponse({"success": False, "message": busy_message})

    try:
        job_id = visual_scheduler.create_job(mode="single")
        result = wait_for_result(job_id, timeout_seconds=30)
        return JSONResponse({"success": True, "result": result})

    except Exception as e:
        event_log.add_event("visual", "error", f"Error in single image detection: {e}")
        return JSONResponse({"success": False, "message": str(e)})


# MODO VISUAL — LIGAR UM DOS MODOS CONTINUOS
@app.get("/detection/visual/start")
def detection_visual_start(request: Request, mode: str, interval_seconds: float):
    verify_token(request)

    if mode not in VISUAL_CONTINUOUS_MODES:
        return JSONResponse({"success": False, "message": f"Modo desconhecido: {mode}"})

    busy_message = get_visual_busy_message()

    if busy_message is not None:
        return JSONResponse({"success": False, "message": busy_message})

    if detection_status["running"]:
        return JSONResponse({"success": False, "message": "Já está a correr um modo de deteção visual."})

    if interval_seconds < VISUAL_MIN_DETECTION_INTERVAL_SECONDS:
        interval_seconds = VISUAL_MIN_DETECTION_INTERVAL_SECONDS

    try:
        if mode == "continuous_video":
            # As imagens sao so' para detetar: o que fica guardado e' o take.
            visual_scheduler.start_continuous(
                interval_seconds, keep_images=False, mode=mode
            )
            visual_takes.start(interval_seconds)
        else:
            visual_scheduler.start_continuous(interval_seconds, mode=mode)
            event_log.add_event("visual", "info", "Continuous image mode on.")

        return JSONResponse({"success": True, "mode": mode, "interval_seconds": interval_seconds})

    except Exception as e:
        event_log.add_event("visual", "error", f"Could not start {mode}: {e}")
        visual_scheduler.stop_scheduler()
        return JSONResponse({"success": False, "message": str(e)})


# MODO VISUAL — PARAR O MODO CONTINUO ATUAL
@app.get("/detection/visual/stop")
def detection_visual_stop(request: Request):
    verify_token(request)

    was_video_mode = detection_status["mode"] == "continuous_video"

    visual_scheduler.stop_scheduler()

    if was_video_mode:
        visual_takes.stop()
    else:
        event_log.add_event("visual", "info", "Continuous image mode off.")

    return JSONResponse({"success": True})


# MODO VISUAL — RESUMO (estado atual, contagens, take a gravar)
@app.get("/detection/visual/summary")
def detection_visual_summary(request: Request):
    verify_token(request)

    summary_body = {
        "server_time": time.time(),
        "mode": detection_status["mode"],
        "running": detection_status["running"],
        "started_at": detection_status["started_at"],
        "interval_seconds": detection_status["interval_seconds"],
        "pending_count": detection_status["pending_count"],
        "class_counts": dict(detection_status["class_counts"]),
        "take": visual_takes.get_take_state(),
        "min_interval_seconds": VISUAL_MIN_DETECTION_INTERVAL_SECONDS,
        "busy_message": get_visual_busy_message(),
    }
    return JSONResponse(summary_body)


# MODO VISUAL — HISTORICO (para a tabela na pagina web)
@app.get("/detection/visual/history")
def detection_visual_history(request: Request):
    verify_token(request)

    history_list = list(detection_history)
    history_list.reverse()

    return JSONResponse({"history": history_list})


# ABA AUDIO
# Dois modos, nunca os dois ao mesmo tempo: "detection" (so' escuta e
# regista) e "take" (alem disso, grava um take a cada deteccao). O
# worker acustico ja esta a correr desde o arranque da app; ligar um
# modo e' so' mexer nas flags que ele le a cada bloco de 1 segundo.
ACOUSTIC_MODES = ("detection", "take")


# Erro a devolver se outra parte do site ja estiver a usar o microfone
# para detetar.
def get_acoustic_busy_message():
    if combined_controller.is_active():
        return "A deteção de áudio está a ser usada pelo modo combinado."

    if classification.is_running():
        return "A classificação de vídeos está a correr (aba Classificação)."

    return None


# O intervalo nunca pode ser menor do que a classificacao demora de
# facto neste Pi (nem do que o bloco de 1 segundo).
def get_allowed_acoustic_interval(requested_interval):
    minimum_interval = ACOUSTIC_MIN_DETECTION_INTERVAL_SECONDS
    measured_duration = acoustic_status["classification_duration_seconds"]

    if measured_duration is not None and measured_duration > minimum_interval:
        minimum_interval = measured_duration

    if requested_interval < minimum_interval:
        return minimum_interval

    return requested_interval


# MODO ACUSTICO — LIGAR UM DOS MODOS
@app.get("/detection/acoustic/start")
def detection_acoustic_start(request: Request, mode: str, interval_seconds: float):
    verify_token(request)

    if mode not in ACOUSTIC_MODES:
        return JSONResponse({"success": False, "message": f"Modo desconhecido: {mode}"})

    busy_message = get_acoustic_busy_message()

    if busy_message is not None:
        return JSONResponse({"success": False, "message": busy_message})

    if acoustic_status["mode"] is not None:
        return JSONResponse({"success": False, "message": "Já está a correr um modo de deteção de áudio."})

    interval_seconds = get_allowed_acoustic_interval(interval_seconds)

    acoustic_status["detection_interval_seconds"] = interval_seconds
    acoustic_status["detection_enabled"] = True
    acoustic_status["take_mode_enabled"] = mode == "take"
    acoustic_status["mode"] = mode
    acoustic_status["mode_started_at"] = time.time()

    if mode == "take":
        event_log.add_event("acoustic", "info", "Audio detection with takes on.")
    else:
        event_log.add_event("acoustic", "info", "Audio detection on.")

    return JSONResponse({"success": True, "mode": mode, "interval_seconds": interval_seconds})


# MODO ACUSTICO — PARAR O MODO ATUAL
@app.get("/detection/acoustic/stop")
def detection_acoustic_stop(request: Request):
    verify_token(request)

    # O worker fecha sozinho o take que estiver a meio assim que ve a
    # flag desligada (o que ja estiver gravado fica guardado).
    acoustic_status["take_mode_enabled"] = False
    acoustic_status["detection_enabled"] = False
    acoustic_status["mode"] = None
    acoustic_status["mode_started_at"] = None

    event_log.add_event("acoustic", "info", "Audio detection off.")

    return JSONResponse({"success": True})


# MODO ACUSTICO — RESUMO (estado atual, contagens, ultima classificacao)
@app.get("/detection/acoustic/summary")
def detection_acoustic_summary(request: Request):
    verify_token(request)

    take_started_at = acoustic_status["take_started_at"]
    take_seconds = 0

    if acoustic_status["take_recording"] and take_started_at is not None:
        take_seconds = time.time() - take_started_at

    summary_body = {
        "server_time": time.time(),
        "mode": acoustic_status["mode"],
        "started_at": acoustic_status["mode_started_at"],
        "detection_enabled": acoustic_status["detection_enabled"],
        "latest_label": acoustic_status["latest_label"],
        "latest_timestamp": acoustic_status["latest_timestamp"],
        "class_counts": dict(acoustic_status["class_counts"]),
        "detection_interval_seconds": acoustic_status["detection_interval_seconds"],
        "classification_duration_seconds": acoustic_status["classification_duration_seconds"],
        "min_interval_seconds": get_allowed_acoustic_interval(0),
        "take": {
            "recording": acoustic_status["take_recording"],
            "seconds": take_seconds,
        },
        "busy_message": get_acoustic_busy_message(),
    }
    return JSONResponse(summary_body)


# MODO ACUSTICO — HISTORICO (deteccoes de vespa, para a tabela na pagina web)
@app.get("/detection/acoustic/history")
def detection_acoustic_history(request: Request):
    verify_token(request)

    history_list = list(acoustic_history)
    history_list.reverse()

    return JSONResponse({"history": history_list})


# ABA COMBINADA
# Quatro modos, nunca mais do que um ligado (ver combined/event_engine.py).
# Usam os dois sensores, por isso bloqueiam as abas Visual e Audio --
# e o contrario tambem.
def get_combined_busy_message():
    # Com um modo combinado ligado, quem esta a usar os dois sensores e'
    # ele proprio -- senao o botao ficava bloqueado e nao dava para o
    # desligar.
    if combined_controller.is_active():
        return None

    if classification.is_running():
        return "A classificação de vídeos está a correr (aba Classificação)."

    if detection_status["running"]:
        return "A deteção de imagem está a ser usada pela aba Visual."

    if acoustic_status["mode"] is not None:
        return "A deteção de áudio está a ser usada pela aba Áudio."

    return None


# MODO COMBINADO — LIGAR UM DOS QUATRO MODOS
@app.get("/detection/combined/start")
def detection_combined_start(request: Request, mode: str,
                             image_interval_seconds: float, audio_interval_seconds: float):
    verify_token(request)

    busy_message = get_combined_busy_message()

    if busy_message is not None:
        return JSONResponse({"success": False, "message": busy_message})

    # As taxas seguem os mesmos minimos das abas Visual e Audio, porque
    # sao os mesmos modelos a correr.
    if image_interval_seconds < VISUAL_MIN_DETECTION_INTERVAL_SECONDS:
        image_interval_seconds = VISUAL_MIN_DETECTION_INTERVAL_SECONDS

    audio_interval_seconds = get_allowed_acoustic_interval(audio_interval_seconds)

    try:
        combined_controller.start(mode, image_interval_seconds, audio_interval_seconds)
        return JSONResponse({
            "success": True,
            "mode": mode,
            "image_interval_seconds": image_interval_seconds,
            "audio_interval_seconds": audio_interval_seconds,
        })

    except Exception as e:
        event_log.add_event("combined", "error", f"Could not start {mode}: {e}")
        return JSONResponse({"success": False, "message": str(e)})


# MODO COMBINADO — PARAR O MODO ATUAL
@app.get("/detection/combined/stop")
def detection_combined_stop(request: Request):
    verify_token(request)

    try:
        combined_controller.stop()
        return JSONResponse({"success": True})

    except Exception as e:
        event_log.add_event("combined", "error", f"Could not stop combined mode: {e}")
        return JSONResponse({"success": False, "message": str(e)})


# MODO COMBINADO — RESUMO (modo ligado e o que cada sensor ja viu)
@app.get("/detection/combined/summary")
def detection_combined_summary(request: Request):
    verify_token(request)

    summary_body = combined_controller.get_summary()
    summary_body["server_time"] = time.time()
    summary_body["busy_message"] = get_combined_busy_message()
    summary_body["min_image_interval_seconds"] = VISUAL_MIN_DETECTION_INTERVAL_SECONDS
    summary_body["min_audio_interval_seconds"] = get_allowed_acoustic_interval(0)

    return JSONResponse(summary_body)


# MODO COMBINADO — HISTORICO (tabela de auditoria)
@app.get("/detection/combined/history")
def detection_combined_history(request: Request):
    verify_token(request)

    return JSONResponse({"history": combined_controller.get_history()})


# ABA CLASSIFICACAO
# Classificacao manual de videos ja gravados (YOLO de X em X frames).
# So' pode correr com todos os modos de deteccao desligados, porque usa
# o mesmo worker do YOLO.
def get_classification_busy_message():
    if classification.is_running():
        return None

    if combined_controller.is_active():
        return "Desliga primeiro o modo da aba Combinada."

    if detection_status["running"]:
        return "Desliga primeiro o modo da aba Visual."

    if acoustic_status["mode"] is not None:
        return "Desliga primeiro o modo da aba Áudio."

    return None


# Videos originais que estao na pen.
@app.get("/classification/videos")
def classification_videos_route(request: Request):
    verify_token(request)

    try:
        videos = classification.list_videos()
        return JSONResponse({"success": True, "videos": videos})

    except Exception as e:
        event_log.add_event("classification", "error", f"Error listing videos: {e}")
        return JSONResponse({"success": False, "error": str(e)})


# Classificacoes ja feitas (lidas dos .json na pen).
@app.get("/classification/history")
def classification_history_route(request: Request):
    verify_token(request)

    try:
        history = classification.list_history()
        return JSONResponse({"success": True, "history": history})

    except Exception as e:
        event_log.add_event("classification", "error", f"Error listing classifications: {e}")
        return JSONResponse({"success": False, "error": str(e)})


# Estado da classificacao (progresso, tempos para a estimativa).
@app.get("/classification/summary")
def classification_summary_route(request: Request):
    verify_token(request)

    summary_body = classification.get_status()
    summary_body["server_time"] = time.time()
    summary_body["busy_message"] = get_classification_busy_message()

    return JSONResponse(summary_body)


# Arranca a classificacao dos videos escolhidos (ids repetidos no
# endereco: ?videos=a&videos=b&frame_step=20).
@app.get("/classification/start")
def classification_start_route(request: Request, frame_step: int,
                               videos: List[str] = Query(default=[])):
    verify_token(request)

    busy_message = get_classification_busy_message()

    if busy_message is not None:
        return JSONResponse({"success": False, "message": busy_message})

    try:
        classification.start(videos, frame_step)
        return JSONResponse({"success": True})

    except Exception as e:
        return JSONResponse({"success": False, "message": str(e)})


@app.get("/classification/cancel")
def classification_cancel_route(request: Request):
    verify_token(request)

    was_running = classification.cancel()
    return JSONResponse({"success": True, "was_running": was_running})


# INICIAR SERVIDOR
if __name__ == "__main__":
    print("")
    print("Stop Vespa prototype (FastAPI)")
    print("")
    print("Stream (lores): 640x480")
    print("Recording and detection (main): 1640x1232")
    print("Server: http://0.0.0.0:8080")

    if API_TOKEN != "":
        print("Authentication: enabled (token required)")
    else:
        print("Authentication: disabled")

    print("")

    uvicorn.run(app, host="0.0.0.0", port=8080, timeout_graceful_shutdown=5)
