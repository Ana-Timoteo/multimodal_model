"""
tools/button_control.py

Supervisor dos interruptores e dos LEDs da breadboard. Corre como
servico proprio (controller_service), arranca com o Pi e fica sempre a
correr, mesmo com o programa parado.

Os comandos sao botoes de toque (os tateis, de 4 pernas): o que conta
e' o momento em que sao carregados, e nao o tempo que ficam assim.

    BOTAO PROGRAMA   um toque liga o programa, outro toque desliga-o
    BOTAO SISTEMA    manter carregado HOLD_SECONDS -> desliga o Pi

Ao ligar o Pi, o programa arranca sozinho (START_ON_BOOT), como convem
no terreno, onde nao ha ninguem para carregar em nada; o botao serve
para o parar e voltar a ligar na bancada.

Num botao de 4 pernas, as pernas do mesmo lado estao ligadas entre si
por dentro: os dois fios tem de ir a pernas de LADOS OPOSTOS, senao o
circuito fica sempre fechado (ou sempre aberto).

INDICADOR: um LED RGB ou dois LEDs simples (ver STATUS_MODE)

    estado           RGB                  LED verde      LED vermelho
    parado           apagado              apagado        apagado
    a arrancar       verde a piscar       pisca 1Hz      apagado
    a correr         verde fixo           aceso          apagado
    a terminar       amarelo depressa     pisca 4Hz      pisca 4Hz
    arranque falhou  vermelho a piscar    apagado        pisca 1Hz
    a desligar o Pi  vermelho fixo        apagado        aceso

Se o arranque falhar (o programa nao responde a tempo), o supervisor
nao fica a tentar sem parar: mostra o erro e so' volta a tentar depois
de o botao do programa ser carregado outra vez.

"A terminar" e' a fase em que o programa esta a acabar o trabalho
pendente (imagens na fila do YOLO, takes a serem processados, videos a
converter). Enquanto o indicador estiver a piscar depressa, nao se deve
cortar a energia.

Com o LED vermelho (ou o RGB) fixo, o Pi esta a desligar-se. Quando se
apagar sozinho -- os pinos perdem tensao -- e' seguro tirar a ficha.

LIGACOES (numeracao BCM; os pinos 4 e 6 ficam livres para as ventoinhas)

    Botao Programa   GPIO 17, pino 11  -> botao -> GND (pino 9)
    Botao Sistema    GPIO 27, pino 13  -> botao -> GND (pino 25)

    Com LED RGB (STATUS_MODE = "rgb"), catodo comum:
        R  GPIO 16, pino 36 -> resistencia 330R -> perna R
        G  GPIO 20, pino 38 -> resistencia 330R -> perna G
        B  GPIO 21, pino 40 -> resistencia 330R -> perna B
        perna comum (a mais comprida) -> GND (pino 39)

    Com dois LEDs simples (STATUS_MODE = "leds"):
        LED verde     GPIO 22, pino 15 -> resistencia 330R -> LED -> GND (pino 14)
        LED vermelho  GPIO 23, pino 16 -> resistencia 330R -> LED -> GND (pino 20)

Os botoes nao levam resistencia: usa-se o pull-up interno do Pi.
Ligam o pino ao GND enquanto estao carregados.

Se o teu LED RGB for de anodo comum (a perna comum vai aos 3.3V em vez
do GND), poe RGB_COMMON_CATHODE = False.
"""

import subprocess
import sys
import time

import urllib.error
import urllib.request
import json

from gpiozero import Button, LED, RGBLED

# Arrancar o programa quando o Pi liga, sem esperar por um toque.
START_ON_BOOT = True

# GPIO (numeracao BCM)
PROGRAM_BUTTON_PIN = 17
SYSTEM_BUTTON_PIN = 27

# Indicador: "rgb" para um LED RGB, "leds" para dois LEDs simples.
STATUS_MODE = "rgb"

# Pinos do LED RGB (usados so' com STATUS_MODE = "rgb").
RGB_RED_PIN = 16
RGB_GREEN_PIN = 20
RGB_BLUE_PIN = 21

# False se o teu RGB for de anodo comum (a perna comum nos 3.3V).
RGB_COMMON_CATHODE = True

# Pinos dos LEDs simples (usados so' com STATUS_MODE = "leds").
PROGRAM_LED_PIN = 22
SYSTEM_LED_PIN = 23

# O servico que este supervisor liga e desliga.
PROGRAM_SERVICE = "program_service"

# Onde o programa responde, para saber se ainda tem trabalho pendente.
PROGRAM_URL = "http://127.0.0.1:8080"

# Segundos com o LED vermelho aceso antes de mandar desligar o Pi, para
# a mudanca de cor ser visivel.
SHUTDOWN_LED_SECONDS = 2

# Segundos que o botao de sistema tem de ficar carregado para contar.
# Evita que um toque acidental no campo desligue o equipamento.
HOLD_SECONDS = 2

# Quanto tempo, no maximo, se espera pelo trabalho pendente antes de
# parar o programa a' mesma (um take de 3 minutos demora a processar).
MAX_WAIT_SECONDS = 600

# De quanto em quanto tempo se leem os botoes. Tem de ser rapido,
# senao um toque curto passa despercebido.
POLL_SECONDS = 0.1

# Quantas leituras seguidas sao precisas para uma mudanca contar. Uma
# chega: o bounce_time do gpiozero ja filtra o ressalto do contacto, e
# exigir mais faria perder os toques curtos.
STABLE_READINGS = 1

# Ritmo dos piscas (segundos ligado/desligado).
SLOW_BLINK = 0.5
FAST_BLINK = 0.12

# Cores do RGB para cada estado.
GREEN = (0, 1, 0)
YELLOW = (1, 0.6, 0)
RED = (1, 0, 0)
BLACK = (0, 0, 0)

# Funciona igual para botao de toque e para interruptor: em ambos os
# casos o pino vai ao GND quando esta' carregado / em ON.
# O pino vai ao GND quando o botao esta carregado, por isso is_pressed
# e' True nesse momento (usa-se o pull-up interno do Pi).
program_button = Button(PROGRAM_BUTTON_PIN, pull_up=True, bounce_time=0.05)
system_button = Button(SYSTEM_BUTTON_PIN, pull_up=True, bounce_time=0.05)

if STATUS_MODE == "rgb":
    status_rgb = RGBLED(RGB_RED_PIN, RGB_GREEN_PIN, RGB_BLUE_PIN,
                        active_high=RGB_COMMON_CATHODE)
    program_led = None
    system_led = None
else:
    status_rgb = None
    program_led = LED(PROGRAM_LED_PIN)
    system_led = LED(SYSTEM_LED_PIN)

# Enquanto uma acao esta a decorrer (arrancar, parar, desligar), as
# leituras dos botoes nao contam -- senao um toque a meio deixava o
# sistema num estado estranho.
busy = False

# Ultimo estado confirmado de cada botao e quantas leituras seguidas
# ja' o confirmaram.
stable_position = {"program": None, "system": None}
reading_count = {"program": 0, "system": 0}

# Fica True quando uma tentativa de arranque falha. So' volta a False
# ao toque seguinte no botao do programa -- assim nao se fica a tentar
# arrancar sem parar com um erro que nao passa sozinho (um caminho
# errado no servico, por exemplo).
start_failed = False

# O estado que o indicador esta a mostrar, para nao andar a reescrever
# o mesmo a cada meio segundo (o blink recomecaria do zero e o LED
# ficava parado).
current_status = None


# Poe o indicador no estado pedido: "stopped", "starting", "running",
# "finishing" ou "shutting_down".
def set_status(status):
    global current_status

    if status == current_status:
        return

    current_status = status

    if status_rgb is not None:
        _set_rgb_status(status)
    else:
        _set_led_status(status)


def _set_rgb_status(status):
    if status == "stopped":
        status_rgb.color = BLACK
    elif status == "starting":
        status_rgb.blink(on_time=SLOW_BLINK, off_time=SLOW_BLINK,
                         on_color=GREEN, off_color=BLACK)
    elif status == "running":
        status_rgb.color = GREEN
    elif status == "finishing":
        status_rgb.blink(on_time=FAST_BLINK, off_time=FAST_BLINK,
                         on_color=YELLOW, off_color=BLACK)
    elif status == "failed":
        status_rgb.blink(on_time=SLOW_BLINK, off_time=SLOW_BLINK,
                         on_color=RED, off_color=BLACK)
    elif status == "shutting_down":
        status_rgb.color = RED


def _set_led_status(status):
    if status == "stopped":
        program_led.off()
        system_led.off()
    elif status == "starting":
        program_led.blink(on_time=SLOW_BLINK, off_time=SLOW_BLINK)
        system_led.off()
    elif status == "running":
        program_led.on()
        system_led.off()
    elif status == "finishing":
        program_led.blink(on_time=FAST_BLINK, off_time=FAST_BLINK)
        system_led.blink(on_time=FAST_BLINK, off_time=FAST_BLINK)
    elif status == "failed":
        program_led.off()
        system_led.blink(on_time=SLOW_BLINK, off_time=SLOW_BLINK)
    elif status == "shutting_down":
        program_led.off()
        system_led.on()


def all_indicators_off():
    if status_rgb is not None:
        status_rgb.color = BLACK
    else:
        program_led.off()
        system_led.off()


# Le um botao e so' devolve o estado quando ele se repetir
# STABLE_READINGS vezes seguidas. Enquanto nao estabilizar, devolve o
# ultimo estado confirmado (ou None, no arranque).
def read_stable_position(name, button):
    position = button.is_pressed

    if position == stable_position[name]:
        reading_count[name] = 0
        return stable_position[name]

    reading_count[name] = reading_count[name] + 1

    if reading_count[name] < STABLE_READINGS:
        return stable_position[name]

    reading_count[name] = 0
    stable_position[name] = position

    print(f"Botao {name}: {'carregado' if position else 'solto'}")

    return position


def run_systemctl(*arguments):
    return subprocess.run(["systemctl", *arguments], capture_output=True, text=True)


def is_program_running():
    result = run_systemctl("is-active", PROGRAM_SERVICE)
    return result.stdout.strip() == "active"


# Pergunta ao programa se ainda esta a responder (o servico pode estar
# "active" mas ainda a carregar os modelos, o que demora uns segundos).
def is_program_ready():
    try:
        with urllib.request.urlopen(PROGRAM_URL + "/state", timeout=2) as response:
            json.loads(response.read())
        return True
    except Exception:
        return False


# Pede ao programa uma pagina qualquer e devolve o JSON, ou None.
def get_json(path):
    try:
        with urllib.request.urlopen(PROGRAM_URL + path, timeout=5) as response:
            return json.loads(response.read())
    except Exception:
        return None


# Desliga os modos e as gravacoes, para nao aparecer trabalho novo
# enquanto se espera pelo que ja existe.
def stop_all_activity():
    for path in ("/recording/stop",
                 "/detection/visual/stop",
                 "/detection/acoustic/stop",
                 "/detection/combined/stop",
                 "/classification/cancel"):
        get_json(path)


# True enquanto houver imagens na fila do YOLO, uma classificacao a
# terminar (depois de cancelada) ou um video por converter.
# Descreve o que o programa ainda tem por acabar. Devolve uma lista de
# textos (vazia se nao houver nada), para o registo dizer ao certo por
# que e' que se esta a esperar.
def describe_pending_work():
    pending = []

    summary = get_json("/detection/visual/summary")

    if summary is None:
        # Sem resposta: ou ja parou, ou nao esta a responder. Em
        # qualquer dos casos nao ha nada que se possa esperar.
        print("   (o programa nao respondeu; nada a esperar)")
        return pending

    classification_summary = get_json("/classification/summary")

    if classification_summary is not None and classification_summary.get("running"):
        pending.append("classificacao a terminar: " + str(classification_summary.get("current_video")))

    pending_count = summary.get("pending_count", 0)

    if pending_count > 0:
        pending.append(f"{pending_count} imagem(ns) na fila do YOLO")

    # So' conta as conversoes que o programa arrancou e estao mesmo a
    # decorrer (lista "processing" do /state). Um fragmentado antigo
    # parado na pen (de uma sessao interrompida) nao e' trabalho
    # pendente: fica como gravacao "interrompida", e converte-se no site
    # se se quiser.
    state = get_json("/state")

    if state is not None:
        for video_name in state.get("processing", []):
            pending.append("video a converter: " + video_name)

    return pending


def has_pending_work():
    return len(describe_pending_work()) > 0


# Espera pelo trabalho pendente, com o indicador a piscar depressa.
def wait_for_pending_work():
    set_status("finishing")

    print("   a verificar se ha trabalho pendente...")

    deadline = time.time() + MAX_WAIT_SECONDS
    announced = None

    while time.time() < deadline:
        pending = describe_pending_work()

        if not pending:
            print("   nada por acabar.")
            return True

        # So' escreve quando a lista muda, para nao encher o registo.
        if pending != announced:
            announced = pending
            print("   a espera de:", "; ".join(pending))

        time.sleep(2)

    print("   AVISO: trabalho pendente ainda por acabar, a parar a mesma")
    return False


def start_program():
    global busy, start_failed

    if busy or is_program_running():
        return

    busy = True
    print("A arrancar o programa...")

    set_status("starting")
    run_systemctl("start", PROGRAM_SERVICE)

    # O servico fica "active" logo, mas a camara e os modelos demoram;
    # o indicador so' fica fixo quando o programa responde de facto.
    deadline = time.time() + 120

    while time.time() < deadline:
        if is_program_ready():
            set_status("running")
            print("Programa a correr.")
            busy = False
            return

        time.sleep(1)

    print("AVISO: o programa nao respondeu a tempo")
    print("       ver o que se passou:  journalctl -u", PROGRAM_SERVICE, "-n 30")

    # Nao deixa o servico a tentar arrancar em ciclo.
    run_systemctl("stop", PROGRAM_SERVICE)

    start_failed = True
    set_status("failed")
    busy = False


def stop_program():
    global busy

    if busy or not is_program_running():
        return

    busy = True
    print("BOTAO DO PROGRAMA: a parar")

    print("1/3 a desligar os modos de detecao e as gravacoes")
    stop_all_activity()

    print("2/3 a esperar pelo trabalho pendente (LED amarelo)")
    wait_for_pending_work()

    print("3/3 a parar o servico")
    run_systemctl("stop", PROGRAM_SERVICE)

    set_status("stopped")
    print("    programa parado.")
    busy = False


def shutdown_system():
    global busy

    if busy:
        return

    busy = True
    print("BOTAO DE SISTEMA: a desligar o Raspberry Pi")

    if is_program_running():
        print("1/4 a desligar os modos de detecao e as gravacoes")
        stop_all_activity()

        print("2/4 a esperar pelo trabalho pendente (LED amarelo)")
        wait_for_pending_work()

        print("3/4 a parar o programa")
        run_systemctl("stop", PROGRAM_SERVICE)

        deadline = time.time() + 30

        while is_program_running() and time.time() < deadline:
            time.sleep(0.5)

        print("    programa parado.")
    else:
        print("1/4 a 3/4 o programa ja estava parado")

    # Fixo: o Pi esta a desligar-se e ainda nao se deve tirar a ficha.
    # Apaga-se sozinho quando o Pi perde a alimentacao dos pinos.
    set_status("shutting_down")

    # Um instante com o vermelho aceso antes de mandar desligar: sem
    # isto, o encerramento comeca no mesmo instante e a mudanca de cor
    # quase nao se ve.
    time.sleep(SHUTDOWN_LED_SECONDS)

    print("4/4 a encerrar o sistema. Tirar a ficha so' quando o LED vermelho se apagar.")
    print("    (para rever isto depois:  journalctl -u controller_service -b -1)")

    subprocess.run(["shutdown", "-h", "now"])


# BOTAO DO PROGRAMA: cada toque troca o estado do programa. Sem toque
# nenhum, mantem o indicador de acordo com o estado real do servico --
# que pode ter mudado por outra via (systemctl, ou por ter rebentado).
def follow_program_button():
    global start_failed

    if busy:
        return

    previous = stable_position["program"]
    pressed = read_stable_position("program", program_button)

    if pressed is None:
        return

    # So' o momento em que o botao passa a carregado e' que conta; o
    # tempo que fica carregado nao tem significado nenhum.
    if pressed and previous is not True:
        start_failed = False

        if is_program_running():
            stop_program()
        else:
            start_program()

        return

    refresh_status_from_service()


# Mantem o indicador de acordo com o estado real do servico, mesmo que
# o programa tenha sido ligado ou desligado por outra via.
def refresh_status_from_service():
    if start_failed:
        set_status("failed")
    elif is_program_running() and is_program_ready():
        set_status("running")
    elif is_program_running():
        set_status("starting")
    else:
        set_status("stopped")


# BOTAO DE SISTEMA: tem de ficar carregado HOLD_SECONDS seguidos.
def follow_system_button(state):
    if busy:
        return

    pressed = read_stable_position("system", system_button)

    if not pressed:
        state["pressed_since"] = None
        return

    if state["pressed_since"] is None:
        state["pressed_since"] = time.time()
        return

    if time.time() - state["pressed_since"] >= HOLD_SECONDS:
        state["pressed_since"] = None
        shutdown_system()


def main():
    print("Supervisor dos botoes a correr.")
    print(f"  Botao programa: GPIO {PROGRAM_BUTTON_PIN}")
    print(f"  Botao sistema:  GPIO {SYSTEM_BUTTON_PIN} (manter {HOLD_SECONDS}s carregado)")
    print(f"  Indicador: {STATUS_MODE}")

    system_state = {"pressed_since": None}

    all_indicators_off()

    if START_ON_BOOT and not is_program_running():
        start_program()

    try:
        while True:
            follow_system_button(system_state)
            follow_program_button()

            time.sleep(POLL_SECONDS)

    except KeyboardInterrupt:
        pass

    finally:
        all_indicators_off()


if __name__ == "__main__":
    sys.exit(main())
