import os

# PASTA DO PROPRIO CODIGO
# Tudo o que vive ao lado do codigo (modelos, pagina web) e' resolvido a
# partir daqui, e nao da pasta de onde o programa foi arrancado -- assim
# o "python3 main.py" funciona a partir de qualquer sitio.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# PASTAS DE TRABALHO (ficheiros temporarios)
# As imagens acabadas de capturar e as imagens anotadas vivem aqui
# durante alguns segundos, ate o YOLO decidir se ha deteccao: as que
# interessam vao para a pen de dados, as outras sao apagadas.
#
# Por omissao ficam em /dev/shm, que e' memoria RAM: e' mais rapido e
# nao gasta escritas na pen nem no cartao SD. Basta definir WORK_DIR
# para um caminho normal se preferires ve-las em disco.
WORK_DIR = os.environ.get("WORK_DIR", "/dev/shm/stopvespa")

# Fotos acabadas de capturar, a espera do YOLO.
CAPTURE_DIR = os.path.join(WORK_DIR, "captures")

# Imagens ja anotadas pelo YOLO, a espera de irem para a pen.
ANNOTATED_DIR = os.path.join(WORK_DIR, "annotated")

os.makedirs(CAPTURE_DIR, exist_ok=True)
os.makedirs(ANNOTATED_DIR, exist_ok=True)

# AUTENTICACAO OPCIONAL
# Definir aqui um token, ou deixar vazio para desativar a autenticacao.
# Recomenda-se definir isto atraves de uma variavel de ambiente.
API_TOKEN = os.environ.get("CAMERA_API_TOKEN", "")

# DETECAO IMAGENS
# Ficheiro de configuracao do modelo visual (caminho do best.pt, limiar de
# confianca, nomes das classes). Agora vive em models/visual/, por causa
# da reorganizacao em pastas (visual/, acoustic/, models/, design/).
V_DETECTION_CONFIG_PATH = os.environ.get(
    "V_DETECTION_CONFIG_PATH", os.path.join(BASE_DIR, "models", "visual", "config.yaml")
)

# Numero maximo de imagens em espera no buffer. Quando o buffer enche,
# a captura mais antiga e' descartada para dar lugar a mais recente.
V_DETECTION_BUFFER_MAX_SIZE = 5

# ARMAZENAMENTO PERMANENTE (PEN USB DE DADOS — separada da pen do venv)
# Organizada por aba (main/visual/acoustic/combined), cada uma com as
# suas subpastas. Os nomes dos ficheiros dentro de cada pasta seguem
# sempre o caminho da propria pasta como prefixo (ex.: main/video/ ->
# main_video_<timestamp>.mp4), para saber de onde veio cada ficheiro
# so' pelo nome.
PERMANENT_DATA_DIR = os.environ.get("PERMANENT_DATA_DIR", "/mnt/data/dataset")

# main/ -- gravacoes manuais do header (Gravar Video, Gravar Audio,
# Gravar Combinado), fora de qualquer modo de deteccao. A pasta inteira
# e' servida ao browser (ver /recordings/files no main.py), para a
# tabela de gravacoes poder ouvir, ver e descarregar os ficheiros.
MAIN_DATA_DIR = os.path.join(PERMANENT_DATA_DIR, "main")
MAIN_VIDEO_DIR = os.path.join(PERMANENT_DATA_DIR, "main", "video")
MAIN_AUDIO_DIR = os.path.join(PERMANENT_DATA_DIR, "main", "audio")
MAIN_COMBINED_DIR = os.path.join(PERMANENT_DATA_DIR, "main", "combined")

# visual/ -- so' o que o YOLO realmente detetou (sem pasta "raw": a
# imagem original sem anotacao ja nao e' guardada, so' a anotada).
# A pasta visual/ inteira e' servida ao browser (/visual/files no
# main.py), para a tabela de historico da aba poder ver e descarregar
# as imagens e os videos.
VISUAL_DATA_DIR = os.path.join(PERMANENT_DATA_DIR, "visual")
VISUAL_PHOTO_DETECAO_DIR = os.path.join(PERMANENT_DATA_DIR, "visual", "photo_detecao")
VISUAL_VIDEO_DETECAO_DIR = os.path.join(PERMANENT_DATA_DIR, "visual", "video_detecao")

# acoustic/ -- takes da aba Audio (gravacoes disparadas por deteccao).
# A pasta acoustic/ inteira e' servida ao browser (/acoustic/files no
# main.py), para a tabela de historico poder ouvir e descarregar.
ACOUSTIC_DATA_DIR = os.path.join(PERMANENT_DATA_DIR, "acoustic")
ACOUSTIC_TAKE_DIR = os.path.join(PERMANENT_DATA_DIR, "acoustic", "take_detecao")

# combined/ -- eventos do modo combinado, um por direcao, mais os
# relatorios de sessao.
# A pasta combined/ inteira e' servida ao browser (/combined/files no
# main.py), para a tabela de auditoria poder ver e descarregar os
# ficheiros de cada evento.
COMBINED_DATA_DIR = os.path.join(PERMANENT_DATA_DIR, "combined")
COMBINED_EVENTO_ACUSTICO_DIR = os.path.join(PERMANENT_DATA_DIR, "combined", "evento_acustico")
COMBINED_EVENTO_VISUAL_DIR = os.path.join(PERMANENT_DATA_DIR, "combined", "evento_visual")

for _permanent_subdir in (
    MAIN_VIDEO_DIR, MAIN_AUDIO_DIR, MAIN_COMBINED_DIR,
    VISUAL_PHOTO_DETECAO_DIR, VISUAL_VIDEO_DETECAO_DIR,
    ACOUSTIC_TAKE_DIR,
    COMBINED_EVENTO_ACUSTICO_DIR, COMBINED_EVENTO_VISUAL_DIR,
):
    os.makedirs(_permanent_subdir, exist_ok=True)

# DETECAO ACUSTICA
# Pasta com o modelo DFA treinado (dfa_model.npz) e as mascaras das
# classes (masks.npz), tal como o V_DETECTION_CONFIG_PATH aponta para o
# modelo visual.
ACOUSTIC_MODEL_DIR = os.environ.get(
    "ACOUSTIC_MODEL_DIR", os.path.join(BASE_DIR, "models", "acoustic")
)

# Dispositivo de entrada de audio a usar (indice ou parte do nome). None
# usa o microfone por omissao do sistema. Com dois microfones ligados tem
# de ser o nome do principal, senao o programa pode abrir o outro.
# Microfone principal: Logitech USB Microphone.
ACOUSTIC_INPUT_DEVICE = os.environ.get("ACOUSTIC_INPUT_DEVICE", "Logitech")

# NOMES DOS MICROFONES NOS FICHEIROS (so' gravacoes do header)
# O .wav do Gravar Audio e do Gravar Combinado leva no fim o nome do
# microfone que o gravou, por ex. main_combined_20260929_101500_trust.wav.
# Usa so' letras, numeros e "-" (o "_" separa as partes do nome).
MAIN_MICROPHONE_NAME = os.environ.get("MAIN_MICROPHONE_NAME", "logitech")
SECOND_MICROPHONE_NAME = os.environ.get("SECOND_MICROPHONE_NAME", "trust")

# 2.o microfone, gravado com o arecord (so' Gravar Audio e Gravar
# Combinado, e so' com a caixa "+ 2.º microfone" marcada no site). Nunca
# alimenta o modelo acustico. Pode ser:
#   - parte do nome completo do cartao, como aparece entre [ ] no
#     "arecord -l" (ex.: "Trust GXT 232"): o numero do cartao e'
#     procurado sempre que a gravacao comeca, por isso nao importa a
#     ordem em que os microfones foram ligados;
#   - um dispositivo ALSA completo (ex.: "plughw:CARD=Microphone_1,DEV=0").
# None desliga a opcao (a caixa aparece desativada no site).
SECOND_MICROPHONE_DEVICE = os.environ.get("SECOND_MICROPHONE_DEVICE", "Trust GXT 232")
SECOND_MICROPHONE_SAMPLE_RATE = 48000

# VIGILANCIA DOS SENSORES (ver sensor_monitor.py)
# Se o microfone nao entregar audio durante este tempo, conta como
# desligado. O worker le blocos de 1 s, por isso 10 s da' folga.
MICROPHONE_TIMEOUT_SECONDS = 10

# De quanto em quanto tempo se tenta voltar a abrir o microfone
# enquanto ele estiver em falta.
MICROPHONE_RETRY_SECONDS = 5

# Se a camara nao entregar frames durante este tempo, conta como
# desligada.
CAMERA_TIMEOUT_SECONDS = 10

# Brilho medio (0-255, plano Y da imagem) abaixo do qual a imagem conta
# como preta, e durante quanto tempo tem de ficar assim para avisar. O
# preto da camara fica perto de 16. A noite tambem da' este aviso.
CAMERA_DARK_BRIGHTNESS = 20
CAMERA_DARK_SECONDS = 10

# Tempo depois do arranque (ou de religar o microfone) antes de
# comecar a vigiar, para dar tempo a abrir os sensores.
SENSOR_STARTUP_GRACE_SECONDS = 20

# Latencia pedida ao PortAudio para o stream de entrada, em segundos
# (nao uma string "high"/"low" -- para este microfone USB, o preset
# "high" do proprio dispositivo era so' ~35ms, muito pouco). Precisa de
# ser maior que a pior pausa de CPU esperada no Pi -- o YOLO demora
# ~3-3.5s por imagem, por isso 5s da uma margem confortavel para o
# processo acustico nao perder amostras enquanto o YOLO corre.
AUDIO_INPUT_LATENCY_SECONDS = 5.0

# Tamanho maximo da fila de eventos "vespa detetada" (consumida pelo
# combined_controller no modo combinado). Fora do modo combinado
# ninguem consome a fila, por isso mantem-se pequena.
ACOUSTIC_EVENT_QUEUE_MAX_SIZE = 50

# Tamanho maximo da fila de blocos de audio do stream ao vivo. Pequeno
# de proposito: se o browser nao consumir a tempo, e' melhor perder
# blocos antigos do que acumular atraso.
AUDIO_STREAM_QUEUE_MAX_SIZE = 3

# STREAM DE VIDEO AO VIVO (MJPEG, stream "lores")
# Tamanho da imagem enviada ao browser. Nao e' a resolucao a que a
# camara trabalha (a stream "main", 1640x1232, essa nao muda): e' so' a
# copia reduzida que alimenta o stream.
STREAM_WIDTH = 1280
STREAM_HEIGHT = 960

# Quantos frames por segundo, no maximo, sao enviados ao browser. A
# camara continua a CAMERA_FPS; o stream envia so' alguns deles, e
# manda sempre o mais recente. Os frames a mais sao deitados fora e nao
# se acumulam -- e' isso que impede o video de ir ficando cada vez mais
# atrasado quando a ligacao nao aguenta o caudal.
STREAM_FPS = 8

# Qualidade do MJPEG, em bits por segundo. Este valor e' repartido
# pelos CAMERA_FPS frames que o encoder produz, por isso 6 Mbps a
# 15 fps dao cerca de 50 kB por imagem -- qualidade identica a' das
# gravacoes.
#
# Atencao: o caudal que vai mesmo para a rede e' este valor a multiplicar
# por STREAM_FPS/CAMERA_FPS (com os valores acima, cerca de 3 Mbps). 
# qualidade de cada imagem.
STREAM_BITRATE = 8000000
                 

# Janela de confirmacao visual apos uma deteccao acustica, no modo
# combinado: quanto tempo o YOLO continua a analisar os frames da
# camara a partir do momento da deteccao.
ACOUSTIC_CONFIRMATION_WINDOW_SECONDS = 30

# MODO COMBINADO
# Buffer de frames em memoria: quantos segundos antes da deteccao
# acustica ficam guardados, e a que ritmo (frames por segundo). Nao
# corre YOLO nestes frames -- so ficam prontos para se precisar deles.
FRAME_BUFFER_SECONDS = 10
FRAME_BUFFER_FPS = 1

# Nome da classe do modelo visual que corresponde a vespa asiatica
# (ver README/config.yaml do modelo) -- usada para contar confirmacoes
# visuais no combined_controller.
VISUAL_HORNET_CLASS_NAME = os.environ.get("VISUAL_HORNET_CLASS_NAME", "vvel")

# (As taxas de captura do modo combinado deixaram de ser constantes:
# vem dos campos "Taxa deteção Img" e "Taxa deteção Áudio" da aba, e
# valem tanto para o sensor principal como para o secundario durante a
# janela de confirmacao.)

# Duracao (s) de cada imagem no video montado a partir das imagens
# anotadas (modo continuo e clips de evento do modo combinado) --
# independente do intervalo de captura usado. Um intervalo de captura
# longo (por ex. 15s no modo continuo) resultaria num video lentissimo
# se cada frame ficasse visivel esse tempo todo; isto fixa sempre um
# ritmo rapido de reproducao, seja qual for o espacamento real das
# deteccoes.
VIDEO_FRAME_DISPLAY_SECONDS = 2

# FPS real a que a camara grava (FrameDurationLimits em camera.py).
# Usado tambem para o remuxe .h264 -> .mp4 das gravacoes ao vivo (vem
# do H264Encoder) -- os videos montados a partir de imagens usam antes
# 1 / VIDEO_FRAME_DISPLAY_SECONDS, o ritmo real desses. Sem indicar o
# fps certo no remuxe, o ffmpeg assume 25fps por omissao e a duracao
# do video final fica errada (um .h264 cru nao guarda essa informacao).
CAMERA_FPS = 15

# LIMIARES DE TEMPERATURA (graus Celsius) PARA O INDICADOR NO SITE
# Abaixo de TEMP_LOW_C: azul (fria/em repouso). Entre TEMP_LOW_C e
# TEMP_WARNING_C: verde (normal). Entre TEMP_WARNING_C e TEMP_CRITICAL_C:
# laranja (elevada, atencao). A partir de TEMP_CRITICAL_C: vermelho
# (critica -- o Pi 4 comeca a fazer throttling por volta dos 80-85 C).
TEMP_LOW_C = 40.0
TEMP_WARNING_C = 65.0
TEMP_CRITICAL_C = 75.0

# LIMIARES DE USO DE CPU (%) PARA O INDICADOR NO SITE
# Abaixo de CPU_WARNING_PCT: verde (normal). Entre CPU_WARNING_PCT e
# CPU_CRITICAL_PCT: laranja. A partir de CPU_CRITICAL_PCT: vermelho.
CPU_WARNING_PCT = 70.0
CPU_CRITICAL_PCT = 90.0

# LIMIARES DE OCUPACAO DA PEN DE DADOS (%) PARA O INDICADOR NO SITE
# Abaixo de DISK_WARNING_PCT: verde. Entre DISK_WARNING_PCT e
# DISK_CRITICAL_PCT: laranja. A partir de DISK_CRITICAL_PCT: vermelho.
DISK_WARNING_PCT = 80.0
DISK_CRITICAL_PCT = 95.0

# REGISTO DE NOTIFICACOES (painel central do header)
# Numero maximo de notificacoes guardadas em memoria. Quando enche, a
# mais antiga e' descartada. Nao persiste entre reinicios da app.
EVENT_LOG_MAX_SIZE = 300

# Tamanho maximo da fila por onde os workers enviam notificacoes para o
# processo principal. So' enche se ninguem ler o /events durante muito
# tempo; nesse caso as notificacoes novas sao descartadas (com aviso no
# terminal), para os workers nunca ficarem bloqueados.
EVENT_LOG_QUEUE_MAX_SIZE = 500

# Uma notificacao igual a anterior (mesma origem, nivel e texto) so'
# volta a aparecer no painel se tiverem passado pelo menos estes
# segundos. Evita que um erro repetido encha o painel.
EVENT_LOG_REPEAT_SECONDS = 30

# VIDEO FRAGMENTADO
# Sufixo dos ficheiros .mp4 fragmentados enquanto estao a ser gravados.
# Quando a gravacao termina, sao convertidos (remux, sem recodificar)
# para .mp4 normal com o nome final, e o fragmentado e' apagado. Se a
# app for abaixo a meio, os ficheiros com este sufixo que sobrarem ficam
# na pen como gravacoes "interrompidas" (nao sao convertidos sozinhos;
# o site tem um botao "Converter").
FRAGMENTED_VIDEO_SUFFIX = "_frag.mp4"

# Sufixo dado a um fragmentado que o ffmpeg nao conseguiu converter.
# O ficheiro e' mantido (pode ainda abrir no VLC), mas com outro nome,
# para nao voltar a ser tentado em cada arranque.
FAILED_FRAGMENTED_VIDEO_SUFFIX = "_frag_failed.mp4"

# TABELA DE GRAVACOES (header)
# Quantas gravacoes, no maximo, sao listadas (as mais recentes).
RECORDINGS_LIST_MAX_ITEMS = 50

# DETECAO CONTINUA EM VIDEO (aba Visual)
# Intervalo minimo entre deteccoes. Abaixo disto a fila do YOLO enche e
# comecam a ser descartadas capturas, o que daria uma falsa sensacao de
# cobertura (o YOLO leva ~3s por imagem no Pi 4).
VISUAL_MIN_DETECTION_INTERVAL_SECONDS = 4

# BUFFER CIRCULAR DE VIDEO (o "antes" da deteccao)
# O encoder grava sempre para um buffer em RAM; quando o YOLO deteta,
# o take comeca la' atras, no que ja esta guardado. A duracao do buffer
# e' calculada a partir da taxa de deteccao escolhida:
#   buffer = taxa + PRE_BUFFER_MARGIN_SECONDS (nunca menos que o minimo)
# A margem cobre o tempo de inferencia; a taxa cobre a espera ate a
# captura seguinte. Ver get_pre_buffer_seconds() no fim deste ficheiro.
PRE_BUFFER_MARGIN_SECONDS = 5
PRE_BUFFER_MIN_SECONDS = 10

# TAKES (o "depois" da deteccao)
# Duracao a gravar a partir da primeira deteccao; se houver nova
# deteccao nos ultimos TAKE_EXTEND_WINDOW_SECONDS, o take estende-se
# outra vez, ate ao maximo.
TAKE_DURATION_SECONDS = 60
TAKE_EXTEND_WINDOW_SECONDS = 15
TAKE_MAX_DURATION_SECONDS = 180

# Os takes de video (aba Visual e eventos do modo combinado) sao
# gravados diretamente na pen, com o video original. Ao lado fica um
# <nome>_detecoes.json com as deteccoes feitas AO VIVO durante o take
# (segundo do video, classe, confianca e caixas). As caixas nao sao
# desenhadas no video: o site desenha-as por cima do leitor, a partir
# desse .json.
LIVE_DETECTIONS_SUFFIX = "_detecoes.json"

# Quanto tempo cada caixa ao vivo fica visivel no leitor do site:
# metade antes e metade depois do instante da foto analisada.
LIVE_BOX_DISPLAY_SECONDS = 3

# Deteccoes ao vivo guardadas em memoria (segundos), para o take poder
# incluir as que aconteceram antes de abrir (o video comeca no buffer
# circular, antes do disparo).
LIVE_DETECTIONS_MEMORY_SECONDS = 120

# CLASSIFICACAO MANUAL (aba Classificacao)
# O YOLO corre de X em X frames num video ja gravado e escreve uma copia
# com as caixas desenhadas. So' corre quando se pede, na aba
# Classificacao, e com todos os modos de deteccao desligados.
CLASSIFICATION_DIR = os.path.join(PERMANENT_DATA_DIR, "classification")
os.makedirs(CLASSIFICATION_DIR, exist_ok=True)

CLASSIFIED_VIDEO_SUFFIX = "_classificado.mp4"
CLASSIFIED_NOTES_SUFFIX = "_classificado.json"

# Passo por omissao (frames). A 15 fps, 20 frames dao ~1,3 s: a caixa
# encontrada fica desenhada ate ao resultado seguinte.
ANNOTATE_FRAME_STEP = 20

# Valores iniciais para a estimativa de tempo, ate haver medicoes reais
# neste Pi (depois passam a ser usados os tempos medidos).
CLASSIFICATION_SECONDS_PER_INFERENCE = 3.0
CLASSIFICATION_SECONDS_PER_FRAME = 0.05

# Pastas onde a aba Classificacao procura videos originais. A chave e'
# o nome mostrado no site.
CLASSIFICATION_SOURCE_DIRS = {
    "Gravação vídeo": MAIN_VIDEO_DIR,
    "Gravação combinada": MAIN_COMBINED_DIR,
    "Visual": VISUAL_VIDEO_DETECAO_DIR,
    "Evento acústico": COMBINED_EVENTO_ACUSTICO_DIR,
    "Evento visual": COMBINED_EVENTO_VISUAL_DIR,
}

# QUALIDADE DOS VIDEOS GRAVADOS (bits por segundo)
# Vale para todos: as gravacoes do header, os takes e os videos
# classificados (com as caixas). E' preciso indica-lo explicitamente em todos --
# sem isto, o encoder de hardware do Pi usa o valor por omissao do
# ffmpeg (200 kbps) e o video sai muito pior do que a imagem que a
# camara deu.
#
# A 1640x1232 e 15 fps, 6 Mbps dao cerca de 45 MB por minuto de video.
# Baixar para 4000000 poupa um terco do espaco e quase nao se nota.
VIDEO_BITRATE = 6000000


# ABA AUDIO
# Intervalo minimo entre classificacoes. Ao contrario do YOLO, o
# classificador acustico e' rapido (decimas de segundo), por isso o
# limite real e' o tamanho do bloco de audio: 1 segundo. O main.py
# impede na mesma um intervalo mais curto do que a classificacao
# demorou de facto neste Pi (classification_duration_seconds).
ACOUSTIC_MIN_DETECTION_INTERVAL_SECONDS = 1.0

# Segundos de audio guardados em memoria antes do instante da
# deteccao: e' dai que o take de audio comeca. E' bem menor do que o do
# video porque a classificacao acustica responde no proprio segundo --
# estes segundos servem para apanhar o inicio do som da vespa, que ja
# vinha a acontecer antes de ser classificado.
ACOUSTIC_PRE_BUFFER_SECONDS = 5

# A duracao dos takes de audio segue as mesmas constantes dos takes de
# video (TAKE_DURATION_SECONDS, TAKE_EXTEND_WINDOW_SECONDS e
# TAKE_MAX_DURATION_SECONDS), para os dois modos se comportarem da
# mesma maneira.


# Duracao do buffer circular para uma dada taxa de deteccao.
def get_pre_buffer_seconds(detection_interval_seconds):
    pre_buffer_seconds = detection_interval_seconds + PRE_BUFFER_MARGIN_SECONDS
    return max(pre_buffer_seconds, PRE_BUFFER_MIN_SECONDS)
