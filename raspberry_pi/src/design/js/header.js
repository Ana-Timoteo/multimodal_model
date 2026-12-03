// STREAM DE AUDIO
// Não é um <audio> a apontar para um URL contínuo (o formato .wav
// não se presta bem a isso) — em vez disso, vamos buscar um bloco
// de ~1s de cada vez e agendamo-los para tocar em sequência com a
// Web Audio API, o que dá um efeito "quase ao vivo" (1-2s de
// atraso) de forma fiável em qualquer browser.
let audioContext = null;
let audioStreamActive = false;
let nextAudioPlayTime = 0;


function pollAudioChunk() {
    if (!audioStreamActive) {
        return;
    }

    fetch("/audio_feed/chunk")
        .then(response => {
            if (response.status === 204) {
                return null;
            }
            return response.arrayBuffer();
        })
        .then(arrayBuffer => {
            if (!arrayBuffer || !audioContext) {
                return;
            }

            audioContext.decodeAudioData(arrayBuffer, (decodedBuffer) => {
                const source = audioContext.createBufferSource();
                source.buffer = decodedBuffer;
                source.connect(audioContext.destination);

                const startAt = Math.max(nextAudioPlayTime, audioContext.currentTime);
                source.start(startAt);
                nextAudioPlayTime = startAt + decodedBuffer.duration;
            }, (error) => {
                console.error("Erro a descodificar áudio:", error);
            });
        })
        .catch(error => {
            console.error(error);
        })
        .finally(() => {
            if (audioStreamActive) {
                setTimeout(pollAudioChunk, 200);
            }
        });
}


// ESTADO GERAL E BOTOES TOGGLE
// Todos os botoes do header sao desenhados a partir do /state,
// para mostrarem sempre o estado real do Pi (mesmo depois de
// recarregar a pagina ou com outro dispositivo a mexer).

const RECORDING_TYPES = ["video", "audio", "combined"];

const RECORDING_BUTTON_NAMES = {
    "video": "Gravar Vídeo",
    "audio": "Gravar Áudio",
    "combined": "Gravar Combinado"
};

const TAB_NAMES = ["visual", "acoustic", "combined", "classification"];

// Quanto tempo (s) uma aba pisca a verde depois de uma deteccao.
const TAB_DETECTION_BLINK_SECONDS = 10;

let latestState = null;

// Diferenca entre o relogio do Pi e o deste dispositivo (s), para
// os cronometros nao dependerem da hora do telemovel/PC.
let serverClockOffset = 0;

// Enquanto um clique esta a espera de resposta, os botoes ficam
// desativados (evita dois pedidos seguidos com duplo clique).
let headerRequestPending = false;

// Hora (ms) da ultima acao num botao. Um /state pedido antes
// disso e' ignorado quando chega, para o botao nao "voltar atras"
// por um instante com um estado antigo.
let lastHeaderActionAt = 0;

const tabDetectedUntil = {
    "visual": 0,
    "acoustic": 0,
    "combined": 0,
    "classification": 0
};


// Formata segundos como mm:ss (ou h:mm:ss a partir de 1 hora).
function formatDuration(totalSeconds) {
    totalSeconds = Math.max(0, Math.floor(totalSeconds));

    const hours = Math.floor(totalSeconds / 3600);
    const minutes = Math.floor((totalSeconds % 3600) / 60);
    const seconds = totalSeconds % 60;

    const minutesText = String(minutes).padStart(2, "0");
    const secondsText = String(seconds).padStart(2, "0");

    if (hours > 0) {
        return hours + ":" + minutesText + ":" + secondsText;
    }
    return minutesText + ":" + secondsText;
}


// Aplica o aspeto de um botao toggle: verde se ligado, texto de
// estado por baixo do nome, e desativado se estiver bloqueado.
function setToggle(buttonId, isOn, stateText, isBlocked, blockedReason) {
    const button = document.getElementById(buttonId);

    if (isOn) {
        button.classList.add("on");
    } else {
        button.classList.remove("on");
    }

    button.querySelector(".toggle-state").innerText = stateText;
    button.disabled = isBlocked || headerRequestPending;

    if (isBlocked) {
        button.title = blockedReason;
    } else {
        button.title = "";
    }
}


// Mostra ou esconde a imagem do stream, conforme o estado do Pi.
// Enquanto se esta a ver uma gravacao, o ecra fica com ela (ver
// recordings.js) e esta funcao nao lhe toca.
function updateCameraImage(cameraOn) {
    if (window.playbackActive === true) {
        return;
    }

    const cameraImage = document.getElementById("camera");
    const placeholder = document.getElementById("camera-placeholder");
    const isShowing = cameraImage.dataset.streaming === "yes";

    if (cameraOn && !isShowing) {
        cameraImage.src = "/video_feed?t=" + Date.now();
        cameraImage.dataset.streaming = "yes";
        cameraImage.style.display = "block";
        placeholder.style.display = "none";
        document.getElementById("camera-box").classList.remove("off");
    }

    if (!cameraOn && isShowing) {
        cameraImage.removeAttribute("src");
        cameraImage.dataset.streaming = "no";
        cameraImage.style.display = "none";
        placeholder.style.display = "inline";
        document.getElementById("camera-box").classList.add("off");
    }
}


// Desenha os indicadores das abas: verde a piscar durante uns
// segundos depois de uma deteccao; azul se houver um processo
// ativo nessa aba.
function renderTabDots() {
    const nowSeconds = Date.now() / 1000;

    for (let i = 0; i < TAB_NAMES.length; i++) {
        const tabName = TAB_NAMES[i];
        const dot = document.getElementById("tab-dot-" + tabName);

        dot.className = "tab-dot";

        if (nowSeconds < tabDetectedUntil[tabName]) {
            dot.classList.add("detected");
        } else if (latestState && latestState.tabs[tabName].active) {
            dot.classList.add("active");
        }
    }
}


function markTabDetection(source) {
    if (tabDetectedUntil[source] === undefined) {
        return;
    }

    tabDetectedUntil[source] = Date.now() / 1000 + TAB_DETECTION_BLINK_SECONDS;
    renderTabDots();
}


// Redesenha o header a partir do ultimo /state. Corre a cada
// segundo, para os cronometros avancarem entre pedidos.
function renderHeader() {
    renderTabDots();

    // Vem antes do "if": também avisa quando o Pi nunca respondeu.
    renderSensorAlerts();

    if (!latestState) {
        return;
    }

    const serverNow = Date.now() / 1000 + serverClockOffset;

    renderProcessingBanner(latestState.processing || []);

    // Stream da camara
    const cameraOn = latestState.stream.camera;
    setToggle("toggle-camera-stream", cameraOn, cameraOn ? "ON" : "OFF", false, "");
    updateCameraImage(cameraOn);

    // Stream do microfone. O som so' toca num dispositivo depois de
    // um clique nele (regra dos browsers para o audio); se o stream
    // foi ligado noutro sitio, um clique aqui comeca a ouvir.
    const microphoneOn = latestState.stream.microphone;

    if (!microphoneOn && audioStreamActive && !headerRequestPending) {
        stopLocalAudioPlayback();
    }

    let microphoneText = "OFF";
    if (microphoneOn && audioStreamActive) {
        microphoneText = "ON";
    } else if (microphoneOn) {
        microphoneText = "ON · clica para ouvir";
    }
    setToggle("toggle-microphone-stream", microphoneOn, microphoneText, false, "");

    // Gravacoes: no maximo uma ligada; as outras ficam bloqueadas.
    const activeType = latestState.recording.type;

    for (let i = 0; i < RECORDING_TYPES.length; i++) {
        const recordingType = RECORDING_TYPES[i];
        const isOn = activeType === recordingType;
        const isBlocked = activeType !== null && !isOn;

        let stateText = "OFF";
        if (isOn) {
            stateText = "ON " + formatDuration(serverNow - latestState.recording.started_at);
        }

        let blockedReason = "";
        if (isBlocked) {
            blockedReason = "Bloqueado: " + RECORDING_BUTTON_NAMES[activeType] + " está ligado";
        }

        setToggle("toggle-recording-" + recordingType, isOn, stateText, isBlocked, blockedReason);
    }

    renderSecondMicrophoneOption();
}


// Caixa "+ 2.º microfone": só dá para mudar com nenhuma gravação ligada
// e com o 2.º microfone configurado no config.py. Enquanto grava, fica
// verde se o 2.º microfone estiver mesmo a gravar.
function renderSecondMicrophoneOption() {
    const option = document.getElementById("second-microphone-option");
    const checkbox = document.getElementById("second-microphone-checkbox");
    const recordingState = latestState.recording;

    const configured = recordingState.second_microphone_configured === true;
    const recordingActive = recordingState.type !== null;

    const secondMicrophoneRecording = recordingState.second_microphone_active === true;

    checkbox.disabled = !configured || recordingActive;
    option.classList.toggle("disabled", checkbox.disabled && !secondMicrophoneRecording);
    option.classList.toggle("active", secondMicrophoneRecording);

    if (!configured) {
        checkbox.checked = false;
        option.title = "2.º microfone não configurado (SECOND_MICROPHONE_DEVICE no config.py)";
    } else if (recordingState.second_microphone_active) {
        option.title = "O 2.º microfone está a gravar";
    } else if (recordingActive) {
        option.title = "Só dá para mudar com as gravações desligadas";
    } else {
        option.title = "Grava também o 2.º microfone no Gravar Áudio e no Gravar Combinado";
    }
}


// Faixa de aviso enquanto há vídeos a ser convertidos: nessa altura o
// programa não deve ser desligado (o vídeo ficava por converter).
function renderProcessingBanner(videoNames) {
    const banner = document.getElementById("processing-banner");

    if (videoNames.length === 0) {
        banner.style.display = "none";
        return;
    }

    let text = "A processar " + videoNames.length + " vídeo";
    if (videoNames.length > 1) {
        text = text + "s";
    }
    text = text + " — não desligues o programa até terminar";

    banner.innerText = text;
    banner.title = videoNames.join("\n");
    banner.style.display = "block";
}


// AVISO DE SENSORES EM FALTA
// Faixa vermelha e um bip de SENSOR_ALERT_BEEP_SECONDS em
// SENSOR_ALERT_BEEP_SECONDS segundos enquanto o microfone ou a câmara
// estiverem em falta, ou enquanto o site estiver sem ligação ao Pi.
// "Silenciar" cala o bip até mudar o conjunto de falhas (a faixa fica).
const SENSOR_ALERT_BEEP_SECONDS = 30;

// Sem resposta do /state durante este tempo conta como sem ligação.
const CONNECTION_LOST_SECONDS = 15;

let lastStateReceivedAt = Date.now();
let lastSensorBeepAt = 0;
let mutedSensorAlertKey = null;
let currentSensorAlertKey = "";
let sensorAlertAudioContext = null;


// Os browsers só deixam tocar som depois de um clique na página. Ao
// primeiro clique prepara-se o som, para o bip já poder tocar depois.
document.addEventListener("click", function () {
    if (sensorAlertAudioContext === null) {
        try {
            sensorAlertAudioContext = new (window.AudioContext || window.webkitAudioContext)();
        } catch (error) {
            console.error(error);
            return;
        }
    }

    if (sensorAlertAudioContext.state === "suspended") {
        sensorAlertAudioContext.resume();
    }
});


// Dois bips curtos (880 Hz).
function playSensorAlertBeep() {
    if (sensorAlertAudioContext === null || sensorAlertAudioContext.state !== "running") {
        return;
    }

    const startTime = sensorAlertAudioContext.currentTime;

    for (let i = 0; i < 2; i++) {
        const oscillator = sensorAlertAudioContext.createOscillator();
        const gain = sensorAlertAudioContext.createGain();

        oscillator.frequency.value = 880;
        gain.gain.value = 0.3;

        oscillator.connect(gain);
        gain.connect(sensorAlertAudioContext.destination);

        const beepStart = startTime + i * 0.3;
        oscillator.start(beepStart);
        oscillator.stop(beepStart + 0.15);
    }
}


function formatAlertTime(epochSeconds) {
    const date = new Date(epochSeconds * 1000);
    const hours = String(date.getHours()).padStart(2, "0");
    const minutes = String(date.getMinutes()).padStart(2, "0");
    return hours + ":" + minutes;
}


// Texto de cada falha, em português, a partir do código do servidor.
function getSensorAlertTexts() {
    const alerts = [];
    const secondsWithoutState = (Date.now() - lastStateReceivedAt) / 1000;

    if (secondsWithoutState > CONNECTION_LOST_SECONDS) {
        const lostAt = formatAlertTime((lastStateReceivedAt / 1000));
        alerts.push({ key: "connection", text: "⚠ Sem ligação ao Pi desde " + lostAt });
        // Sem ligação, o estado dos sensores já não é de confiança.
        return alerts;
    }

    if (!latestState || !latestState.sensors) {
        return alerts;
    }

    const microphone = latestState.sensors.microphone;

    if (microphone && !microphone.ok) {
        const since = formatAlertTime(microphone.since);
        let text = "⚠ Microfone desligado desde " + since + " — a tentar religar…";

        if (microphone.reason === "no_audio") {
            text = "⚠ Microfone sem som desde " + since + " — a tentar religar…";
        }
        alerts.push({ key: "microphone-" + microphone.reason, text: text });
    }

    const camera = latestState.sensors.camera;

    if (camera && !camera.ok) {
        const since = formatAlertTime(camera.since);
        let text = "⚠ Câmara sem imagens desde " + since + " — verifica o cabo e reinicia o programa";

        if (camera.reason === "dark") {
            text = "⚠ Imagem da câmara preta desde " + since + " — verifica o cabo (ou é de noite)";
        }
        alerts.push({ key: "camera-" + camera.reason, text: text });
    }

    return alerts;
}


function renderSensorAlerts() {
    const banner = document.getElementById("sensor-alert-banner");
    const lines = document.getElementById("sensor-alert-lines");
    const muteButton = document.getElementById("sensor-alert-mute");

    const alerts = getSensorAlertTexts();

    if (alerts.length === 0) {
        banner.style.display = "none";
        currentSensorAlertKey = "";
        mutedSensorAlertKey = null;
        return;
    }

    const alertKeys = [];
    const alertTexts = [];

    for (let i = 0; i < alerts.length; i++) {
        alertKeys.push(alerts[i].key);
        alertTexts.push(alerts[i].text);
    }

    const alertKey = alertKeys.join("|");
    const isNewAlert = alertKey !== currentSensorAlertKey;
    currentSensorAlertKey = alertKey;

    lines.innerText = alertTexts.join("\n");
    banner.style.display = "flex";

    const isMuted = mutedSensorAlertKey === alertKey;
    muteButton.innerText = isMuted ? "Som desligado" : "Silenciar";
    muteButton.disabled = isMuted;

    if (isMuted) {
        return;
    }

    // Toca logo que aparece uma falha nova, e depois de 30 em 30 s.
    const now = Date.now();

    if (isNewAlert || now - lastSensorBeepAt >= SENSOR_ALERT_BEEP_SECONDS * 1000) {
        lastSensorBeepAt = now;
        playSensorAlertBeep();
    }
}


function muteSensorAlertSound() {
    mutedSensorAlertKey = currentSensorAlertKey;
    renderSensorAlerts();
}


function refreshState() {
    const requestStartedAt = Date.now();

    fetch("/state")
        .then(response => response.json())
        .then(data => {
            if (requestStartedAt < lastHeaderActionAt) {
                return;
            }

            latestState = data;
            lastStateReceivedAt = Date.now();
            serverClockOffset = data.server_time - Date.now() / 1000;
            renderHeader();
        })
        .catch(error => {
            console.error(error);
        });
}


// Envia o pedido de um botao do header e, no fim, volta a ler o
// estado. Os erros do servidor ja chegam ao painel pelo /events;
// aqui so' se regista a falha de comunicacao.
function sendHeaderRequest(url) {
    headerRequestPending = true;
    lastHeaderActionAt = Date.now();
    renderHeader();

    fetch(url)
        .then(response => response.json())
        .catch(error => {
            console.error(error);
            addLocalNotification("error", "Erro de comunicação com o Pi");
        })
        .finally(() => {
            headerRequestPending = false;
            lastHeaderActionAt = Date.now();
            refreshState();
            refreshEvents();
            refreshRecordings();
        });
}


function toggleCameraStream() {
    if (!latestState || headerRequestPending) {
        return;
    }

    if (latestState.stream.camera) {
        sendHeaderRequest("/video_feed/stop");
    } else {
        sendHeaderRequest("/video_feed/start");
    }
}


// Liga o som neste dispositivo. Tem de ser chamado dentro do
// clique (o browser so' deixa criar o AudioContext nessa altura).
function startLocalAudioPlayback() {
    if (audioStreamActive) {
        return;
    }

    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    nextAudioPlayTime = audioContext.currentTime;
    audioStreamActive = true;
    pollAudioChunk();
}


function stopLocalAudioPlayback() {
    audioStreamActive = false;

    if (audioContext) {
        audioContext.close();
        audioContext = null;
    }
}


function toggleMicrophoneStream() {
    if (!latestState || headerRequestPending) {
        return;
    }

    const microphoneOn = latestState.stream.microphone;

    // Ligado noutro dispositivo: so' comeca a ouvir aqui.
    if (microphoneOn && !audioStreamActive) {
        startLocalAudioPlayback();
        renderHeader();
        return;
    }

    if (microphoneOn) {
        stopLocalAudioPlayback();
        sendHeaderRequest("/audio_feed/stop");
    } else {
        startLocalAudioPlayback();
        sendHeaderRequest("/audio_feed/start");
    }
}


function toggleRecording(recordingType) {
    if (!latestState || headerRequestPending) {
        return;
    }

    const activeType = latestState.recording.type;

    if (activeType === recordingType) {
        sendHeaderRequest("/recording/stop");
    } else if (activeType === null) {
        let url = "/recording/start?type=" + recordingType;

        // O 2.º microfone só conta no áudio e no combinado.
        const useSecondMicrophone = document.getElementById("second-microphone-checkbox").checked;
        if (useSecondMicrophone && recordingType !== "video") {
            url = url + "&second_microphone=true";
        }

        sendHeaderRequest(url);
    }
}


// TEMPERATURA, CPU E PEN

// Classe de cor de um valor, conforme os limiares do servidor.
function thresholdClass(value, thresholds) {
    if (value >= thresholds.critical) {
        return "status-critical";
    }
    if (value >= thresholds.warning) {
        return "status-warning";
    }
    return "status-ok";
}


function refreshSystemStatus() {
    fetch("/system/status")
        .then(response => response.json())
        .then(data => {
            const temperatureIndicator = document.getElementById("temperature-indicator");
            const cpuIndicator = document.getElementById("cpu-indicator");
            const diskIndicator = document.getElementById("disk-indicator");

            if (!data.success) {
                temperatureIndicator.innerText = "Temperatura: indisponível";
                cpuIndicator.innerText = "CPU: indisponível";
                diskIndicator.innerText = "Pen: indisponível";
                return;
            }

            // Temperatura (tem mais um nivel: azul quando esta fria)
            const temperature = data.temperature_c;
            let temperatureClass = thresholdClass(temperature, data.temperature_thresholds);
            if (temperature < data.temperature_thresholds.low) {
                temperatureClass = "status-cold";
            }

            temperatureIndicator.className = "status-indicator " + temperatureClass;
            temperatureIndicator.innerText =
                "Temperatura: " + temperature.toFixed(1) + "°C"
                + " (máx: " + data.max_temperature_c.toFixed(1) + "°C)";

            // CPU
            if (data.cpu_usage_pct === null) {
                cpuIndicator.innerText = "CPU: a medir...";
            } else {
                const cpuClass = thresholdClass(data.cpu_usage_pct, data.cpu_thresholds);
                cpuIndicator.className = "status-indicator " + cpuClass;
                cpuIndicator.innerText =
                    "CPU: " + data.cpu_usage_pct.toFixed(0) + "%"
                    + " (máx: " + data.max_cpu_usage_pct.toFixed(0) + "%)";
            }

            // Pen de dados (vermelho se nao estiver montada)
            if (!data.disk_is_external_drive) {
                diskIndicator.className = "status-indicator status-critical";
                diskIndicator.innerText = "Pen: não montada";
            } else {
                const diskClass = thresholdClass(data.disk_used_pct, data.disk_thresholds);
                diskIndicator.className = "status-indicator " + diskClass;
                diskIndicator.innerText =
                    "Pen: " + data.disk_used_pct.toFixed(0) + "%"
                    + " (" + data.disk_used_gb.toFixed(1) + " / " + data.disk_total_gb.toFixed(1) + " GB)";
            }
        })
        .catch(error => {
            console.error(error);
        });
}
