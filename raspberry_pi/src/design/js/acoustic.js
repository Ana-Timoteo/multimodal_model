// ABA ÁUDIO
// Dois modos, desenhados a partir do /detection/acoustic/summary:
// "Deteção Áudio" (só escuta e regista) e "Gravar Deteção Áudio" (grava
// um take a cada deteção, começando nos segundos guardados em memória).

const ACOUSTIC_MODES = ["detection", "take"];

const ACOUSTIC_MODE_NAMES = {
    "detection": "Deteção",
    "take": "Take"
};

// Onde o servidor serve os takes de áudio.
const ACOUSTIC_FILES_URL = "/acoustic/files/";

// Quanto tempo (s) o sinal fica verde depois de uma deteção.
const ACOUSTIC_SIGNAL_GREEN_SECONDS = 10;

let acousticSummary = null;
let acousticClockOffset = 0;
let acousticRequestPending = false;

let latestAcousticHistoryText = "";

// Momento (s) da última deteção já mostrada, para o sinal ficar verde.
let acousticLastDetectionAt = 0;
let latestAcousticDetectionTimestamp = null;


function renderAcousticButtons() {
    if (!acousticSummary) {
        return;
    }

    const serverNow = Date.now() / 1000 + acousticClockOffset;
    const activeMode = acousticSummary.mode;
    const busyMessage = acousticSummary.busy_message;

    for (let i = 0; i < ACOUSTIC_MODES.length; i++) {
        const mode = ACOUSTIC_MODES[i];
        const isOn = activeMode === mode;
        const isBlocked = busyMessage !== null || (activeMode !== null && !isOn);

        let stateText = "OFF";

        if (isOn && acousticSummary.started_at) {
            stateText = "ON " + formatDuration(serverNow - acousticSummary.started_at);

            if (acousticSummary.take && acousticSummary.take.recording) {
                stateText = stateText + " · take " + formatDuration(acousticSummary.take.seconds);
            }
        }

        let blockedReason = busyMessage;
        if (!blockedReason && isBlocked) {
            blockedReason = "Bloqueado: já há um modo ligado";
        }

        setToggle("acoustic-" + mode, isOn, stateText, isBlocked, blockedReason || "");
    }

    renderAcousticSignal(activeMode !== null);
    renderAcousticCounts();
}


// Sinal redondo ao lado dos botões: azul em escuta, verde quando acabou
// de detetar, apagado quando nenhum modo está ligado.
function renderAcousticSignal(isListening) {
    const signal = document.getElementById("acoustic-signal");
    const nowSeconds = Date.now() / 1000;

    signal.className = "listen-signal";

    if (nowSeconds - acousticLastDetectionAt < ACOUSTIC_SIGNAL_GREEN_SECONDS) {
        signal.classList.add("detected");
        signal.title = "Vespa detetada";
    } else if (isListening) {
        signal.classList.add("listening");
        signal.title = "Em escuta";
    } else {
        signal.title = "Parado";
    }
}


function renderAcousticCounts() {
    const countsElement = document.getElementById("acoustic-counts");
    const parts = [];

    const classCounts = acousticSummary.class_counts || {};

    for (const className in classCounts) {
        parts.push(speciesName(className) + ": " + classCounts[className]);
    }

    if (acousticSummary.classification_duration_seconds) {
        parts.push("classificação: " + acousticSummary.classification_duration_seconds.toFixed(2) + " s");
    }

    countsElement.innerText = parts.join(" · ");
}


function refreshAcousticSummary() {
    fetch("/detection/acoustic/summary")
        .then(response => response.json())
        .then(data => {
            acousticSummary = data;
            acousticClockOffset = data.server_time - Date.now() / 1000;

            // Classificação nova de vespa: o sinal fica verde.
            if (data.latest_label === "asian_hornet"
                && data.latest_timestamp !== latestAcousticDetectionTimestamp) {
                latestAcousticDetectionTimestamp = data.latest_timestamp;
                acousticLastDetectionAt = Date.now() / 1000;
            }

            renderAcousticButtons();
        })
        .catch(error => {
            console.error(error);
        });
}


// Lê a taxa de deteção do campo, respeitando o mínimo que o servidor
// aceita (o bloco de 1 s, ou o tempo que a classificação demora aqui).
function getAcousticInterval() {
    const intervalInput = document.getElementById("acoustic-interval");
    let minimum = 1;

    if (acousticSummary && acousticSummary.min_interval_seconds) {
        minimum = Math.ceil(acousticSummary.min_interval_seconds);
    }

    let interval = parseFloat(intervalInput.value);

    if (isNaN(interval) || interval < minimum) {
        interval = minimum;
        intervalInput.value = minimum;
    }

    return interval;
}


function sendAcousticRequest(url) {
    acousticRequestPending = true;

    return fetch(url)
        .then(response => response.json())
        .then(data => {
            if (data.success === false && data.message) {
                addLocalNotification("error", data.message);
            }
            return data;
        })
        .catch(error => {
            console.error(error);
            addLocalNotification("error", "Erro de comunicação com o Pi");
        })
        .finally(() => {
            acousticRequestPending = false;
            refreshAcousticSummary();
            refreshAcousticHistory();
            refreshEvents();
        });
}


function toggleAcousticMode(mode) {
    if (acousticRequestPending || !acousticSummary) {
        return;
    }

    const activeMode = acousticSummary.mode;

    if (activeMode === mode) {
        sendAcousticRequest("/detection/acoustic/stop");
    } else if (activeMode === null) {
        sendAcousticRequest("/detection/acoustic/start?mode=" + mode
                            + "&interval_seconds=" + getAcousticInterval());
    }
}


// HISTÓRICO
function renderAcousticHistory(historyList) {
    const listElement = document.getElementById("acoustic-history-list");
    listElement.innerHTML = "";

    if (historyList.length === 0) {
        const emptyLine = document.createElement("div");
        emptyLine.className = "table-empty";
        emptyLine.innerText = "Sem deteções ainda";
        listElement.appendChild(emptyLine);
        return;
    }

    for (let i = 0; i < historyList.length; i++) {
        const entry = historyList[i];

        const row = document.createElement("div");
        row.className = "table-row";

        const timeCell = document.createElement("span");
        timeCell.innerText = formatRecordingTime(entry.timestamp);

        const modeCell = document.createElement("span");
        modeCell.innerText = ACOUSTIC_MODE_NAMES[entry.mode] || "Deteção";

        const detectionCell = document.createElement("span");
        detectionCell.innerText = describeAcousticEntry(entry);
        detectionCell.title = detectionCell.innerText;

        const actionsCell = document.createElement("span");

        if (entry.file) {
            const fileUrl = ACOUSTIC_FILES_URL + entry.file;

            const listenButton = document.createElement("button");
            listenButton.className = "recording-action";
            listenButton.innerText = "Ouvir";
            listenButton.onclick = function () {
                showInViewer(entry.file, null, null, fileUrl);
            };
            actionsCell.appendChild(listenButton);

            actionsCell.appendChild(createDownloadLink("Download", fileUrl));

            if (entry.notes_file) {
                actionsCell.appendChild(
                    createDownloadLink("Notas", ACOUSTIC_FILES_URL + entry.notes_file)
                );
            }
        } else {
            // Modo "Deteção Áudio": só escuta e regista, não grava nada.
            actionsCell.className = "recording-status";
            actionsCell.innerText = "— sem gravação";
            actionsCell.title = "Este modo só regista a deteção. "
                + "Para ficar com o som, usa o modo Gravar Deteção Áudio.";
        }

        row.appendChild(timeCell);
        row.appendChild(modeCell);
        row.appendChild(detectionCell);
        row.appendChild(actionsCell);

        listElement.appendChild(row);
    }
}


// Uma linha de take resume o ficheiro; uma linha de deteção mostra a
// confiança da classificação.
function describeAcousticEntry(entry) {
    if (entry.mode === "take") {
        return entry.detection_count + "x " + speciesName(entry.label)
            + " · " + entry.duration_seconds + " s";
    }

    let text = speciesName(entry.label);

    if (entry.confidence_pct !== null && entry.confidence_pct !== undefined) {
        text = text + " (" + entry.confidence_pct.toFixed(0) + "%)";
    }

    return text;
}


function refreshAcousticHistory() {
    fetch("/detection/acoustic/history")
        .then(response => response.json())
        .then(data => {
            const historyText = JSON.stringify(data.history);

            if (historyText === latestAcousticHistoryText) {
                return;
            }

            latestAcousticHistoryText = historyText;
            renderAcousticHistory(data.history);
        })
        .catch(error => {
            console.error(error);
        });
}
