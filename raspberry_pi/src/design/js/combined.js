// ABA COMBINADA
// Quatro modos de validação cruzada, desenhados a partir do
// /detection/combined/summary. O sensor principal trabalha sempre; o
// outro só durante a janela de confirmação, a seguir a um disparo.

const COMBINED_MODES = ["acoustic", "visual", "acoustic_record", "visual_record"];

const COMBINED_MODE_NAMES = {
    "acoustic": "Evento Acústico",
    "visual": "Evento Visual",
    "acoustic_record": "Gravar Ev. Acústico",
    "visual_record": "Gravar Ev. Visual"
};

// Onde o servidor serve os ficheiros dos eventos.
const COMBINED_FILES_URL = "/combined/files/";

let combinedSummary = null;
let combinedClockOffset = 0;
let combinedRequestPending = false;

let latestCombinedHistoryText = "";


function renderCombinedButtons() {
    if (!combinedSummary) {
        return;
    }

    const serverNow = Date.now() / 1000 + combinedClockOffset;
    const activeMode = combinedSummary.mode;
    const busyMessage = combinedSummary.busy_message;
    const eventState = combinedSummary.event || {};

    for (let i = 0; i < COMBINED_MODES.length; i++) {
        const mode = COMBINED_MODES[i];
        const isOn = activeMode === mode;
        const isBlocked = busyMessage !== null || (activeMode !== null && !isOn);

        let stateText = "OFF";

        if (isOn && combinedSummary.started_at) {
            stateText = "ON " + formatDuration(serverNow - combinedSummary.started_at);

            if (eventState.in_window) {
                stateText = stateText + " · a confirmar";
            }
        }

        let blockedReason = busyMessage;
        if (!blockedReason && isBlocked) {
            blockedReason = "Bloqueado: já há um modo ligado";
        }

        setToggle("combined-" + mode, isOn, stateText, isBlocked, blockedReason || "");
        renderSensorSquares(mode, isOn, eventState);
    }

    renderCombinedSignal(activeMode !== null, eventState);
    renderCombinedNote();
}


// Os dois quadradinhos de cada botão (áudio | imagem): cinzento
// enquanto esse sensor não detetou, verde quando detetou. Só têm
// significado no modo que está ligado.
function renderSensorSquares(mode, isOn, eventState) {
    const button = document.getElementById("combined-" + mode);
    const squares = button.querySelectorAll(".sensor-square");

    for (let i = 0; i < squares.length; i++) {
        const square = squares[i];
        const sensor = square.dataset.sensor;

        square.classList.remove("detected");

        if (!isOn) {
            continue;
        }

        if (sensor === "acoustic" && eventState.acoustic_detected) {
            square.classList.add("detected");
        }

        if (sensor === "visual" && eventState.visual_detected) {
            square.classList.add("detected");
        }
    }
}


// Indicador global: azul em escuta/espera, verde só quando ambos os
// sensores confirmaram o evento em curso.
function renderCombinedSignal(isRunning, eventState) {
    const signal = document.getElementById("combined-signal");
    signal.className = "listen-signal";

    if (!isRunning) {
        signal.title = "Parado";
        return;
    }

    if (eventState.acoustic_detected && eventState.visual_detected) {
        signal.classList.add("detected");
        signal.title = "Confirmado pelos dois sensores";
        return;
    }

    signal.classList.add("listening");
    signal.title = "Em escuta";
}


function renderCombinedNote() {
    const noteElement = document.getElementById("combined-note");
    const eventState = combinedSummary.event || {};

    if (combinedSummary.mode === null) {
        noteElement.innerText = "";
        return;
    }

    if (eventState.in_window) {
        noteElement.innerText = "Evento em curso: à espera da confirmação do outro sensor";
        return;
    }

    noteElement.innerText = "À espera de um disparo do sensor principal";
}


function refreshCombinedSummary() {
    fetch("/detection/combined/summary")
        .then(response => response.json())
        .then(data => {
            combinedSummary = data;
            combinedClockOffset = data.server_time - Date.now() / 1000;
            renderCombinedButtons();
        })
        .catch(error => {
            console.error(error);
        });
}


// Lê as duas taxas, respeitando os mínimos de cada sensor.
function getCombinedIntervals() {
    const imageInput = document.getElementById("combined-image-interval");
    const audioInput = document.getElementById("combined-audio-interval");

    let minimumImage = 4;
    let minimumAudio = 1;

    if (combinedSummary) {
        minimumImage = combinedSummary.min_image_interval_seconds;
        minimumAudio = Math.ceil(combinedSummary.min_audio_interval_seconds);
    }

    let imageInterval = parseFloat(imageInput.value);
    let audioInterval = parseFloat(audioInput.value);

    if (isNaN(imageInterval) || imageInterval < minimumImage) {
        imageInterval = minimumImage;
        imageInput.value = minimumImage;
    }

    if (isNaN(audioInterval) || audioInterval < minimumAudio) {
        audioInterval = minimumAudio;
        audioInput.value = minimumAudio;
    }

    return {"image": imageInterval, "audio": audioInterval};
}


function sendCombinedRequest(url) {
    combinedRequestPending = true;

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
            combinedRequestPending = false;
            refreshCombinedSummary();
            refreshCombinedHistory();
            refreshEvents();
        });
}


function toggleCombinedMode(mode) {
    if (combinedRequestPending || !combinedSummary) {
        return;
    }

    const activeMode = combinedSummary.mode;

    if (activeMode === mode) {
        sendCombinedRequest("/detection/combined/stop");
    } else if (activeMode === null) {
        const intervals = getCombinedIntervals();

        sendCombinedRequest("/detection/combined/start?mode=" + mode
                            + "&image_interval_seconds=" + intervals.image
                            + "&audio_interval_seconds=" + intervals.audio);
    }
}


// HISTÓRICO (tabela de auditoria)
function renderCombinedHistory(historyList) {
    const listElement = document.getElementById("combined-history-list");
    listElement.innerHTML = "";

    if (historyList.length === 0) {
        const emptyLine = document.createElement("div");
        emptyLine.className = "table-empty";
        emptyLine.innerText = "Sem eventos ainda";
        listElement.appendChild(emptyLine);
        return;
    }

    for (let i = 0; i < historyList.length; i++) {
        const entry = historyList[i];

        const row = document.createElement("div");
        row.className = "table-row";
        row.title = entry.name;

        const timeCell = document.createElement("span");
        timeCell.innerText = formatRecordingTime(entry.timestamp);

        const modeCell = document.createElement("span");
        modeCell.innerText = COMBINED_MODE_NAMES[entry.mode] || entry.mode;

        const visualCell = document.createElement("span");
        visualCell.innerText = entry.visual_confirmed ? "✔" : "✖";
        visualCell.className = entry.visual_confirmed ? "check-yes" : "check-no";

        const acousticCell = document.createElement("span");
        acousticCell.innerText = entry.acoustic_confirmed ? "✔" : "✖";
        acousticCell.className = entry.acoustic_confirmed ? "check-yes" : "check-no";

        const resultCell = document.createElement("span");

        if (entry.result === "confirmed") {
            resultCell.innerText = "Confirmado";
            resultCell.className = "check-yes";
        } else {
            resultCell.innerText = "Falso positivo";
            resultCell.className = "recording-status";
        }

        const actionsCell = document.createElement("span");
        const folderUrl = COMBINED_FILES_URL + entry.folder + "/";

        if (entry.video_file || entry.audio_file) {
            const viewButton = document.createElement("button");
            viewButton.className = "recording-action";
            viewButton.innerText = "Ver";
            // As caixas das deteções ao vivo são desenhadas por cima do
            // vídeo original, a partir do .json do vídeo do evento.
            viewButton.onclick = function () {
                showInViewer(
                    entry.name,
                    entry.video_file ? folderUrl + entry.video_file : null,
                    null,
                    entry.audio_file ? folderUrl + entry.audio_file : null,
                    entry.notes_file ? folderUrl + entry.notes_file : null
                );
            };
            actionsCell.appendChild(viewButton);

            if (entry.video_file) {
                actionsCell.appendChild(createDownloadLink("Vídeo", folderUrl + entry.video_file));
            }
            if (entry.audio_file) {
                actionsCell.appendChild(createDownloadLink("Áudio", folderUrl + entry.audio_file));
            }
            if (entry.notes_file) {
                actionsCell.appendChild(
                    createDownloadLink("Deteções vídeo", folderUrl + entry.notes_file)
                );
            }
            if (entry.audio_notes_file) {
                actionsCell.appendChild(
                    createDownloadLink("Deteções áudio", folderUrl + entry.audio_notes_file)
                );
            }
        } else {
            // Modos "Evento Acústico" e "Evento Visual": só validam e
            // registam o evento, não gravam ficheiros.
            actionsCell.className = "recording-status";
            actionsCell.innerText = "— sem gravação";
            actionsCell.title = "Este modo só valida e regista o evento. "
                + "Para ficar com os ficheiros, usa os modos Gravar Evento.";
        }

        row.appendChild(timeCell);
        row.appendChild(modeCell);
        row.appendChild(visualCell);
        row.appendChild(acousticCell);
        row.appendChild(resultCell);
        row.appendChild(actionsCell);

        listElement.appendChild(row);
    }
}


function refreshCombinedHistory() {
    fetch("/detection/combined/history")
        .then(response => response.json())
        .then(data => {
            const historyText = JSON.stringify(data.history);

            if (historyText === latestCombinedHistoryText) {
                return;
            }

            latestCombinedHistoryText = historyText;
            renderCombinedHistory(data.history);
        })
        .catch(error => {
            console.error(error);
        });
}
