// ABA VISUAL
// Tres modos, desenhados a partir do /detection/visual/summary: uma
// imagem avulsa, imagens de X em X segundos, e video continuo com
// takes a volta das deteccoes. So' um pode estar ligado, e os modos do
// combinado usam o mesmo YOLO, por isso tambem bloqueiam estes.

const VISUAL_CONTINUOUS_MODES = ["continuous_image", "continuous_video"];

const VISUAL_MODE_NAMES = {
    "single": "Imagem",
    "continuous_image": "Gravar Cont. Img.",
    "continuous_video": "Gravar Cont. Vídeo",
    "burst": "Rajada"
};

// Onde o servidor serve as imagens anotadas e os takes.
const VISUAL_FILES_URL = "/visual/files/";

let visualSummary = null;
let visualClockOffset = 0;
let visualRequestPending = false;

// A deteccao de uma imagem demora uns segundos; enquanto corre, o
// botao fica verde com "A processar".
let visualSingleRunning = false;

let latestVisualHistoryText = "";


function renderVisualButtons() {
    if (!visualSummary) {
        return;
    }

    const serverNow = Date.now() / 1000 + visualClockOffset;
    const activeMode = visualSummary.running ? visualSummary.mode : null;
    const busyMessage = visualSummary.busy_message;

    // Deteção Imagem
    let singleText = "OFF";
    if (visualSingleRunning) {
        singleText = "A processar...";
    }

    const singleBlocked = busyMessage !== null || activeMode !== null;
    setToggle("visual-single", visualSingleRunning, singleText, singleBlocked,
              busyMessage || "Bloqueado: já há um modo ligado");

    // Modos contínuos
    for (let i = 0; i < VISUAL_CONTINUOUS_MODES.length; i++) {
        const mode = VISUAL_CONTINUOUS_MODES[i];
        const isOn = activeMode === mode;
        const isBlocked = busyMessage !== null || visualSingleRunning
            || (activeMode !== null && !isOn);

        let stateText = "OFF";

        if (isOn && visualSummary.started_at) {
            stateText = "ON " + formatDuration(serverNow - visualSummary.started_at);

            // No modo vídeo, a segunda linha mostra o take a gravar.
            if (visualSummary.take && visualSummary.take.recording) {
                stateText = stateText + " · take " + formatDuration(visualSummary.take.seconds);
            }
        }

        let blockedReason = busyMessage;
        if (!blockedReason && isBlocked) {
            blockedReason = "Bloqueado: já há um modo ligado";
        }

        setToggle("visual-" + mode, isOn, stateText, isBlocked, blockedReason || "");
    }

    renderVisualCounts();
}


// Linha com as contagens da sessão e o que está a acontecer em background.
function renderVisualCounts() {
    const countsElement = document.getElementById("visual-counts");
    const parts = [];

    const classCounts = visualSummary.class_counts || {};

    for (const className in classCounts) {
        parts.push(speciesName(className) + ": " + classCounts[className]);
    }

    if (visualSummary.pending_count > 0) {
        parts.push(visualSummary.pending_count + " imagem(ns) na fila");
    }

    countsElement.innerText = parts.join(" · ");
}


function refreshVisualSummary() {
    fetch("/detection/visual/summary")
        .then(response => response.json())
        .then(data => {
            visualSummary = data;
            visualClockOffset = data.server_time - Date.now() / 1000;
            renderVisualButtons();
        })
        .catch(error => {
            console.error(error);
        });
}


// Lê a taxa de deteção do campo, respeitando o mínimo.
function getVisualInterval() {
    const intervalInput = document.getElementById("visual-interval");
    const minimum = visualSummary ? visualSummary.min_interval_seconds : 4;

    let interval = parseFloat(intervalInput.value);

    if (isNaN(interval) || interval < minimum) {
        interval = minimum;
        intervalInput.value = minimum;
    }

    return interval;
}


function sendVisualRequest(url) {
    visualRequestPending = true;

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
            visualRequestPending = false;
            refreshVisualSummary();
            refreshVisualHistory();
            refreshEvents();
        });
}


// Deteção de uma imagem: captura, espera pelo resultado e mostra-o.
function runVisualSingle() {
    if (visualRequestPending || visualSingleRunning) {
        return;
    }

    visualSingleRunning = true;
    renderVisualButtons();

    sendVisualRequest("/detection/visual/single")
        .then(data => {
            visualSingleRunning = false;

            if (data && data.success && data.result) {
                showInViewer(
                    "Deteção " + formatRecordingTime(data.result.timestamp),
                    null,
                    VISUAL_FILES_URL + "photo_detecao/" + data.result.annotated_filename + "?t=" + Date.now(),
                    null
                );
            }

            renderVisualButtons();
        });
}


function toggleVisualMode(mode) {
    if (visualRequestPending || !visualSummary) {
        return;
    }

    const activeMode = visualSummary.running ? visualSummary.mode : null;

    if (activeMode === mode) {
        sendVisualRequest("/detection/visual/stop");
    } else if (activeMode === null) {
        sendVisualRequest("/detection/visual/start?mode=" + mode
                          + "&interval_seconds=" + getVisualInterval());
    }
}


// HISTÓRICO
function renderVisualHistory(historyList) {
    const listElement = document.getElementById("visual-history-list");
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
        modeCell.innerText = VISUAL_MODE_NAMES[entry.mode] || entry.mode || "-";

        const detectionCell = document.createElement("span");
        detectionCell.innerText = describeVisualDetections(entry.detections);
        detectionCell.title = detectionCell.innerText;

        const actionsCell = document.createElement("span");

        if (entry.file) {
            const fileUrl = VISUAL_FILES_URL + entry.file;
            const isVideo = entry.file.endsWith(".mp4");

            // No modo vídeo há também o .json com as deteções feitas ao
            // vivo: o leitor desenha essas caixas por cima do vídeo.
            let detectionsUrl = null;
            if (entry.notes_file) {
                detectionsUrl = VISUAL_FILES_URL + entry.notes_file;
            }

            const viewButton = document.createElement("button");
            viewButton.className = "recording-action";
            viewButton.innerText = "Ver";
            viewButton.onclick = function () {
                if (isVideo) {
                    showInViewer(entry.file, fileUrl, null, null, detectionsUrl);
                } else {
                    showInViewer(entry.file, null, fileUrl, null);
                }
            };
            actionsCell.appendChild(viewButton);

            actionsCell.appendChild(createDownloadLink("Download", fileUrl));

            if (detectionsUrl) {
                actionsCell.appendChild(createDownloadLink("Deteções", detectionsUrl));
            }
        }

        row.appendChild(timeCell);
        row.appendChild(modeCell);
        row.appendChild(detectionCell);
        row.appendChild(actionsCell);

        listElement.appendChild(row);
    }
}


function describeVisualDetections(classCounts) {
    const parts = [];

    for (const className in classCounts) {
        parts.push(classCounts[className] + "x " + speciesName(className));
    }

    if (parts.length === 0) {
        return "-";
    }

    return parts.join(", ");
}


function refreshVisualHistory() {
    fetch("/detection/visual/history")
        .then(response => response.json())
        .then(data => {
            const historyText = JSON.stringify(data.history);

            if (historyText === latestVisualHistoryText) {
                return;
            }

            latestVisualHistoryText = historyText;
            renderVisualHistory(data.history);
        })
        .catch(error => {
            console.error(error);
        });
}
