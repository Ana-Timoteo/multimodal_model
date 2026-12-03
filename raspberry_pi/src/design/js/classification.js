// ABA CLASSIFICAÇÃO
// Lista os vídeos originais que estão na pen, deixa escolher quais
// classificar e de quantos em quantos frames, mostra a estimativa de
// tempo e o progresso. O trabalho corre no worker do YOLO do Pi, e só
// com os modos de deteção desligados.

// Onde o servidor serve a pasta de dados da pen inteira.
const DATA_FILES_URL = "/data/files/";

let classificationSummary = null;
let classificationVideos = [];
let classificationRequestPending = false;

// Vídeos escolhidos (pelo id), guardados à parte da tabela para não se
// perderem quando a lista é redesenhada.
const selectedVideoIds = new Set();

let latestClassificationVideosText = "";
let latestClassificationHistoryText = "";


// "~12 min" / "~45 s" para a estimativa.
function formatEstimate(totalSeconds) {
    totalSeconds = Math.max(0, Math.round(totalSeconds));

    if (totalSeconds < 60) {
        return "~" + totalSeconds + " s";
    }

    const totalMinutes = Math.round(totalSeconds / 60);

    if (totalMinutes < 60) {
        return "~" + totalMinutes + " min";
    }

    const hours = Math.floor(totalMinutes / 60);
    const minutes = totalMinutes % 60;

    return "~" + hours + " h " + String(minutes).padStart(2, "0") + " min";
}


// Lê o passo do campo (em frames), respeitando os limites. Com
// fixField a true, corrige também o valor escrito no campo (só se faz
// ao arrancar, para não mexer no campo enquanto se está a escrever).
function getClassificationStep(fixField) {
    const stepInput = document.getElementById("classification-step");
    let frameStep = parseInt(stepInput.value, 10);

    if (isNaN(frameStep) || frameStep < 1) {
        frameStep = 1;
    }

    if (frameStep > 1000) {
        frameStep = 1000;
    }

    if (fixField) {
        stepInput.value = frameStep;
    }

    return frameStep;
}


// Estimativa do tempo total para os vídeos escolhidos:
// (frames ÷ passo) inferências × tempo por inferência,
// mais o tempo de ler, desenhar e gravar cada frame.
function estimateClassificationSeconds(frameStep) {
    if (!classificationSummary) {
        return 0;
    }

    const timing = classificationSummary.timing;
    let totalSeconds = 0;

    for (let i = 0; i < classificationVideos.length; i++) {
        const video = classificationVideos[i];

        if (!selectedVideoIds.has(video.id)) {
            continue;
        }

        const inferenceCount = Math.ceil(video.frames / frameStep);
        totalSeconds = totalSeconds + inferenceCount * timing.seconds_per_inference;
        totalSeconds = totalSeconds + video.frames * timing.seconds_per_frame;
    }

    return totalSeconds;
}


function renderClassificationEstimate() {
    const estimateElement = document.getElementById("classification-estimate");
    const stepNote = document.getElementById("classification-step-note");

    if (!classificationSummary) {
        estimateElement.innerText = "";
        return;
    }

    const frameStep = getClassificationStep(false);

    // A 15 fps, o passo em segundos ajuda a perceber a escolha.
    let fps = 15;
    if (classificationVideos.length > 0 && classificationVideos[0].fps > 0) {
        fps = classificationVideos[0].fps;
    }
    stepNote.innerText = "1 análise a cada " + (frameStep / fps).toFixed(1) + " s de vídeo";

    if (classificationSummary.running) {
        estimateElement.innerText = "";
        return;
    }

    let selectedCount = 0;
    let alreadyClassified = 0;
    let videoSeconds = 0;

    for (let i = 0; i < classificationVideos.length; i++) {
        const video = classificationVideos[i];

        if (!selectedVideoIds.has(video.id)) {
            continue;
        }

        selectedCount = selectedCount + 1;
        videoSeconds = videoSeconds + video.duration_seconds;

        if (video.classified) {
            alreadyClassified = alreadyClassified + 1;
        }
    }

    if (selectedCount === 0) {
        estimateElement.innerText = "Escolhe os vídeos a classificar na lista abaixo.";
        return;
    }

    let text = selectedCount + " vídeo(s) · " + formatDuration(videoSeconds) + " de vídeo · estimativa "
        + formatEstimate(estimateClassificationSeconds(frameStep));

    if (classificationSummary.timing.measured) {
        text = text + " (tempos medidos neste Pi)";
    } else {
        text = text + " (valores iniciais; fica mais certa depois da primeira classificação)";
    }

    if (alreadyClassified > 0) {
        text = text + " · " + alreadyClassified + " já classificado(s): a classificação anterior é substituída";
    }

    estimateElement.innerText = text;
}


function renderClassificationButton() {
    if (!classificationSummary) {
        return;
    }

    const summary = classificationSummary;
    const busyMessage = summary.busy_message;
    let stateText = "OFF";

    if (summary.running) {
        stateText = "A classificar " + (summary.done_videos + 1) + "/" + summary.total_videos;

        if (summary.current_total_frames > 0) {
            const percent = Math.round(100 * summary.current_frame / summary.current_total_frames);
            stateText = stateText + " · " + percent + "%";
        }

        if (summary.cancel_requested) {
            stateText = "A cancelar...";
        }
    }

    const isBlocked = !summary.running && (busyMessage !== null || selectedVideoIds.size === 0);

    let blockedReason = busyMessage;
    if (!blockedReason && selectedVideoIds.size === 0) {
        blockedReason = "Escolhe pelo menos um vídeo";
    }

    setToggle("classification-toggle", summary.running, stateText, isBlocked, blockedReason || "");

    // Mostra porque é que o botão está bloqueado (modos de deteção
    // ligados), ou que vídeo está a ser classificado.
    const estimateElement = document.getElementById("classification-estimate");

    if (summary.running && summary.current_video) {
        estimateElement.innerText = "A classificar: " + summary.current_video
            + " (passo " + summary.frame_step + " frames). Clica no botão para cancelar.";
    } else if (!summary.running && busyMessage) {
        estimateElement.innerText = busyMessage;
    }
}


function refreshClassificationSummary() {
    fetch("/classification/summary")
        .then(response => response.json())
        .then(data => {
            const wasRunning = classificationSummary && classificationSummary.running;

            classificationSummary = data;
            renderClassificationEstimate();
            renderClassificationButton();
            updateClassificationCheckboxes();

            // Acabou agora: atualiza logo as listas.
            if (wasRunning && !data.running) {
                refreshClassificationVideos();
                refreshClassificationHistory();
            }
        })
        .catch(error => {
            console.error(error);
        });
}


function sendClassificationRequest(url) {
    classificationRequestPending = true;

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
            classificationRequestPending = false;
            refreshClassificationSummary();
            refreshEvents();
        });
}


// Arranca a classificação dos vídeos escolhidos, ou cancela a que está
// a correr.
function toggleClassification() {
    if (classificationRequestPending || !classificationSummary) {
        return;
    }

    if (classificationSummary.running) {
        sendClassificationRequest("/classification/cancel");
        return;
    }

    const frameStep = getClassificationStep(true);
    const params = new URLSearchParams();
    params.append("frame_step", frameStep);

    // Mantém a ordem da lista (do mais recente para o mais antigo).
    for (let i = 0; i < classificationVideos.length; i++) {
        const video = classificationVideos[i];

        if (selectedVideoIds.has(video.id)) {
            params.append("videos", video.id);
        }
    }

    sendClassificationRequest("/classification/start?" + params.toString());
}


// LISTA DE VÍDEOS
function selectClassificationVideos(which) {
    if (classificationSummary && classificationSummary.running) {
        return;
    }

    selectedVideoIds.clear();

    for (let i = 0; i < classificationVideos.length; i++) {
        const video = classificationVideos[i];

        // Os interrompidos e os que estão a converter não se classificam.
        if (video.status !== "ready") {
            continue;
        }

        if (which === "all") {
            selectedVideoIds.add(video.id);
        } else if (which === "unclassified" && !video.classified) {
            selectedVideoIds.add(video.id);
        }
    }

    updateClassificationCheckboxes();
    renderClassificationEstimate();
    renderClassificationButton();
}


// Acerta as caixas de seleção com o que está escolhido, sem redesenhar
// a tabela (senão perdia-se a posição do scroll).
function updateClassificationCheckboxes() {
    const running = classificationSummary && classificationSummary.running;
    const checkboxes = document.querySelectorAll("#classification-video-list input[type=checkbox]");

    for (let i = 0; i < checkboxes.length; i++) {
        const checkbox = checkboxes[i];
        checkbox.checked = selectedVideoIds.has(checkbox.dataset.videoId);
        checkbox.disabled = running === true;
    }
}


function renderClassificationVideos() {
    const listElement = document.getElementById("classification-video-list");
    listElement.innerHTML = "";

    // Esquece escolhas de vídeos que já não existem na pen.
    const existingIds = new Set();
    for (let i = 0; i < classificationVideos.length; i++) {
        existingIds.add(classificationVideos[i].id);
    }
    for (const videoId of Array.from(selectedVideoIds)) {
        if (!existingIds.has(videoId)) {
            selectedVideoIds.delete(videoId);
        }
    }

    if (classificationVideos.length === 0) {
        const emptyLine = document.createElement("div");
        emptyLine.className = "table-empty";
        emptyLine.innerText = "Sem vídeos na pen";
        listElement.appendChild(emptyLine);
        return;
    }

    for (let i = 0; i < classificationVideos.length; i++) {
        const video = classificationVideos[i];
        const videoUrl = DATA_FILES_URL + video.id;

        const row = document.createElement("label");
        row.className = "table-row";
        row.title = video.name;

        // Vídeos por acabar (interrompidos ou a converter): não se
        // classificam, mas dá para descarregar e converter.
        if (video.status !== "ready") {
            listElement.appendChild(createUnfinishedVideoRow(video));
            continue;
        }

        const selectCell = document.createElement("span");
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.dataset.videoId = video.id;
        checkbox.onchange = function () {
            if (checkbox.checked) {
                selectedVideoIds.add(video.id);
            } else {
                selectedVideoIds.delete(video.id);
            }
            renderClassificationEstimate();
            renderClassificationButton();
        };
        selectCell.appendChild(checkbox);

        const timeCell = document.createElement("span");
        timeCell.innerText = formatRecordingTime(video.timestamp);

        const sourceCell = document.createElement("span");
        sourceCell.innerText = video.source;

        const durationCell = document.createElement("span");
        durationCell.innerText = formatDuration(video.duration_seconds);

        const stateCell = document.createElement("span");
        if (video.classified) {
            stateCell.innerText = "Classificado";
            stateCell.className = "check-yes";
        } else {
            stateCell.innerText = "Por classificar";
            stateCell.className = "recording-status";
        }

        const actionsCell = document.createElement("span");

        let detectionsUrl = null;
        if (video.live_notes) {
            detectionsUrl = DATA_FILES_URL + video.live_notes;
        }

        const viewButton = document.createElement("button");
        viewButton.className = "recording-action";
        viewButton.innerText = "Ver";
        viewButton.onclick = function (event) {
            // O botão está dentro da linha (label): sem isto, o clique
            // também marcava/desmarcava o vídeo.
            event.preventDefault();
            showInViewer(video.name, videoUrl, null, null, detectionsUrl);
        };
        actionsCell.appendChild(viewButton);

        actionsCell.appendChild(createDownloadLink("Download", videoUrl));

        row.appendChild(selectCell);
        row.appendChild(timeCell);
        row.appendChild(sourceCell);
        row.appendChild(durationCell);
        row.appendChild(stateCell);
        row.appendChild(actionsCell);

        listElement.appendChild(row);
    }

    updateClassificationCheckboxes();
}


// Linha de um vídeo que ficou em fragmentado (sessão interrompida) ou
// que está a ser convertido.
function createUnfinishedVideoRow(video) {
    const row = document.createElement("div");
    row.className = "table-row";
    row.title = video.name;

    const selectCell = document.createElement("span");

    const timeCell = document.createElement("span");
    timeCell.innerText = formatRecordingTime(video.timestamp);

    const sourceCell = document.createElement("span");
    sourceCell.innerText = video.source;

    const durationCell = document.createElement("span");
    durationCell.innerText = "-";

    const stateCell = document.createElement("span");
    stateCell.className = "recording-status";

    const actionsCell = document.createElement("span");

    if (video.status === "converting") {
        stateCell.innerText = "A converter...";
    } else {
        stateCell.innerText = "Interrompido";
        stateCell.title = "Ficou de uma sessão interrompida. Converte-o para o poderes classificar.";

        actionsCell.appendChild(createDownloadLink("Download", DATA_FILES_URL + video.id));
        actionsCell.appendChild(createConvertButton(video.id));
    }

    row.appendChild(selectCell);
    row.appendChild(timeCell);
    row.appendChild(sourceCell);
    row.appendChild(durationCell);
    row.appendChild(stateCell);
    row.appendChild(actionsCell);

    return row;
}


function refreshClassificationVideos() {
    fetch("/classification/videos")
        .then(response => response.json())
        .then(data => {
            if (!data.success) {
                return;
            }

            const videosText = JSON.stringify(data.videos);

            if (videosText === latestClassificationVideosText) {
                return;
            }

            latestClassificationVideosText = videosText;
            classificationVideos = data.videos;
            renderClassificationVideos();
            renderClassificationEstimate();
            renderClassificationButton();
        })
        .catch(error => {
            console.error(error);
        });
}


// HISTÓRICO DE CLASSIFICAÇÕES
function renderClassificationHistory(historyList) {
    const listElement = document.getElementById("classification-history-list");
    listElement.innerHTML = "";

    if (historyList.length === 0) {
        const emptyLine = document.createElement("div");
        emptyLine.className = "table-empty";
        emptyLine.innerText = "Sem classificações ainda";
        listElement.appendChild(emptyLine);
        return;
    }

    for (let i = 0; i < historyList.length; i++) {
        const entry = historyList[i];

        const row = document.createElement("div");
        row.className = "table-row";
        row.title = entry.source_video || "";

        const timeCell = document.createElement("span");
        timeCell.innerText = formatRecordingTime(entry.classified_at);

        const videoCell = document.createElement("span");
        videoCell.innerText = entry.source_file || "-";

        const stepCell = document.createElement("span");
        stepCell.innerText = entry.frame_step + " fr.";

        const durationCell = document.createElement("span");
        durationCell.innerText = formatDuration(entry.duration_seconds || 0);

        const detectionCell = document.createElement("span");
        detectionCell.innerText = describeVisualDetections(entry.class_counts || {});
        detectionCell.title = detectionCell.innerText;

        const actionsCell = document.createElement("span");

        if (entry.video) {
            const videoUrl = DATA_FILES_URL + entry.video;

            const viewButton = document.createElement("button");
            viewButton.className = "recording-action";
            viewButton.innerText = "Ver";
            viewButton.onclick = function () {
                showInViewer(entry.source_file + " (classificado)", videoUrl, null, null);
            };
            actionsCell.appendChild(viewButton);

            actionsCell.appendChild(createDownloadLink("Download", videoUrl));
        }

        if (entry.notes) {
            actionsCell.appendChild(createDownloadLink("Notas", DATA_FILES_URL + entry.notes));
        }

        row.appendChild(timeCell);
        row.appendChild(videoCell);
        row.appendChild(stepCell);
        row.appendChild(durationCell);
        row.appendChild(detectionCell);
        row.appendChild(actionsCell);

        listElement.appendChild(row);
    }
}


function refreshClassificationHistory() {
    fetch("/classification/history")
        .then(response => response.json())
        .then(data => {
            if (!data.success) {
                return;
            }

            const historyText = JSON.stringify(data.history);

            if (historyText === latestClassificationHistoryText) {
                return;
            }

            latestClassificationHistoryText = historyText;
            renderClassificationHistory(data.history);
        })
        .catch(error => {
            console.error(error);
        });
}


// O passo mexe com a estimativa: recalcula enquanto se escreve.
document.getElementById("classification-step").addEventListener("input", function () {
    renderClassificationEstimate();
});
