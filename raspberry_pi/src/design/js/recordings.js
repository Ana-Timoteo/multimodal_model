// TABELA DE GRAVACOES
// Lista as gravacoes manuais que estao na pen e deixa ve-las ou
// descarrega-las. "Ver" usa o mesmo ecra do stream: enquanto se ve uma
// gravacao, o stream continua ligado no Pi, so' nao aparece aqui.

const RECORDING_TYPE_NAMES = {
    "video": "Vídeo",
    "audio": "Áudio",
    "combined": "Combinado"
};

// Endereco onde o servidor serve os ficheiros da pasta main/ da pen.
const RECORDINGS_FILES_URL = "/recordings/files/";

let latestRecordings = [];

// Usado para saber se a lista mudou; sem isto, a tabela era redesenhada
// a cada atualizacao e perdia-se a posicao do scroll.
let latestRecordingsText = "";


// Tamanho em MB ou GB, conforme o valor.
function formatFileSize(sizeBytes) {
    const megabytes = sizeBytes / 1e6;

    if (megabytes >= 1000) {
        return (megabytes / 1000).toFixed(1) + " GB";
    }
    return megabytes.toFixed(1) + " MB";
}


// "2026-09-22T17:17:16" -> "22/09 17:17"
function formatRecordingTime(isoText) {
    const day = isoText.substring(8, 10);
    const month = isoText.substring(5, 7);
    const time = isoText.substring(11, 16);

    return day + "/" + month + " " + time;
}


// Botão "Converter" de uma gravação interrompida. dataPath é o caminho
// do fragmento dentro da pasta de dados da pen (ex.: "main/combined/x_frag.mp4").
function createConvertButton(dataPath) {
    const convertButton = document.createElement("button");
    convertButton.className = "recording-action";
    convertButton.innerText = "Converter";
    convertButton.onclick = function (event) {
        event.preventDefault();
        convertInterruptedVideo(dataPath);
    };

    return convertButton;
}


function convertInterruptedVideo(dataPath) {
    fetch("/files/convert?path=" + encodeURIComponent(dataPath))
        .then(response => response.json())
        .then(data => {
            if (data.success === false && data.message) {
                addLocalNotification("error", data.message);
            }
        })
        .catch(error => {
            console.error(error);
            addLocalNotification("error", "Erro de comunicação com o Pi");
        })
        .finally(() => {
            refreshRecordings();
            refreshState();
            refreshEvents();
        });
}


// Cria um link de download para um ficheiro (o url ja vem completo,
// porque isto tambem e' usado pelo historico das abas de deteccao).
function createDownloadLink(label, fileUrl) {
    const link = document.createElement("a");
    link.className = "recording-action";
    link.innerText = label;
    link.href = fileUrl;
    link.setAttribute("download", "");

    return link;
}


function renderRecordings() {
    const listElement = document.getElementById("recordings-list");
    listElement.innerHTML = "";

    if (latestRecordings.length === 0) {
        const emptyLine = document.createElement("div");
        emptyLine.className = "table-empty";
        emptyLine.innerText = "Sem gravações ainda";
        listElement.appendChild(emptyLine);
        return;
    }

    for (let i = 0; i < latestRecordings.length; i++) {
        const recording = latestRecordings[i];

        const row = document.createElement("div");
        row.className = "table-row";
        row.title = recording.name;

        const timeCell = document.createElement("span");
        timeCell.innerText = formatRecordingTime(recording.timestamp);

        const typeCell = document.createElement("span");
        typeCell.innerText = RECORDING_TYPE_NAMES[recording.type];

        const sizeCell = document.createElement("span");
        sizeCell.innerText = formatFileSize(recording.size_bytes);

        const actionsCell = document.createElement("span");

        if (recording.status === "recording") {
            actionsCell.className = "recording-status";
            actionsCell.innerText = "a gravar...";

        } else if (recording.status === "converting") {
            actionsCell.className = "recording-status";
            actionsCell.innerText = "a converter...";

        } else if (recording.status === "interrupted") {
            // Sobrou de uma sessão interrompida: não é convertida
            // sozinha. Dá para descarregar o fragmento (abre no VLC) ou
            // pedir a conversão.
            const statusText = document.createElement("span");
            statusText.className = "recording-status";
            statusText.innerText = "interrompida ";
            statusText.title = "Gravação de uma sessão interrompida. O ficheiro está na pen e abre no VLC.";
            actionsCell.appendChild(statusText);

            actionsCell.appendChild(
                createDownloadLink("Download", RECORDINGS_FILES_URL + recording.fragment_path)
            );
            actionsCell.appendChild(
                createConvertButton("main/" + recording.fragment_path)
            );

        } else if (recording.status === "failed") {
            actionsCell.className = "recording-status failed";
            actionsCell.innerText = "conversão falhou";

        } else {
            const viewButton = document.createElement("button");
            viewButton.className = "recording-action";
            viewButton.innerText = "Ver";
            viewButton.onclick = function () {
                playRecording(recording);
            };
            actionsCell.appendChild(viewButton);

            // Um link de download por ficheiro: o vídeo e um por cada
            // microfone (com o nome do microfone quando há mais de um).
            const audioFiles = recording.audio_files || [];

            if (recording.video_path) {
                const videoLabel = audioFiles.length > 0 ? "Vídeo" : "Download";
                actionsCell.appendChild(createDownloadLink(videoLabel, RECORDINGS_FILES_URL + recording.video_path));
            }

            for (let j = 0; j < audioFiles.length; j++) {
                const audioFile = audioFiles[j];

                let audioLabel = "Áudio";
                if (audioFiles.length > 1 && audioFile.microphone) {
                    audioLabel = "Áudio " + audioFile.microphone;
                } else if (!recording.video_path && audioFiles.length === 1) {
                    audioLabel = "Download";
                }

                const audioLink = createDownloadLink(audioLabel, RECORDINGS_FILES_URL + audioFile.path);
                if (audioFile.microphone) {
                    audioLink.title = "Microfone: " + audioFile.microphone;
                }
                actionsCell.appendChild(audioLink);
            }
        }

        row.appendChild(timeCell);
        row.appendChild(typeCell);
        row.appendChild(sizeCell);
        row.appendChild(actionsCell);

        listElement.appendChild(row);
    }
}


function refreshRecordings() {
    fetch("/recordings/list")
        .then(response => response.json())
        .then(data => {
            if (!data.success) {
                return;
            }

            const recordingsText = JSON.stringify(data.recordings);

            if (recordingsText === latestRecordingsText) {
                return;
            }

            latestRecordingsText = recordingsText;
            latestRecordings = data.recordings;
            renderRecordings();
        })
        .catch(error => {
            console.error(error);
        });
}


// ECRA DE VISUALIZACAO PARTILHADO
// Usado pelas gravacoes do header e tambem pelo historico das abas de
// deteccao: mostra um video, uma imagem ou um audio no lugar do stream.
// O stream continua ligado no Pi, so' nao aparece aqui.
//
// detectionsUrl (opcional) e' o .json das deteccoes ao vivo de um take:
// as caixas sao desenhadas por cima do video, sem mexer no ficheiro.
function showInViewer(title, videoUrl, imageUrl, audioUrl, detectionsUrl) {
    const cameraBox = document.getElementById("camera-box");
    const cameraImage = document.getElementById("camera");
    const placeholder = document.getElementById("camera-placeholder");
    const playback = document.getElementById("playback");
    const videoElement = document.getElementById("playback-video");
    const imageElement = document.getElementById("playback-image");
    const audioElement = document.getElementById("playback-audio");

    // Marca que o ecra esta ocupado, para o header nao voltar a por la
    // a imagem do stream na proxima atualizacao de estado.
    window.playbackActive = true;

    cameraImage.style.display = "none";
    placeholder.style.display = "none";
    playback.style.display = "flex";

    cameraBox.classList.remove("off");
    cameraBox.classList.remove("audio-only");
    cameraBox.classList.add("playing");

    setPlaybackSource(videoElement, videoUrl);
    setPlaybackSource(imageElement, imageUrl);
    setPlaybackSource(audioElement, audioUrl);

    // So' com audio, a caixa nao precisa de ser alta.
    if (!videoUrl && !imageUrl) {
        cameraBox.classList.add("audio-only");
    }

    document.getElementById("playback-name").innerText = title;
    document.getElementById("playback-bar").style.display = "flex";

    loadDetectionOverlay(videoUrl ? detectionsUrl : null);

    document.getElementById("camera-box").scrollIntoView({behavior: "smooth", block: "nearest"});
}


function setPlaybackSource(element, url) {
    if (url) {
        element.src = url;
        element.style.display = "block";
    } else {
        element.removeAttribute("src");
        element.style.display = "none";
    }
}


// Mostra uma gravacao do header no ecra de visualizacao.
function playRecording(recording) {
    let videoUrl = null;
    let audioUrl = null;

    if (recording.video_path) {
        videoUrl = RECORDINGS_FILES_URL + recording.video_path;
    }
    if (recording.audio_path) {
        audioUrl = RECORDINGS_FILES_URL + recording.audio_path;
    }

    showInViewer(recording.name, videoUrl, null, audioUrl);
}


// Fecha a gravacao e devolve o ecra ao stream.
function backToStream() {
    clearDetectionOverlay();

    const videoElement = document.getElementById("playback-video");
    const audioElement = document.getElementById("playback-audio");

    videoElement.pause();
    audioElement.pause();
    videoElement.removeAttribute("src");
    audioElement.removeAttribute("src");
    document.getElementById("playback-image").removeAttribute("src");

    document.getElementById("playback").style.display = "none";
    document.getElementById("playback-bar").style.display = "none";
    document.getElementById("camera-box").classList.remove("audio-only");
    document.getElementById("camera-box").classList.remove("playing");

    window.playbackActive = false;

    // O header volta a mostrar o stream (ou a caixa vazia, se estiver
    // desligado) na proxima vez que desenha.
    const cameraImage = document.getElementById("camera");
    cameraImage.dataset.streaming = "no";
    renderHeader();
}


// CAIXAS DAS DETEÇÕES AO VIVO (por cima do vídeo)
// O .json do take diz em que segundo do vídeo o YOLO viu cada caixa.
// Como o YOLO só analisa uma foto de X em X segundos, cada caixa fica
// visível durante box_display_seconds (metade antes e metade depois do
// instante da foto), para se perceber que ali houve uma deteção.

const DEFAULT_BOX_DISPLAY_SECONDS = 3;
const OVERLAY_BOX_COLOR = "#2ecc71";

let overlayData = null;
let overlayAnimationId = null;


function loadDetectionOverlay(detectionsUrl) {
    clearDetectionOverlay();

    if (!detectionsUrl) {
        return;
    }

    // O "?t=" evita que o browser use uma versão antiga em cache.
    fetch(detectionsUrl + "?t=" + Date.now())
        .then(response => response.json())
        .then(data => {
            overlayData = data;
            overlayAnimationId = requestAnimationFrame(overlayLoop);
        })
        .catch(error => {
            console.error(error);
            addLocalNotification("error", "Não foi possível ler as deteções deste vídeo");
        });
}


function clearDetectionOverlay() {
    if (overlayAnimationId !== null) {
        cancelAnimationFrame(overlayAnimationId);
        overlayAnimationId = null;
    }

    overlayData = null;

    const canvas = document.getElementById("playback-overlay");
    canvas.style.display = "none";
}


// Redesenha a cada frame do browser, para as caixas acompanharem o
// vídeo (a reproduzir, parado ou a saltar na barra).
function overlayLoop() {
    drawDetectionOverlay();

    if (overlayData !== null) {
        overlayAnimationId = requestAnimationFrame(overlayLoop);
    }
}


function drawDetectionOverlay() {
    const videoElement = document.getElementById("playback-video");
    const canvas = document.getElementById("playback-overlay");

    if (overlayData === null || !videoElement.videoWidth) {
        canvas.style.display = "none";
        return;
    }

    // O vídeo fica centrado dentro do elemento, com barras à volta se
    // as proporções não baterem certo. O canvas fica só por cima da
    // imagem, com o mesmo tamanho.
    const elementWidth = videoElement.clientWidth;
    const elementHeight = videoElement.clientHeight;
    const scale = Math.min(elementWidth / videoElement.videoWidth,
                           elementHeight / videoElement.videoHeight);

    const pictureWidth = videoElement.videoWidth * scale;
    const pictureHeight = videoElement.videoHeight * scale;
    const pictureLeft = videoElement.offsetLeft + (elementWidth - pictureWidth) / 2;
    const pictureTop = videoElement.offsetTop + (elementHeight - pictureHeight) / 2;

    canvas.style.display = "block";
    canvas.style.left = pictureLeft + "px";
    canvas.style.top = pictureTop + "px";
    canvas.style.width = pictureWidth + "px";
    canvas.style.height = pictureHeight + "px";

    if (canvas.width !== Math.round(pictureWidth) || canvas.height !== Math.round(pictureHeight)) {
        canvas.width = Math.round(pictureWidth);
        canvas.height = Math.round(pictureHeight);
    }

    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);

    // As caixas estão em píxeis da foto analisada (em princípio do
    // mesmo tamanho que o vídeo, mas confirma-se).
    const imageWidth = overlayData.image_width || videoElement.videoWidth;
    const imageHeight = overlayData.image_height || videoElement.videoHeight;

    const boxScaleX = canvas.width / imageWidth;
    const boxScaleY = canvas.height / imageHeight;

    const displaySeconds = overlayData.box_display_seconds || DEFAULT_BOX_DISPLAY_SECONDS;
    const halfWindow = displaySeconds / 2;
    const currentTime = videoElement.currentTime;

    context.lineWidth = 2;
    context.strokeStyle = OVERLAY_BOX_COLOR;
    context.fillStyle = OVERLAY_BOX_COLOR;
    context.font = "14px Arial";

    const detections = overlayData.detections || [];

    for (let i = 0; i < detections.length; i++) {
        const detection = detections[i];

        if (Math.abs(currentTime - detection.second) > halfWindow) {
            continue;
        }

        for (let j = 0; j < detection.boxes.length; j++) {
            const box = detection.boxes[j];

            const left = box.x1 * boxScaleX;
            const top = box.y1 * boxScaleY;
            const width = (box.x2 - box.x1) * boxScaleX;
            const height = (box.y2 - box.y1) * boxScaleY;

            context.strokeRect(left, top, width, height);

            // Etiqueta com fundo escuro, para se ler sobre qualquer imagem.
            const label = speciesName(box.class_name) + " " + Math.round(box.confidence * 100) + "%";
            const labelWidth = context.measureText(label).width + 8;
            const labelTop = Math.max(top - 20, 0);

            context.fillStyle = "rgba(0, 0, 0, 0.6)";
            context.fillRect(left, labelTop, labelWidth, 20);
            context.fillStyle = OVERLAY_BOX_COLOR;
            context.fillText(label, left + 4, labelTop + 15);
        }
    }
}
