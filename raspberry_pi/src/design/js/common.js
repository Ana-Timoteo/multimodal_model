const CLASS_DISPLAY_NAMES = {
    "amel": "Abelha",
    "vcra": "Vespa-europeia",
    "vespsp": "Vespa (espécie não identificada)",
    "vvel": "Vespa asiática",
    "vzon": "Vespa (outra espécie)",
    "asian_hornet": "Vespa asiática",
    "bee": "Abelha",
    "winter": "Fundo inverno",
    "summer": "Fundo verão",
    "other": "Outro"
};


function speciesName(classCode) {
    if (CLASS_DISPLAY_NAMES[classCode]) {
        return CLASS_DISPLAY_NAMES[classCode];
    }
    return classCode;
}


// ABAS

function showTab(tabName) {
    const tabs = ["visual", "acoustic", "combined", "classification"];

    for (let i = 0; i < tabs.length; i++) {
        const name = tabs[i];
        document.getElementById("panel-" + name).classList.remove("active");
        document.getElementById("tab-btn-" + name).classList.remove("active");
    }

    document.getElementById("panel-" + tabName).classList.add("active");
    document.getElementById("tab-btn-" + tabName).classList.add("active");
}


// NOTIFICACOES
// O painel mostra as notificacoes do servidor (/events) e tambem
// mensagens locais desta pagina. updateStatus continua a existir
// porque as abas ainda o usam: agora escreve uma linha no painel.

const NOTIFICATION_MAX_LINES = 300;

const SOURCE_DISPLAY_NAMES = {
    "system": "Sistema",
    "recording": "Gravação",
    "visual": "Visual",
    "acoustic": "Áudio",
    "combined": "Combinada",
    "classification": "Classificação",
    "site": "Site"
};

let lastEventId = 0;
let firstEventsLoad = true;


// Acrescenta uma linha ao topo do painel (a mais recente fica em cima).
function addNotificationLine(notification) {
    const notificationList = document.getElementById("notification-list");

    // O servidor manda a hora em ISO ("2026-09-22T10:35:12");
    // no painel mostra-se so' a hora.
    const timeText = notification.timestamp.substring(11, 19);

    let sourceName = SOURCE_DISPLAY_NAMES[notification.source];
    if (!sourceName) {
        sourceName = notification.source;
    }

    const line = document.createElement("div");
    line.className = "notification-line notification-" + notification.level;
    line.title = notification.timestamp + " [" + sourceName + "] " + notification.message;

    const timeSpan = document.createElement("span");
    timeSpan.className = "notification-time";
    timeSpan.innerText = timeText;

    line.appendChild(timeSpan);
    line.appendChild(document.createTextNode("[" + sourceName + "] " + notification.message));

    notificationList.insertBefore(line, notificationList.firstChild);

    while (notificationList.children.length > NOTIFICATION_MAX_LINES) {
        notificationList.removeChild(notificationList.lastChild);
    }
}


// Mensagem gerada nesta pagina (nao vem do servidor).
function addLocalNotification(level, message) {
    const now = new Date();
    const localIso = new Date(now.getTime() - now.getTimezoneOffset() * 60000).toISOString();

    addNotificationLine({
        "timestamp": localIso.substring(0, 19),
        "source": "site",
        "level": level,
        "message": message
    });
}


function updateStatus(text) {
    addLocalNotification("info", text);
}


// Vai buscar so' as notificacoes novas. Na primeira vez traz as
// que o servidor ja tinha, mas essas nao fazem piscar as abas
// (sao deteccoes antigas).
// Pedido ao /events ainda sem resposta. Com o Pi ocupado (YOLO,
// gravação, stream) a resposta pode demorar mais do que os 2 s entre
// pedidos; sem esta guarda saíam dois pedidos com o mesmo after_id e as
// mesmas notificações apareciam repetidas no painel.
let eventsRequestPending = false;

function refreshEvents() {
    if (eventsRequestPending) {
        return;
    }

    eventsRequestPending = true;

    fetch("/events?after_id=" + lastEventId)
        .then(response => response.json())
        .then(data => {
            for (let i = 0; i < data.events.length; i++) {
                const notification = data.events[i];

                // Já está no painel (segunda proteção contra repetidas).
                if (notification.id <= lastEventId) {
                    continue;
                }

                addNotificationLine(notification);
                lastEventId = notification.id;

                if (notification.level === "detection" && !firstEventsLoad) {
                    markTabDetection(notification.source);
                }
            }

            firstEventsLoad = false;
        })
        .catch(error => {
            console.error(error);
        })
        .finally(() => {
            eventsRequestPending = false;
        });
}
