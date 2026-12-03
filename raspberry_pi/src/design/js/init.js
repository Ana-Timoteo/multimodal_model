// ARRANQUE E CICLOS DE ATUALIZAÇÃO
//
// Tudo é lido logo uma vez (sem esperar pelo primeiro intervalo) e
// depois em ciclo. Todas as abas são atualizadas, estejam ou não à
// vista: assim um clique responde sempre com o estado mais recente,
// sem ter de esperar por uma primeira leitura.

refreshState();
refreshEvents();
refreshRecordings();
refreshSystemStatus();
refreshVisualSummary();
refreshVisualHistory();
refreshAcousticSummary();
refreshAcousticHistory();
refreshCombinedSummary();
refreshCombinedHistory();
refreshClassificationSummary();
refreshClassificationVideos();
refreshClassificationHistory();

// Header
setInterval(refreshState, 2000);
setInterval(refreshEvents, 2000);
setInterval(refreshRecordings, 5000);
setInterval(refreshSystemStatus, 3000);

// Abas
setInterval(refreshVisualSummary, 3000);
setInterval(refreshVisualHistory, 3000);
setInterval(refreshAcousticSummary, 3000);
setInterval(refreshAcousticHistory, 3000);
setInterval(refreshCombinedSummary, 2000);
setInterval(refreshCombinedHistory, 3000);
setInterval(refreshClassificationSummary, 2000);
setInterval(refreshClassificationVideos, 10000);
setInterval(refreshClassificationHistory, 5000);

// Os cronómetros e os indicadores são desenhados com o que já se sabe,
// sem falar com o Pi, por isso correm a cada segundo.
setInterval(renderHeader, 1000);
setInterval(renderVisualButtons, 1000);
setInterval(renderAcousticButtons, 1000);
setInterval(renderCombinedButtons, 1000);
