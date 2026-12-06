"use strict";

const maxBytes = 300 * 1024 * 1024;
const form = document.querySelector("#analysis-form");
const input = document.querySelector("#video-file");
const filename = document.querySelector("#filename");
const analyzeButton = document.querySelector("#analyze-button");
const status = document.querySelector("#status");
const progressPanel = document.querySelector("#progress-panel");
const progressStage = document.querySelector("#progress-stage");
const progressBar = document.querySelector("#processing-progress");
const progressPercent = document.querySelector("#progress-percent");
const progressDetail = document.querySelector("#progress-detail");
const result = document.querySelector("#result");
const video = document.querySelector("#result-video");
const download = document.querySelector("#download");
const count = document.querySelector("#people-count");
const resultFilename = document.querySelector("#result-filename");
const formatNumber = new Intl.NumberFormat("lt-LT");

function showStatus(message, state = "") {
    status.textContent = message;
    status.dataset.state = state;
}

function showProgress(stage, percent = null, detail = "") {
    if (progressStage.textContent !== stage) {
        progressStage.textContent = stage;
    }
    if (percent === null) {
        progressBar.removeAttribute("value");
        progressPercent.textContent = "";
    } else {
        progressBar.value = percent;
        progressPercent.textContent = `${percent} %`;
    }
    progressDetail.textContent = detail;
    progressDetail.hidden = !detail;
}

function showAnalysisProgress({phase, processed_frames, total_frames}) {
    if (phase === "preparing") {
        showProgress("Ruošiama analizė", null, "Įkeliami analizės modeliai.");
    } else if (phase === "analyzing") {
        const processed = formatNumber.format(processed_frames);
        const hasTotal = total_frames > 0 && processed_frames <= total_frames;
        const percent = hasTotal ? Math.floor(processed_frames / total_frames * 100) : null;
        const detail = hasTotal
            ? `Apdorota ${processed} iš ${formatNumber.format(total_frames)} kadrų.`
            : `Apdorotų kadrų skaičius – ${processed}.`;
        showProgress("Analizuojami kadrai", percent, detail);
    } else if (phase === "finalizing") {
        showProgress("Ruošiamas anotuotas MP4");
    }
}

function fileError(file) {
    if (!file.name.toLowerCase().endsWith(".mp4")) {
        return "Pasirinkite termovizorinį MP4 failą.";
    }
    if (file.size === 0) {
        return "Pasirinktas failas tuščias.";
    }
    if (file.size > maxBytes) {
        return "Failas viršija 300 MiB ribą.";
    }
    return "";
}

input.addEventListener("change", () => {
    const file = input.files[0];
    filename.hidden = !file;
    filename.textContent = file?.name ?? "";
    const error = file ? fileError(file) : "";
    analyzeButton.disabled = !file || Boolean(error);
    showStatus(error || "Vienu metu analizuojamas vienas įrašas.", error ? "error" : "");
});

form.addEventListener("submit", (event) => {
    event.preventDefault();
    const file = input.files[0];
    if (!file || input.disabled) {
        return;
    }
    const error = fileError(file);
    if (error) {
        showStatus(error, "error");
        return;
    }

    input.disabled = true;
    analyzeButton.disabled = true;
    if (!result.hidden) {
        result.hidden = true;
        video.removeAttribute("src");
        video.load();
    }
    status.hidden = true;
    progressPanel.hidden = false;
    showProgress("Įkeliamas įrašas", 0);

    const progressToken = crypto.randomUUID();
    let progressSource;
    const request = new XMLHttpRequest();
    request.open("POST", "/api/analyze");
    request.responseType = "json";
    request.setRequestHeader("Content-Type", "video/mp4");
    request.setRequestHeader("X-Video-Name", encodeURIComponent(file.name));
    request.setRequestHeader("X-Progress-Token", progressToken);
    function beginAnalysisProgress() {
        if (progressSource) {
            return;
        }
        showProgress("Ruošiama analizė", null, "Laukiama serverio.");
        progressSource = new EventSource(`/api/progress/${progressToken}`);
        progressSource.addEventListener("message", (event) => {
            showAnalysisProgress(JSON.parse(event.data));
        });
        progressSource.addEventListener("finished", () => progressSource.close());
        progressSource.addEventListener("error", () => {
            showProgress("Analizė vykdoma", null, "Laukiama progreso atnaujinimo.");
        });
    }

    request.upload.addEventListener("progress", (upload) => {
        if (upload.loaded >= file.size) {
            beginAnalysisProgress();
        } else if (!progressSource) {
            showProgress("Įkeliamas įrašas", Math.floor(upload.loaded / file.size * 100));
        }
    });
    request.upload.addEventListener("load", beginAnalysisProgress);
    request.addEventListener("load", () => {
        const response = request.response;
        if (request.status !== 200 || !response?.video_url) {
            showStatus(response?.error ?? "Analizė nepavyko. Bandykite dar kartą.", "error");
            return;
        }

        count.value = response.selected_count;
        resultFilename.textContent = file.name;
        video.src = response.video_url;
        download.href = response.video_url;
        result.hidden = false;
        showStatus("Baigta. Rezultatas paruoštas.", "done");
    });
    request.addEventListener("error", () => {
        showStatus("Nutrūko ryšys su analizės serveriu. Bandykite dar kartą.", "error");
    });
    request.addEventListener("loadend", () => {
        progressSource?.close();
        progressPanel.hidden = true;
        status.hidden = false;
        input.disabled = false;
        analyzeButton.disabled = false;
    });
    request.send(file);
});
