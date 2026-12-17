(() => {
  const toggleBtn = document.getElementById("toggleBtn");
  const toggleBtnText = document.getElementById("toggleBtnText");
  const toggleBtnIcon = document.getElementById("toggleBtnIcon");
  const uploadBtn = document.getElementById("uploadBtn");
  const audioFileInput = document.getElementById("audioFileInput");
  const recordDot = document.getElementById("recordDot");
  const micSelect = document.getElementById("micSelect");
  const langSelect = document.getElementById("langSelect");
  const translateSelect = document.getElementById("translateSelect");
  const settingsToggleBtn = document.getElementById("settingsToggleBtn");
  const settingsPanel = document.getElementById("settingsPanel");

  const baseUrlInput = document.getElementById("baseUrlInput");
  const apiKeyInput = document.getElementById("apiKeyInput");
  const cloudModelSelect = document.getElementById("cloudModelSelect");
  const cloudModelCustomInput = document.getElementById("cloudModelCustomInput");
  const refreshModelsBtn = document.getElementById("refreshModelsBtn");

  const translationBaseUrlInput = document.getElementById("translationBaseUrlInput");
  const translationApiKeyInput = document.getElementById("translationApiKeyInput");
  const translationModelSelect = document.getElementById("translationModelSelect");
  const translationModelCustomInput = document.getElementById("translationModelCustomInput");
  const refreshTranslationModelsBtn = document.getElementById("refreshTranslationModelsBtn");

  const partialRange = document.getElementById("partialRange");
  const partialVal = document.getElementById("partialVal");
  const silenceRange = document.getElementById("silenceRange");
  const silenceVal = document.getElementById("silenceVal");
  const vadRange = document.getElementById("vadRange");
  const vadVal = document.getElementById("vadVal");

  const headerModelSelect = document.getElementById("headerModelSelect");
  const headerTranslationModelSelect = document.getElementById("headerTranslationModelSelect");
  const vadDot = document.getElementById("vadDot");
  const vadLabel = document.getElementById("vadLabel");
  const canvas = document.getElementById("waveformCanvas");
  const ctx = canvas.getContext("2d");

  const transcriptList = document.getElementById("transcriptList");
  const emptyState = document.getElementById("emptyState");
  const partialRow = document.getElementById("partialRow");
  const partialText = document.getElementById("partialText");
  const partialTranslation = document.getElementById("partialTranslation");
  const statsLabel = document.getElementById("statsLabel");

  const copyBtn = document.getElementById("copyBtn");
  const downloadTxtBtn = document.getElementById("downloadTxtBtn");
  const downloadSrtBtn = document.getElementById("downloadSrtBtn");
  const clearBtn = document.getElementById("clearBtn");
  const toastEl = document.getElementById("toast");

  let isStreaming = false;
  let isUploading = false;
  let ws = null;
  let audioCtx = null;
  let mediaStream = null;
  let workletNode = null;
  let analyserNode = null;
  let animFrameId = null;
  let segments = [];

  function getSelectedCloudModel() {
    if (cloudModelSelect.value === "__custom__") {
      return cloudModelCustomInput.value.trim();
    }
    return cloudModelSelect.value.trim();
  }

  function populateCloudModelSelect(models, preferredModel = "") {
    const current = (preferredModel || getSelectedCloudModel() || "").trim();
    const unique = Array.from(new Set(models.filter(Boolean)));
    if (current && !unique.includes(current)) {
      unique.unshift(current);
    }

    cloudModelSelect.innerHTML = "";
    headerModelSelect.innerHTML = "";
    unique.forEach((modelId) => {
      const opt = document.createElement("option");
      opt.value = modelId;
      opt.textContent = modelId;
      cloudModelSelect.appendChild(opt);

      const hOpt = document.createElement("option");
      hOpt.value = modelId;
      hOpt.textContent = modelId;
      headerModelSelect.appendChild(hOpt);
    });

    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = "Custom model...";
    cloudModelSelect.appendChild(customOpt);

    if (current) {
      cloudModelSelect.value = current;
      headerModelSelect.value = current;
      cloudModelCustomInput.classList.add("hidden");
    } else if (unique.length > 0) {
      cloudModelSelect.value = unique[0];
      headerModelSelect.value = unique[0];
      cloudModelCustomInput.classList.add("hidden");
    }
  }

  function updateEngineBadge() {
    const model = getSelectedCloudModel() || "whisper-large-v3-asr-fp16";
    headerModelSelect.classList.remove("warn");
    const hasOpt = Array.from(headerModelSelect.options).some((o) => o.value === model);
    if (!hasOpt) {
      const hOpt = document.createElement("option");
      hOpt.value = model;
      hOpt.textContent = model;
      headerModelSelect.insertBefore(hOpt, headerModelSelect.firstChild);
    }
    headerModelSelect.value = model;
  }

  function updateTranslationBadge() {
    const model = getSelectedTranslationModel();
    headerTranslationModelSelect.classList.remove("warn");
    if (!model) {
      const hasEmpty = Array.from(headerTranslationModelSelect.options).some((o) => o.value === "");
      if (!hasEmpty) {
        const emptyOpt = document.createElement("option");
        emptyOpt.value = "";
        emptyOpt.textContent = "LLM: None";
        headerTranslationModelSelect.insertBefore(emptyOpt, headerTranslationModelSelect.firstChild);
      }
      headerTranslationModelSelect.value = "";
      return;
    }
    const hasOpt = Array.from(headerTranslationModelSelect.options).some((o) => o.value === model);
    if (!hasOpt) {
      const hOpt = document.createElement("option");
      hOpt.value = model;
      hOpt.textContent = model;
      headerTranslationModelSelect.insertBefore(hOpt, headerTranslationModelSelect.firstChild);
    }
    headerTranslationModelSelect.value = model;
  }

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    setTimeout(() => toastEl.classList.add("hidden"), 2800);
  }

  function getSelectedTranslationModel() {
    if (translationModelSelect.value === "__custom__") {
      return translationModelCustomInput.value.trim();
    }
    return translationModelSelect.value.trim();
  }

  function populateTranslationModelSelect(models, preferredModel = "") {
    const current = (preferredModel || getSelectedTranslationModel() || "").trim();
    const unique = Array.from(new Set(models.filter(Boolean)));
    if (current && !unique.includes(current)) {
      unique.unshift(current);
    }

    translationModelSelect.innerHTML = "";
    headerTranslationModelSelect.innerHTML = "";
    unique.forEach((modelId) => {
      const opt = document.createElement("option");
      opt.value = modelId;
      opt.textContent = modelId;
      translationModelSelect.appendChild(opt);

      const hOpt = document.createElement("option");
      hOpt.value = modelId;
      hOpt.textContent = modelId;
      headerTranslationModelSelect.appendChild(hOpt);
    });

    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = "Custom model...";
    translationModelSelect.appendChild(customOpt);

    if (current) {
      translationModelSelect.value = current;
      headerTranslationModelSelect.value = current;
      translationModelCustomInput.classList.add("hidden");
    } else if (unique.length > 0) {
      const nonAsr = unique.find((m) => !/whisper|asr/i.test(m));
      const chosen = nonAsr || unique[0];
      translationModelSelect.value = chosen;
      headerTranslationModelSelect.value = chosen;
      translationModelCustomInput.classList.add("hidden");
    } else {
      translationModelSelect.value = "__custom__";
      translationModelCustomInput.classList.remove("hidden");
      updateTranslationBadge();
    }
  }

  function buildConfigPayload() {
    return {
      type: "config",
      language: langSelect.value,
      target_language: translateSelect.value,
      cloud_model: getSelectedCloudModel(),
      base_url: baseUrlInput.value.trim(),
      api_key: apiKeyInput.value.trim(),
      translation_model: getSelectedTranslationModel(),
      translation_base_url: translationBaseUrlInput.value.trim(),
      translation_api_key: translationApiKeyInput.value.trim(),
      partial_interval_ms: Number(partialRange.value),
      min_silence_ms: Number(silenceRange.value),
      vad_threshold: Number(vadRange.value),
    };
  }

  function sendConfigIfConnected() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(buildConfigPayload()));
    }
  }

  async function fetchCloudModels(silent = false) {
    const baseUrl = baseUrlInput.value.trim();
    if (!baseUrl) return;
    if (refreshModelsBtn) refreshModelsBtn.disabled = true;
    try {
      const res = await fetch("/api/cloud/models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          base_url: baseUrl,
          api_key: apiKeyInput.value.trim() || null,
        }),
      });
      const data = await res.json();
      if (Array.isArray(data.models) && data.models.length > 0) {
        populateCloudModelSelect(data.models, getSelectedCloudModel());
        updateEngineBadge();
        sendConfigIfConnected();
        if (!silent) showToast(`Loaded ${data.models.length} model(s) from /v1/models`);
      } else {
        populateCloudModelSelect([], getSelectedCloudModel() || "whisper-large-v3-asr-fp16");
        if (!silent) {
          showToast(data.error ? `Model list error: ${data.error}` : "No models returned from /v1/models");
        }
      }
    } catch (err) {
      if (!silent) showToast(`Failed to fetch models: ${err.message}`);
    } finally {
      if (refreshModelsBtn) refreshModelsBtn.disabled = false;
    }
  }

  async function fetchTranslationModels(silent = false) {
    const baseUrl = translationBaseUrlInput.value.trim() || baseUrlInput.value.trim();
    if (!baseUrl) return;
    if (refreshTranslationModelsBtn) refreshTranslationModelsBtn.disabled = true;
    try {
      const res = await fetch("/api/cloud/models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          base_url: baseUrl,
          api_key: translationApiKeyInput.value.trim() || null,
        }),
      });
      const data = await res.json();
      if (Array.isArray(data.models) && data.models.length > 0) {
        populateTranslationModelSelect(data.models, getSelectedTranslationModel());
        sendConfigIfConnected();
        if (!silent) showToast(`Loaded ${data.models.length} LLM model(s) from /v1/models`);
      } else {
        populateTranslationModelSelect([], getSelectedTranslationModel());
        if (!silent) {
          showToast(data.error ? `LLM list error: ${data.error}` : "No models returned from /v1/models");
        }
      }
    } catch (err) {
      if (!silent) showToast(`Failed to fetch LLM models: ${err.message}`);
    } finally {
      if (refreshTranslationModelsBtn) refreshTranslationModelsBtn.disabled = false;
    }
  }

  async function loadServerConfig() {
    try {
      const cfgRes = await fetch("/api/config");
      const cfg = await cfgRes.json();

      baseUrlInput.value = cfg.openai_base_url || "http://localhost:28894/v1";
      populateCloudModelSelect([], cfg.cloud_model || "whisper-large-v3-asr-fp16");

      translationBaseUrlInput.value = cfg.translation_base_url || baseUrlInput.value;
      populateTranslationModelSelect([], cfg.translation_model || "");

      partialRange.value = cfg.partial_interval_ms || 900;
      partialVal.textContent = `${partialRange.value} ms`;
      silenceRange.value = cfg.min_silence_ms || 600;
      silenceVal.textContent = `${silenceRange.value} ms`;
      vadRange.value = cfg.vad_threshold || 0.5;
      vadVal.textContent = Number(vadRange.value).toFixed(2);

      if (Array.isArray(cfg.languages) && cfg.languages.length > 0) {
        const prevLang = langSelect.value || "auto";
        langSelect.innerHTML = "";
        cfg.languages.forEach((lang) => {
          const opt = document.createElement("option");
          opt.value = lang.code;
          opt.textContent = lang.name;
          langSelect.appendChild(opt);
        });
        langSelect.value = prevLang;
      }

      if (Array.isArray(cfg.target_languages) && cfg.target_languages.length > 0) {
        const prevTarget = translateSelect.value || "none";
        translateSelect.innerHTML = "";
        cfg.target_languages.forEach((lang) => {
          const opt = document.createElement("option");
          opt.value = lang.code;
          opt.textContent = lang.name;
          translateSelect.appendChild(opt);
        });
        translateSelect.value = prevTarget;
      }

      updateEngineBadge();

      if (baseUrlInput.value.trim()) {
        fetchCloudModels(true);
      }
      if (translationBaseUrlInput.value.trim()) {
        fetchTranslationModels(true);
      }
    } catch (err) {
      headerModelSelect.classList.add("warn");
    }
  }

  async function populateMicrophones() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const audioInputs = devices.filter((d) => d.kind === "audioinput");
      const prev = micSelect.value;
      micSelect.innerHTML = "";
      if (audioInputs.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Default Microphone";
        micSelect.appendChild(opt);
        return;
      }
      audioInputs.forEach((dev, idx) => {
        const opt = document.createElement("option");
        opt.value = dev.deviceId;
        opt.textContent = dev.label || `Microphone ${idx + 1}`;
        micSelect.appendChild(opt);
      });
      if (prev) micSelect.value = prev;
    } catch {
      // Ignore permission errors before first stream start
    }
  }

  function formatSec(sec) {
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(1).padStart(4, "0");
    return `${String(m).padStart(2, "0")}:${s}`;
  }

  function formatSrtTime(sec) {
    const hrs = Math.floor(sec / 3600);
    const mins = Math.floor((sec % 3600) / 60);
    const secs = Math.floor(sec % 60);
    const ms = Math.round((sec - Math.floor(sec)) * 1000);
    return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
  }

  function appendFinalSegment(seg) {
    emptyState.classList.add("hidden");
    partialRow.classList.add("hidden");
    partialText.textContent = "";

    segments.push(seg);
    statsLabel.textContent = `${segments.length} segment${segments.length === 1 ? "" : "s"}`;

    const el = document.createElement("div");
    el.className = "segment-item";
    if (seg.segment_id !== undefined && seg.segment_id !== null) {
      el.dataset.segmentId = String(seg.segment_id);
    }

    const meta = document.createElement("div");
    meta.className = "segment-meta";
    meta.textContent = `${formatSec(seg.start)} → ${formatSec(seg.end)}`;

    if (seg.language) {
      const langPill = document.createElement("span");
      langPill.className = "lang-pill";
      langPill.textContent = seg.language;
      meta.appendChild(langPill);
    }

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "segment-delete-btn";
    delBtn.title = "Delete segment";
    delBtn.setAttribute("aria-label", "Delete segment");
    delBtn.textContent = "×";
    delBtn.addEventListener("click", () => {
      const idx = segments.indexOf(seg);
      if (idx !== -1) {
        segments.splice(idx, 1);
      }
      el.remove();
      statsLabel.textContent = `${segments.length} segment${segments.length === 1 ? "" : "s"}`;
      if (segments.length === 0 && partialRow.classList.contains("hidden")) {
        emptyState.classList.remove("hidden");
      }
    });
    meta.appendChild(delBtn);

    const textEl = document.createElement("div");
    textEl.className = "segment-text";
    textEl.textContent = seg.text;

    el.appendChild(meta);
    el.appendChild(textEl);

    if (seg.translated_text) {
      const transEl = document.createElement("div");
      transEl.className = "segment-translation";
      const tag = seg.target_language ? `[${seg.target_language.toUpperCase()}] ` : "";
      transEl.textContent = `→ ${tag}${seg.translated_text}`;
      el.appendChild(transEl);
    }

    transcriptList.appendChild(el);
    transcriptList.scrollTop = transcriptList.scrollHeight;
  }

  function updateSegmentTranslation(segmentId, translatedText, targetLanguage) {
    if (!segmentId || !translatedText) return;
    const seg = segments.find((s) => String(s.segment_id) === String(segmentId));
    if (seg) {
      seg.translated_text = translatedText;
      seg.target_language = targetLanguage;
    }

    const el = transcriptList.querySelector(`.segment-item[data-segment-id="${CSS.escape(String(segmentId))}"]`);
    if (!el) return;

    let transEl = el.querySelector(".segment-translation");
    if (!transEl) {
      transEl = document.createElement("div");
      transEl.className = "segment-translation";
      el.appendChild(transEl);
    }
    const tag = targetLanguage ? `[${targetLanguage.toUpperCase()}] ` : "";
    transEl.textContent = `→ ${tag}${translatedText}`;
  }

  function drawIdleWaveform() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#263042";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, canvas.height / 2);
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  }

  function startWaveformLoop() {
    const bufferLength = analyserNode.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    const render = () => {
      if (!isStreaming) return;
      animFrameId = requestAnimationFrame(render);
      analyserNode.getByteTimeDomainData(dataArray);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#3b82f6";
      ctx.beginPath();

      const sliceWidth = canvas.width / bufferLength;
      let x = 0;
      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * canvas.height) / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.lineTo(canvas.width, canvas.height / 2);
      ctx.stroke();
    };
    render();
  }

  async function startStreaming() {
    if (isUploading || isStreaming) return;
    uploadBtn.disabled = true;
    audioFileInput.disabled = true;
    try {
      const constraints = {
        audio: {
          deviceId: micSelect.value ? { exact: micSelect.value } : undefined,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      };

      mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
      await populateMicrophones();

      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${protocol}//${window.location.host}/ws/transcribe`);
      ws.binaryType = "arraybuffer";

      ws.onopen = async () => {
        sendConfigIfConnected();

        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        await audioCtx.audioWorklet.addModule("/static/pcm-processor.js");

        const source = audioCtx.createMediaStreamSource(mediaStream);
        analyserNode = audioCtx.createAnalyser();
        analyserNode.fftSize = 1024;

        workletNode = new AudioWorkletNode(audioCtx, "pcm16-processor");
        workletNode.port.onmessage = (event) => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(event.data.pcm);
          }
        };

        source.connect(analyserNode);
        source.connect(workletNode);
        // Connect worklet to destination silently so Chrome keeps processing
        const silentGain = audioCtx.createGain();
        silentGain.gain.value = 0;
        workletNode.connect(silentGain);
        silentGain.connect(audioCtx.destination);

        isStreaming = true;
        toggleBtn.classList.add("streaming");
        toggleBtnText.textContent = "Stop Streaming";
        toggleBtnIcon.textContent = "■";
        recordDot.classList.add("recording");
        vadLabel.textContent = "Listening...";
        startWaveformLoop();
      };

      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === "vad") {
          vadDot.classList.toggle("active", Boolean(msg.is_speech));
          vadLabel.textContent = msg.is_speech ? "Speech detected" : "Listening...";
        } else if (msg.type === "partial") {
          emptyState.classList.add("hidden");
          partialText.textContent = msg.text;
          if (msg.translated_text) {
            const tag = msg.target_language ? `[${msg.target_language.toUpperCase()}] ` : "";
            partialTranslation.textContent = `→ ${tag}${msg.translated_text}`;
            partialTranslation.classList.remove("hidden");
          } else {
            partialTranslation.textContent = "";
            partialTranslation.classList.add("hidden");
          }
          partialRow.classList.remove("hidden");
          transcriptList.scrollTop = transcriptList.scrollHeight;
        } else if (msg.type === "final") {
          appendFinalSegment(msg);
        } else if (msg.type === "config_ack") {
          updateEngineBadge();
        } else if (msg.type === "error") {
          showToast(`Error: ${msg.message}`);
        }
      };

      ws.onclose = () => {
        if (isStreaming) stopStreaming();
      };

      ws.onerror = () => {
        showToast("WebSocket connection error.");
      };
    } catch (err) {
      showToast(`Microphone error: ${err.message}`);
      stopStreaming();
    }
  }

  function stopStreaming() {
    isStreaming = false;
    if (animFrameId) cancelAnimationFrame(animFrameId);
    drawIdleWaveform();

    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "flush" }));
      setTimeout(() => {
        if (ws) {
          ws.close();
          ws = null;
        }
      }, 400);
    }

    if (workletNode) {
      workletNode.disconnect();
      workletNode = null;
    }
    if (audioCtx) {
      audioCtx.close();
      audioCtx = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }

    toggleBtn.classList.remove("streaming");
    toggleBtnText.textContent = "Start Streaming";
    toggleBtnIcon.textContent = "●";
    recordDot.classList.remove("recording");
    vadDot.classList.remove("active");
    vadLabel.textContent = "Idle";
    if (!isUploading) {
      uploadBtn.disabled = false;
      audioFileInput.disabled = false;
    }
  }

  async function handleAudioFileUpload(file) {
    if (!file || isStreaming || isUploading) return;
    isUploading = true;
    toggleBtn.disabled = true;
    uploadBtn.disabled = true;
    audioFileInput.disabled = true;
    const prevBtnText = uploadBtn.textContent;
    uploadBtn.textContent = "Transcribing...";
    vadLabel.textContent = "Transcribing file...";

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("language", langSelect.value);
      formData.append("target_language", translateSelect.value);
      formData.append("cloud_model", getSelectedCloudModel());
      formData.append("base_url", baseUrlInput.value.trim());
      if (apiKeyInput.value.trim()) {
        formData.append("api_key", apiKeyInput.value.trim());
      }
      formData.append("translation_model", getSelectedTranslationModel());
      formData.append("translation_base_url", translationBaseUrlInput.value.trim());
      if (translationApiKeyInput.value.trim()) {
        formData.append("translation_api_key", translationApiKeyInput.value.trim());
      }
      formData.append("vad_threshold", vadRange.value);
      formData.append("min_silence_ms", silenceRange.value);

      const res = await fetch("/api/transcribe/file", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let receivedCount = 0;

      const handleEvent = (rawEvent) => {
        const dataLines = rawEvent
          .split("\n")
          .filter((l) => l.startsWith("data: "))
          .map((l) => l.slice(6));
        if (!dataLines.length) return;
        const msg = JSON.parse(dataLines.join("\n"));

        if (msg.type === "partial") {
          emptyState.classList.add("hidden");
          partialText.textContent = msg.text;
          partialTranslation.textContent = "";
          partialTranslation.classList.add("hidden");
          partialRow.classList.remove("hidden");
          transcriptList.scrollTop = transcriptList.scrollHeight;
        } else if (msg.type === "segment") {
          receivedCount += 1;
          appendFinalSegment({
            segment_id: msg.segment_id,
            start: Number(msg.start || 0),
            end: Number(msg.end || 0),
            text: msg.text,
            language: msg.language,
            translated_text: msg.translated_text,
            target_language: msg.target_language,
          });
        } else if (msg.type === "translation_delta" || msg.type === "translation") {
          updateSegmentTranslation(msg.segment_id, msg.translated_text, msg.target_language);
        } else if (msg.type === "progress") {
          if (msg.phase === "translate") {
            uploadBtn.textContent = `Translating... ${msg.percent}%`;
            vadLabel.textContent = `Translating (${msg.percent}%)`;
          } else {
            uploadBtn.textContent = `Transcribing... ${msg.percent}%`;
            vadLabel.textContent = `Transcribing file (${msg.percent}%)`;
          }
        } else if (msg.type === "error") {
          showToast(`Error: ${msg.message}`);
        } else if (msg.type === "done") {
          if (receivedCount > 0) {
            showToast(`Finished processing ${file.name}`);
          } else {
            showToast("No speech detected in uploaded audio.");
          }
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";
        parts.forEach(handleEvent);
      }
      if (buffer.trim()) {
        handleEvent(buffer);
      }
    } catch (err) {
      showToast(`Upload transcription error: ${err.message}`);
    } finally {
      isUploading = false;
      toggleBtn.disabled = false;
      uploadBtn.disabled = false;
      audioFileInput.disabled = false;
      uploadBtn.textContent = prevBtnText;
      vadLabel.textContent = isStreaming ? "Listening..." : "Idle";
      audioFileInput.value = "";
    }
  }

  // Event listeners
  toggleBtn.addEventListener("click", () => {
    if (isStreaming) stopStreaming();
    else startStreaming();
  });

  uploadBtn.addEventListener("click", () => {
    audioFileInput.click();
  });

  audioFileInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) handleAudioFileUpload(file);
  });

  settingsToggleBtn.addEventListener("click", () => {
    settingsPanel.classList.toggle("hidden");
  });

  if (refreshModelsBtn) {
    refreshModelsBtn.addEventListener("click", () => fetchCloudModels(false));
  }

  [baseUrlInput, apiKeyInput].forEach((el) => {
    el.addEventListener("change", () => {
      sendConfigIfConnected();
      fetchCloudModels(true);
    });
  });

  headerModelSelect.addEventListener("change", () => {
    const chosen = headerModelSelect.value;
    const hasOpt = Array.from(cloudModelSelect.options).some((o) => o.value === chosen);
    if (hasOpt) {
      cloudModelSelect.value = chosen;
      cloudModelCustomInput.classList.add("hidden");
    } else {
      cloudModelSelect.value = "__custom__";
      cloudModelCustomInput.value = chosen;
      cloudModelCustomInput.classList.remove("hidden");
    }
    updateEngineBadge();
    sendConfigIfConnected();
  });

  cloudModelSelect.addEventListener("change", () => {
    cloudModelCustomInput.classList.toggle("hidden", cloudModelSelect.value !== "__custom__");
    updateEngineBadge();
    sendConfigIfConnected();
  });

  cloudModelCustomInput.addEventListener("input", () => {
    updateEngineBadge();
    sendConfigIfConnected();
  });

  if (refreshTranslationModelsBtn) {
    refreshTranslationModelsBtn.addEventListener("click", () => fetchTranslationModels(false));
  }

  [translationBaseUrlInput, translationApiKeyInput].forEach((el) => {
    el.addEventListener("change", () => {
      sendConfigIfConnected();
      fetchTranslationModels(true);
    });
  });

  headerTranslationModelSelect.addEventListener("change", () => {
    const chosen = headerTranslationModelSelect.value;
    const hasOpt = Array.from(translationModelSelect.options).some((o) => o.value === chosen);
    if (hasOpt) {
      translationModelSelect.value = chosen;
      translationModelCustomInput.classList.add("hidden");
    } else if (chosen) {
      translationModelSelect.value = "__custom__";
      translationModelCustomInput.value = chosen;
      translationModelCustomInput.classList.remove("hidden");
    }
    updateTranslationBadge();
    sendConfigIfConnected();
  });

  translationModelSelect.addEventListener("change", () => {
    translationModelCustomInput.classList.toggle("hidden", translationModelSelect.value !== "__custom__");
    updateTranslationBadge();
    sendConfigIfConnected();
  });

  translationModelCustomInput.addEventListener("input", () => {
    updateTranslationBadge();
    sendConfigIfConnected();
  });

  [langSelect, translateSelect].forEach(
    (el) => el.addEventListener("change", sendConfigIfConnected)
  );

  partialRange.addEventListener("input", () => {
    partialVal.textContent = `${partialRange.value} ms`;
    sendConfigIfConnected();
  });
  silenceRange.addEventListener("input", () => {
    silenceVal.textContent = `${silenceRange.value} ms`;
    sendConfigIfConnected();
  });
  vadRange.addEventListener("input", () => {
    vadVal.textContent = Number(vadRange.value).toFixed(2);
    sendConfigIfConnected();
  });

  copyBtn.addEventListener("click", async () => {
    const text = segments.map((s) => s.text).join("\n");
    if (!text) return showToast("Nothing to copy.");
    await navigator.clipboard.writeText(text);
    showToast("Copied transcript to clipboard.");
  });

  function downloadFile(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  downloadTxtBtn.addEventListener("click", () => {
    if (!segments.length) return showToast("Nothing to export.");
    const content = segments.map((s) => s.text).join("\n");
    downloadFile("transcript.txt", content);
  });

  downloadSrtBtn.addEventListener("click", () => {
    if (!segments.length) return showToast("Nothing to export.");
    const srt = segments
      .map(
        (s, i) =>
          `${i + 1}\n${formatSrtTime(s.start)} --> ${formatSrtTime(s.end)}\n${s.text}\n`
      )
      .join("\n");
    downloadFile("transcript.srt", srt);
  });

  clearBtn.addEventListener("click", () => {
    segments = [];
    transcriptList.querySelectorAll(".segment-item").forEach((n) => n.remove());
    emptyState.classList.remove("hidden");
    partialRow.classList.add("hidden");
    statsLabel.textContent = "0 segments";
  });

  drawIdleWaveform();
  loadServerConfig();
  populateMicrophones();
})();
