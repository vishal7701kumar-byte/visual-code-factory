const REQUEST_TIMEOUT_MS = 55000;

const state = {
  imageId: null,
  imageMeta: null,
  busy: false,
  abortController: null,
  lastRetryFn: null,
};

const el = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showAlert(message, isInfo = false, retryFn = null) {
  const box = el("globalAlert");
  const retryBtn = el("retryAlertBtn");
  el("globalAlertText").textContent = message;
  box.classList.remove("hidden", "info");
  if (isInfo) box.classList.add("info");

  state.lastRetryFn = retryFn;
  if (retryFn && !isInfo) {
    retryBtn.classList.remove("hidden");
  } else {
    retryBtn.classList.add("hidden");
  }
}

function hideAlert() {
  state.lastRetryFn = null;
  el("retryAlertBtn").classList.add("hidden");
  el("globalAlert").classList.add("hidden");
}

function setBusy(busy, activeBtn = null, busyLabel = "Working...") {
  state.busy = busy;
  const hasImage = Boolean(state.imageId);
  el("analyzeBtn").disabled = busy || !hasImage;
  el("generateTasksBtn").disabled = busy || !hasImage;
  el("askVqaBtn").disabled = busy || !hasImage;
  el("evalManualBtn").disabled = busy || !hasImage;
  el("evalAiBtn").disabled = busy || !hasImage;
  el("testConnBtn").disabled = busy;
  el("cancelRequestBtn").classList.toggle("hidden", !busy);

  if (activeBtn) {
    if (busy) {
      if (!activeBtn.dataset.origText) {
        activeBtn.dataset.origText = activeBtn.textContent.trim();
      }
      activeBtn.textContent = busyLabel;
    } else if (activeBtn.dataset.origText) {
      activeBtn.textContent = activeBtn.dataset.origText;
      delete activeBtn.dataset.origText;
    }
  }
}

async function apiJson(url, options = {}, timeoutMs = REQUEST_TIMEOUT_MS) {
  const controller = new AbortController();
  state.abortController = controller;
  const timer = setTimeout(() => controller.abort("timeout"), timeoutMs);

  try {
    const res = await fetch(url, { ...options, signal: controller.signal });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (res.status === 413 && !data.detail) {
        throw new Error("Uploaded image exceeds server request payload limit.");
      }
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  } catch (err) {
    if (err && err.name === "AbortError") {
      if (controller.signal.reason === "user_cancel") {
        throw new Error("Request cancelled by user.");
      }
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s. Click Retry or verify the backend model/key.`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
    if (state.abortController === controller) {
      state.abortController = null;
    }
  }
}

async function loadHealth(probe = false) {
  try {
    const res = await fetch(`/api/health${probe ? "?probe=true" : ""}`);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Health check failed (${res.status})`);

    if (data.max_upload_bytes) {
      const mb = Math.round(data.max_upload_bytes / (1024 * 1024));
      const limitSpan = document.querySelector("#dropZone .drop-zone-content span");
      if (limitSpan) {
        limitSpan.textContent = `PNG, JPEG, WEBP, GIF, BMP, TIFF \u2022 Max ${mb} MB`;
      }
    }

    const badge = el("geminiStatusBadge");
    badge.className = "pill";
    if (!data.api_key_configured) {
      badge.classList.add("pill-warn");
      badge.textContent = `Gemini: ${data.model} (Set GEMINI_API_KEY in .env)`;
    } else if (probe && data.live_probe_ok === false) {
      badge.classList.add("pill-err");
      badge.textContent = `Gemini Probe Failed (${data.model})`;
      showAlert(data.live_probe_message || "Gemini probe failed.", false, () => loadHealth(true));
    } else if (probe && data.live_probe_ok === true) {
      badge.classList.add("pill-ok");
      badge.textContent = `Gemini Live OK (${data.model})`;
      showAlert(data.live_probe_message || "Gemini API connected.", true);
    } else {
      badge.classList.add("pill-ok");
      badge.textContent = `Gemini Ready (${data.model})`;
    }
  } catch (err) {
    el("geminiStatusBadge").className = "pill pill-err";
    el("geminiStatusBadge").textContent = "Backend Error";
    showAlert(err.message, false, () => loadHealth(probe));
  }
}

async function loadBenchmarkSummary() {
  try {
    const res = await fetch("/api/benchmark/summary");
    const data = await res.json();
    const badge = el("benchmarkBadge");
    if (data.available) {
      badge.textContent = `CLI Benchmark: ${data.main_tasks} tasks (${data.pixel_pct}% pixel-verified)`;
    } else {
      badge.textContent = "CLI Benchmark: Not generated yet";
    }
  } catch {
    el("benchmarkBadge").textContent = "CLI Benchmark: Unavailable";
  }
}

function setActiveImage(meta) {
  state.imageId = meta.image_id;
  state.imageMeta = meta;
  el("previewBox").classList.remove("hidden");
  el("previewImg").src = `${meta.preview_url}?t=${Date.now()}`;
  el("imageMeta").innerHTML = `
    <span><strong>File:</strong> ${escapeHtml(meta.filename)}</span>
    <span><strong>Size:</strong> ${meta.width}&times;${meta.height}px</span>
    <span><strong>Format:</strong> ${escapeHtml(meta.mime_type)}</span>
    <span><strong>Bytes:</strong> ${(meta.size_bytes / 1024).toFixed(1)} KB</span>
  `;
  const hintsBox = el("qualityHints");
  if (meta.quality_hints && meta.quality_hints.length > 0) {
    hintsBox.classList.remove("hidden");
    hintsBox.innerHTML = meta.quality_hints.map((h) => `<div>&bull; ${escapeHtml(h)}</div>`).join("");
  } else {
    hintsBox.classList.add("hidden");
    hintsBox.innerHTML = "";
  }
  el("analysisCard").classList.add("hidden");
  el("tasksList").innerHTML = "";
  el("vqaResultBox").classList.add("hidden");
  el("evalResultBox").classList.add("hidden");
  setBusy(false);
}

async function refreshRecentImages() {
  try {
    const res = await fetch("/api/images");
    const items = await res.json();
    const sel = el("recentImagesSelect");
    const current = sel.value;
    sel.innerHTML = `<option value="">Recent uploads (${items.length})...</option>`;
    for (const item of items) {
      const opt = document.createElement("option");
      opt.value = item.image_id;
      opt.textContent = `${item.filename} (${item.width}x${item.height})`;
      opt.dataset.meta = JSON.stringify(item);
      sel.appendChild(opt);
    }
    if (current) sel.value = current;
  } catch {
    // Non-fatal
  }
}

async function handleUploadFile(file) {
  if (!file || state.busy) return;
  hideAlert();
  const form = new FormData();
  form.append("file", file);
  setBusy(true);
  try {
    const meta = await apiJson("/api/images/upload", { method: "POST", body: form }, 25000);
    setActiveImage(meta);
    await refreshRecentImages();
    el("recentImagesSelect").value = meta.image_id;
  } catch (err) {
    showAlert(err.message);
  } finally {
    setBusy(false);
  }
}

async function runAnalyze() {
  if (!state.imageId || state.busy) return;
  hideAlert();
  const btn = el("analyzeBtn");
  setBusy(true, btn, "Analyzing with Gemini...");
  try {
    const res = await apiJson("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: state.imageId }),
    });
    const a = res.analysis;
    const qa = a.quality_assessment || {};
    const chart = a.chart_or_diagram;

    let chartHtml = "";
    if (chart && chart.detected) {
      const vals = (chart.extracted_values || [])
        .map((p) => `<li><code>${escapeHtml(p.label)}</code>: ${escapeHtml(p.value)}</li>`)
        .join("");
      const rels = (chart.relationships || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
      const inc = (chart.inconsistencies || []).map((i) => `<li>${escapeHtml(i)}</li>`).join("");
      chartHtml = `
        <div class="divider"></div>
        <p><strong>Chart/Diagram:</strong> ${escapeHtml(chart.chart_or_diagram_type)}
           ${chart.title ? `&mdash; ${escapeHtml(chart.title)}` : ""}</p>
        ${chart.axes_or_units ? `<p class="muted-xs">Axes/Units: ${escapeHtml(chart.axes_or_units)}</p>` : ""}
        ${vals ? `<p><strong>Extracted Values:</strong></p><ul class="kv-list">${vals}</ul>` : ""}
        ${rels ? `<p><strong>Relationships:</strong></p><ul class="kv-list">${rels}</ul>` : ""}
        ${inc ? `<p><strong>Inconsistencies:</strong></p><ul class="kv-list">${inc}</ul>` : ""}
      `;
    }

    const elems = (a.objects_and_elements || [])
      .map((o) => `<li><strong>${escapeHtml(o.name)}</strong> (${escapeHtml(o.category)}, ${escapeHtml(o.location_hint)}): ${escapeHtml(o.details)}</li>`)
      .join("");
    const ocr = (a.extracted_text || []).map((t) => `<code>${escapeHtml(t)}</code>`).join(" ");
    const unc = (a.uncertainties || []).map((u) => `<li>${escapeHtml(u)}</li>`).join("");

    el("analysisMeta").textContent = `${res.model_used} • ${res.latency_sec}s`;
    el("analysisContent").innerHTML = `
      <p><strong>Type:</strong> ${escapeHtml(a.image_type)} &bull;
         <strong>Clarity:</strong> ${escapeHtml(qa.clarity || "unknown")}</p>
      <p>${escapeHtml(a.summary)}</p>
      ${elems ? `<p><strong>Visual Elements:</strong></p><ul class="kv-list">${elems}</ul>` : ""}
      ${ocr ? `<p><strong>Visible Text:</strong> ${ocr}</p>` : ""}
      ${chartHtml}
      ${unc ? `<p><strong>Uncertainties / Limitations:</strong></p><ul class="kv-list">${unc}</ul>` : ""}
    `;
    el("analysisCard").classList.remove("hidden");
  } catch (err) {
    showAlert(err.message, false, runAnalyze);
  } finally {
    setBusy(false, btn);
  }
}

async function runGenerateTasks() {
  if (!state.imageId || state.busy) return;
  hideAlert();
  const btn = el("generateTasksBtn");
  setBusy(true, btn, "Generating Tasks...");
  try {
    const cat = el("taskCategory").value;
    const payload = {
      image_id: state.imageId,
      count: Number(el("taskCount").value),
      difficulty: el("taskDifficulty").value,
      categories: cat ? [cat] : [],
    };
    const res = await apiJson("/api/tasks/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const list = el("tasksList");
    if (!res.tasks.length) {
      list.innerHTML = `<p class="muted-xs">No grounded tasks could be generated for this image.</p>`;
      return;
    }

    list.innerHTML = `<p class="muted-xs">Context (${escapeHtml(res.model_used)}, ${res.latency_sec}s): ${escapeHtml(res.image_context)}</p>`;
    for (const task of res.tasks) {
      const card = document.createElement("div");
      card.className = "task-item";
      const choicesText = task.choices && task.choices.length ? `<div class="muted-xs">Choices: ${escapeHtml(task.choices.join(" | "))}</div>` : "";
      card.innerHTML = `
        <div class="task-item-head">
          <div>
            <span class="pill pill-muted">${escapeHtml(task.category)}</span>
            <span class="pill pill-muted">${escapeHtml(task.difficulty)}</span>
            <span class="pill pill-muted">conf: ${escapeHtml(task.confidence)}</span>
          </div>
          <button class="btn btn-secondary btn-sm use-task-btn" type="button">Load into Q&amp;A</button>
        </div>
        <div><strong>Q:</strong> ${escapeHtml(task.question)}</div>
        ${choicesText}
        <div class="muted-xs" style="margin-top:4px;"><strong>Expected:</strong> <code>${escapeHtml(task.expected_answer)}</code> &bull; <strong>Evidence:</strong> ${escapeHtml(task.grounding_evidence)}</div>
      `;
      card.querySelector(".use-task-btn").addEventListener("click", () => {
        el("questionInput").value = task.question;
        el("expectedInput").value = task.expected_answer;
        el("responseInput").value = "";
      });
      list.appendChild(card);
    }
  } catch (err) {
    showAlert(err.message, false, runGenerateTasks);
  } finally {
    setBusy(false, btn);
  }
}

async function runVqa() {
  if (!state.imageId || state.busy) return;
  const question = el("questionInput").value.trim();
  if (!question) {
    showAlert("Enter a visual question first.");
    return;
  }
  hideAlert();
  const btn = el("askVqaBtn");
  setBusy(true, btn, "Asking Gemini...");
  try {
    const res = await apiJson("/api/vqa", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: state.imageId, question }),
    });
    const r = res.result;
    el("responseInput").value = r.answer;
    const steps = (r.reasoning_steps || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("");
    const ev = (r.evidence_from_image || []).map((e) => `<li>${escapeHtml(e)}</li>`).join("");

    const box = el("vqaResultBox");
    box.innerHTML = `
      <div><strong>Gemini Answer:</strong> <code>${escapeHtml(r.answer)}</code>
        <span class="pill ${r.is_ambiguous ? "pill-warn" : "pill-ok"}">${escapeHtml(r.confidence)}</span>
        <span class="muted-xs">${escapeHtml(res.model_used)} &bull; ${res.latency_sec}s</span>
      </div>
      ${steps ? `<p><strong>Reasoning Steps:</strong></p><ol class="kv-list">${steps}</ol>` : ""}
      ${ev ? `<p><strong>Visual Evidence:</strong></p><ul class="kv-list">${ev}</ul>` : ""}
      ${r.limitations ? `<p class="muted-xs"><strong>Limitations:</strong> ${escapeHtml(r.limitations)}</p>` : ""}
    `;
    box.classList.remove("hidden");
  } catch (err) {
    showAlert(err.message, false, runVqa);
  } finally {
    setBusy(false, btn);
  }
}

function resultBadgeClass(result) {
  if (result === "correct") return "pill-ok";
  if (result === "partially_correct") return "pill-warn";
  return "pill-err";
}

async function runEvaluate(useAiAnswer) {
  if (!state.imageId || state.busy) return;
  const question = el("questionInput").value.trim();
  const expected = el("expectedInput").value.trim();
  const response = el("responseInput").value.trim();
  if (!question || !expected) {
    showAlert("Provide both a question and an expected answer to evaluate.");
    return;
  }
  if (!useAiAnswer && !response) {
    showAlert("Enter a model/candidate response or click 'Ask Gemini & Evaluate'.");
    return;
  }
  hideAlert();
  const btn = useAiAnswer ? el("evalAiBtn") : el("evalManualBtn");
  setBusy(true, btn, useAiAnswer ? "Answering & Evaluating..." : "Evaluating...");
  try {
    const rec = await apiJson("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_id: state.imageId,
        question,
        expected_answer: expected,
        model_response: useAiAnswer ? null : response,
        use_ai_answer: useAiAnswer,
      }),
    });
    if (useAiAnswer) el("responseInput").value = rec.model_response;

    const pct = Math.round(rec.score * 100);
    const missing = (rec.missing_details || []).map((m) => `<li>${escapeHtml(m)}</li>`).join("");
    const ev = (rec.evidence_from_image || []).map((e) => `<li>${escapeHtml(e)}</li>`).join("");

    const box = el("evalResultBox");
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <span><strong>Evaluation:</strong> <span class="pill ${resultBadgeClass(rec.evaluation_result)}">${escapeHtml(rec.evaluation_result)}</span></span>
        <span><strong>Score:</strong> ${pct}% &bull; <span class="muted-xs">${escapeHtml(rec.model_used)} (${rec.latency_sec}s)</span></span>
      </div>
      <div class="score-bar-track"><div class="score-bar-fill" style="width:${pct}%"></div></div>
      <p><strong>Explanation:</strong> ${escapeHtml(rec.explanation)}</p>
      ${missing ? `<p><strong>Missing Visual Details:</strong></p><ul class="kv-list">${missing}</ul>` : ""}
      ${ev ? `<p><strong>Evidence from Image:</strong></p><ul class="kv-list">${ev}</ul>` : ""}
    `;
    box.classList.remove("hidden");
    await loadHistory();
  } catch (err) {
    showAlert(err.message, false, () => runEvaluate(useAiAnswer));
  } finally {
    setBusy(false, btn);
  }
}

async function loadHistory() {
  try {
    const res = await fetch("/api/history");
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Failed to load history (${res.status})`);
    const avgPct = (data.average_score * 100).toFixed(1);
    el("historyStats").textContent = `${data.total} evaluations | Avg Score: ${avgPct}% | Breakdown: ${JSON.stringify(data.counts)}`;
    const container = el("historyContainer");
    if (!data.items.length) {
      container.innerHTML = `<p class="muted-xs">No evaluations recorded yet.</p>`;
      return;
    }
    container.innerHTML = "";
    for (const item of data.items) {
      const card = document.createElement("div");
      card.className = "history-card";
      const pct = Math.round(item.score * 100);
      card.innerHTML = `
        <img class="history-thumb" src="${escapeHtml(item.preview_url)}" alt="${escapeHtml(item.image_filename)}" />
        <div style="flex:1;min-width:0;">
          <div style="display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap;">
            <span class="pill ${resultBadgeClass(item.evaluation_result)}">${escapeHtml(item.evaluation_result)} (${pct}%)</span>
            <button class="btn btn-secondary btn-sm del-hist-btn" type="button">Delete</button>
          </div>
          <p style="margin:6px 0;"><strong>Q:</strong> ${escapeHtml(item.question)}</p>
          <div class="muted-xs"><strong>Expected:</strong> ${escapeHtml(item.expected_answer)} &bull; <strong>Model:</strong> ${escapeHtml(item.model_response)}</div>
          <p style="margin:6px 0 0 0;">${escapeHtml(item.explanation)}</p>
        </div>
      `;
      card.querySelector(".del-hist-btn").addEventListener("click", async () => {
        await fetch(`/api/history/${encodeURIComponent(item.id)}`, { method: "DELETE" });
        await loadHistory();
      });
      container.appendChild(card);
    }
  } catch (err) {
    el("historyStats").textContent = "Failed to load history.";
    showAlert(err.message);
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  el("dismissAlertBtn").addEventListener("click", hideAlert);
  el("retryAlertBtn").addEventListener("click", () => {
    const fn = state.lastRetryFn;
    if (typeof fn === "function") fn();
  });
  el("cancelRequestBtn").addEventListener("click", () => {
    if (state.abortController) {
      state.abortController.abort("user_cancel");
    }
  });
  el("testConnBtn").addEventListener("click", () => loadHealth(true));
  el("imageInput").addEventListener("change", (e) => handleUploadFile(e.target.files[0]));

  const dz = el("dropZone");
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("drag-over");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("drag-over");
    handleUploadFile(e.dataTransfer.files[0]);
  });

  el("recentImagesSelect").addEventListener("change", (e) => {
    const opt = e.target.selectedOptions[0];
    if (opt && opt.dataset.meta) {
      setActiveImage(JSON.parse(opt.dataset.meta));
    }
  });

  el("analyzeBtn").addEventListener("click", runAnalyze);
  el("generateTasksBtn").addEventListener("click", runGenerateTasks);
  el("askVqaBtn").addEventListener("click", runVqa);
  el("evalManualBtn").addEventListener("click", () => runEvaluate(false));
  el("evalAiBtn").addEventListener("click", () => runEvaluate(true));
  el("refreshHistoryBtn").addEventListener("click", loadHistory);
  el("clearHistoryBtn").addEventListener("click", async () => {
    await fetch("/api/history", { method: "DELETE" });
    await loadHistory();
  });

  await Promise.all([loadHealth(false), loadBenchmarkSummary(), refreshRecentImages(), loadHistory()]);
});
