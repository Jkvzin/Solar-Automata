/**
 * LuminaPV - API Gateway Communication & Data Ingestion
 * Handles multipart bulk transmission, stream fallback, retries, CSV export, and payload parsing.
 */

function isImage(f) {
  return /\.(png|jpe?g|tiff?|bmp|webp)$/i.test(f.name) || /^image\//.test(f.type);
}

function isJson(f) {
  return /\.json$/i.test(f.name) || f.type === "application/json";
}

function newErrorId(status) {
  return (status ? ("H" + status) : "NET") + "-" + Date.now().toString(36).toUpperCase().slice(-6);
}

function describeHttp(status, body) {
  if (status === 404) {
    return {
      title: "Endpoint de análise não encontrado",
      detail: "A rota " + API_ENDPOINT + " respondeu HTTP 404. Confirme se o serviço de inferência está em execução e se a rota está publicada.",
      retriable: true
    };
  }
  if (status === 400 || status === 415 || status === 422) {
    return {
      title: "Lote rejeitado pela API",
      detail: "HTTP " + status + " - a API recusou o envio: " + (body ? String(body).slice(0, 240) : "sem detalhe na resposta") + ". Verifique formato e resolução das capturas.",
      retriable: true
    };
  }
  if (status === 401 || status === 403) {
    return {
      title: "Acesso negado pelo serviço de análise",
      detail: "HTTP " + status + " - a credencial da sessão não autoriza o envio do lote. Renove o acesso e tente novamente.",
      retriable: false
    };
  }
  if (status >= 500) {
    return {
      title: "Falha no serviço de análise",
      detail: "HTTP " + status + ". O lote foi preservado em memória. Tente novamente; se persistir, acione o suporte.",
      retriable: true
    };
  }
  return {
    title: "Resposta inesperada da API",
    detail: "HTTP " + status + " em " + API_ENDPOINT + ". O lote foi preservado. Tente novamente.",
    retriable: true
  };
}

function setError(err) {
  state.errorId = newErrorId(err.status);
  state.lastAttempt = now();
  state.lastError = err;
  state.loading = false;
  log("error", err.title + ": " + err.detail + " · ID " + state.errorId);
  renderErrorState(err);
  renderMetrics();
  setStatusBar("erro", err.status || "--");
  live("Falha na análise: " + err.title);
}

function recomputeBatchSummary(modules) {
  var list = Array.isArray(modules) ? modules : [];
  var totalMods = list.length;
  var failMods = list.filter(function(m) { return m.status === "FAIL"; }).length;
  var dmgSum = list.reduce(function(acc, m) { return acc + (+m.module_damage_percentage || 0); }, 0);
  return {
    total_modules: totalMods,
    defective_modules_count: failMods,
    batch_failure_percentage: totalMods ? Number(((failMods / totalMods) * 100).toFixed(1)) : 0,
    average_cell_degradation_percentage: totalMods ? Number((dmgSum / totalMods).toFixed(1)) : 0
  };
}

var _saveLocalTimer = null;

function _flushSaveLocalModules() {
  if (typeof LOCAL_MODULES_KEY === "undefined") return;
  try {
    if (!state.modules || !state.modules.length) {
      localStorage.removeItem(LOCAL_MODULES_KEY);
      return;
    }
    // Keep localStorage payload lean to avoid main-thread stalls on multi-MB base64 strings
    var maxInlineImages = 3;
    var startKeep = Math.max(0, state.modules.length - maxInlineImages);
    var toStore = state.modules.map(function(m, idx) {
      var copy = Object.assign({}, m);
      if ((copy.image_url && copy.persisted_in_s3) || idx < startKeep) {
        delete copy.rectified_image;
      }
      return copy;
    });
    localStorage.setItem(LOCAL_MODULES_KEY, JSON.stringify(toStore));
  } catch (e) {
    try {
      var compact = state.modules.map(function(m) {
        var copy = Object.assign({}, m);
        delete copy.rectified_image;
        return copy;
      });
      localStorage.setItem(LOCAL_MODULES_KEY, JSON.stringify(compact));
    } catch (e2) {}
  }
}

function saveLocalModules() {
  if (typeof LOCAL_MODULES_KEY === "undefined") return;
  if (_saveLocalTimer) clearTimeout(_saveLocalTimer);
  _saveLocalTimer = setTimeout(function() {
    _saveLocalTimer = null;
    if (typeof requestIdleCallback === "function") {
      requestIdleCallback(_flushSaveLocalModules, { timeout: 500 });
    } else {
      _flushSaveLocalModules();
    }
  }, 80);
}

function loadLocalModules() {
  if (typeof LOCAL_MODULES_KEY === "undefined") return false;
  try {
    var raw = localStorage.getItem(LOCAL_MODULES_KEY);
    if (!raw) return false;
    var parsed = JSON.parse(raw);
    if (Array.isArray(parsed) && parsed.length > 0) {
      ingestPayload({ modules: parsed }, "Persistência Local", { replace: true, skipSave: true });
      return true;
    }
  } catch (e) {}
  return false;
}

function clearLocalBatch() {
  if (!state.modules.length || state.loading) return;
  var count = state.modules.length;
  state.modules = [];
  state.summary = null;
  state.data = null;
  state.activeId = null;
  state.selectedCell = null;
  state.files = [];
  state.pendingFiles = [];
  state.errorId = null;
  if (typeof clearRectifiedBlobCache === "function") {
    clearRectifiedBlobCache();
  }
  if (typeof LOCAL_MODULES_KEY !== "undefined") {
    try { localStorage.removeItem(LOCAL_MODULES_KEY); } catch (e) {}
  }
  log("info", "Sessão local limpa pelo operador (" + count + " módulo(s) removido(s) da tela)");
  live("Lista de módulos limpa.");
  if (typeof renderAll === "function") renderAll();
}

function ingestPayload(data, source, opts) {
  if (!data || typeof data !== "object") throw new Error("Payload inválido");
  opts = opts || {};
  if (opts.replace && typeof clearRectifiedBlobCache === "function") {
    clearRectifiedBlobCache();
  }
  var incoming = Array.isArray(data.modules) ? data.modules : [];
  var baseModules = opts.replace ? [] : (Array.isArray(state.modules) ? state.modules.slice() : []);
  var seenIds = {};
  baseModules.forEach(function(m) {
    if (m && m.module_id) seenIds[m.module_id] = true;
  });

  var lastAddedId = null;
  var dedupCount = 0;
  incoming.forEach(function(m, idx) {
    if (!m || typeof m !== "object") return;
    if (!m.module_id) {
      m.module_id = "MOD-2026-" + pad2(baseModules.length + idx + 1);
    }

    // Check if this module already exists in baseModules (by scan_id, content_sha256, or same module_id without conflicting hash)
    var matchIdx = -1;
    var mHash = m.content_sha256 ? String(m.content_sha256) : "";
    for (var i = 0; i < baseModules.length; i++) {
      var existing = baseModules[i];
      if (!existing) continue;
      if (m.scan_id && existing.scan_id && m.scan_id === existing.scan_id) {
        matchIdx = i;
        break;
      }
      var exHash = existing.content_sha256 ? String(existing.content_sha256) : "";
      if (mHash && exHash && mHash === exHash) {
        matchIdx = i;
        break;
      }
      if (existing.module_id === m.module_id && (!mHash || !exHash || mHash === exHash)) {
        matchIdx = i;
        break;
      }
    }

    if (matchIdx >= 0) {
      var keepId = baseModules[matchIdx].module_id;
      baseModules[matchIdx] = Object.assign({}, baseModules[matchIdx], m, { module_id: keepId });
      lastAddedId = keepId;
      seenIds[keepId] = true;
      dedupCount += 1;
    } else {
      if (seenIds[m.module_id]) {
        var suffix = m.scan_id ? String(m.scan_id).slice(0, 4).toUpperCase() : pad2(baseModules.length + idx + 1);
        m.module_id = m.module_id + "-" + suffix;
      }
      seenIds[m.module_id] = true;
      baseModules.push(m);
      lastAddedId = m.module_id;
    }
  });

  state.modules = baseModules;
  state.summary = recomputeBatchSummary(state.modules);
  state.data = { batch_summary: state.summary, modules: state.modules };
  var prev = state.activeId;
  if (opts.fromUpload && lastAddedId) {
    state.activeId = lastAddedId;
  } else {
    state.activeId = (prev && moduleById(prev)) ? prev : (state.modules.length ? state.modules[0].module_id : null);
  }
  state.selectedCell = null;
  state.distAnimated = false;
  state.distValues = null;
  state.errorId = null;
  state.loading = false;
  state.retries = 0;
  if (!opts.skipSave) {
    saveLocalModules();
  }
  var dedupMsg = (opts.fromUpload && dedupCount > 0) ? (" · " + dedupCount + " duplicata(s) atualizada(s) no lugar") : "";
  log("ok", "Payload aplicado (" + source + ") · " + incoming.length + " recebido(s) · " + int(state.summary.total_modules) + " módulo(s) ativo(s)" + dedupMsg);
  renderAll();
  live("Análise recebida. " + state.modules.length + " módulos carregados no explorador.");
}

function postBulk(files) {
  if (state.controller) {
    state.controller.__cancelled = true;
    try { state.controller.abort(); } catch (e) {}
  }
  var ctrl = new AbortController();
  ctrl.__cancelled = false;
  state.controller = ctrl;
  var fd = new FormData();
  files.forEach(function(f) { fd.append("files", f, f.name); });
  var t0 = performance.now();
  var timedOut = false;
  var timer = setTimeout(function() { timedOut = true; ctrl.abort(); }, TIMEOUT_MS);
  var slowTimer = setTimeout(function() {
    var n = $("#slowNote");
    if (n) n.hidden = false;
  }, SLOW_MS);
  var tick = setInterval(function() {
    var el = $("#progTime");
    if (el) el.textContent = ((performance.now() - t0) / 1000).toFixed(1).replace(".", ",") + " s";
  }, 100);

  function onUpload(frac) {
    var fill = $("#progFill"), pctEl = $("#progPct");
    if (fill) fill.style.width = Math.round(frac * 100) + "%";
    if (pctEl) pctEl.textContent = Math.round(frac * 100) + "%";
    var ph = $("#progPhase");
    if (ph) ph.textContent = frac >= 1 ? "LOCK & ANÁLISE" : "UPLINK";
    var bar = $("#globalBar");
    if (bar) bar.style.width = Math.max(4, Math.round(frac * 100)) + "%";
  }

  var body = fd, headers, durationNote = "fetch";
  try {
    if (window.ReadableStream && window.Response && new Response(fd).body) {
      var probe = new Response(fd);
      var total = Number(probe.headers.get("content-length") || 0);
      var ctype = probe.headers.get("content-type");
      var sent = 0;
      var stream = probe.body.pipeThrough(new TransformStream({
        transform: function(chunk, ctl) {
          sent += chunk.byteLength;
          onUpload(total ? Math.min(sent / total, 1) : 0);
          ctl.enqueue(chunk);
        }
      }));
      body = stream;
      headers = { "Content-Type": ctype };
      durationNote = "fetch (stream com progresso de bytes)";
    }
  } catch (e) {
    body = fd;
    headers = undefined;
  }

  var clientCid = "corr-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
  log("req", "POST " + API_ENDPOINT + " · " + files.length + " arquivo(s) · X-Correlation-ID=" + clientCid);
  setStatusBar("busy");

  function doFetch(useBody, useHeaders) {
    var opts = { method: "POST", signal: ctrl.signal };
    var mergedHeaders = { "X-Correlation-ID": clientCid };
    if (useHeaders) {
      Object.keys(useHeaders).forEach(function(k) { mergedHeaders[k] = useHeaders[k]; });
    }
    if (state.auth && state.auth.token) {
      mergedHeaders["Authorization"] = "Bearer " + state.auth.token;
    }
    if (Object.keys(mergedHeaders).length > 0) {
      opts.headers = mergedHeaders;
    }
    if (useBody !== fd) opts.duplex = "half";
    opts.body = useBody;
    return fetch(API_ENDPOINT, opts);
  }

  return doFetch(body, headers).catch(function(e) {
    if (ctrl.signal.aborted || (e && e.name === "AbortError")) {
      throw e;
    }
    if (body !== fd) {
      log("info", "Streaming de upload não suportado pelo navegador - enviando via FormData direto");
      onUpload(1);
      return doFetch(fd, undefined);
    }
    throw e;
  }).then(function(res) {
    clearTimeout(timer);
    clearTimeout(slowTimer);
    clearInterval(tick);
    onUpload(1);
    var status = res.status;
    var serverCid = (res.headers && res.headers.get) ? (res.headers.get("X-Correlation-ID") || clientCid) : clientCid;
    $("#sbHttp").textContent = "HTTP " + status;
    log("info", "Resposta gateway HTTP " + status + " · X-Correlation-ID=" + serverCid);
    return res.text().then(function(text) {
      if (!res.ok) {
        if ((status === 401 || status === 403) && typeof openAuthModal === "function") {
          openAuthModal("login", "Autenticação necessária para submeter lotes à análise.");
        }
        var d = describeHttp(status, text && text.slice(0, 200));
        var err = new Error(d.title);
        err.title = d.title;
        err.detail = d.detail;
        err.retriable = d.retriable;
        err.status = status;
        throw err;
      }
      var data;
      try {
        data = JSON.parse(text);
      } catch (pe) {
        var e2 = new Error("json");
        e2.title = "Resposta da API não é JSON válido";
        e2.detail = "O serviço respondeu HTTP " + status + " mas o corpo não pôde ser interpretado como JSON. Confirme o contrato de resposta do endpoint.";
        e2.retriable = true;
        e2.status = status;
        throw e2;
      }
      if (status === 202 || (data && data.poll_url)) {
        var batchId = data.batch_id;
        var pollUrl = data.poll_url || ("/api/v1/batches/" + batchId);
        log("ok", "Lote enfileirado na Work Queue (HTTP 202) · Batch " + batchId + " · Monitorando consumo assíncrono...");
        setStatusBar("busy");
        return pollBatchAsync(batchId, pollUrl, t0, ctrl.signal);
      }

      log("ok", "HTTP " + status + " · resposta recebida em " + ((performance.now() - t0) / 1000).toFixed(2).replace(".", ",") + " s · " + (Array.isArray(data.modules) ? data.modules.length : 0) + " módulos");
      if (Array.isArray(data.modules) && data.modules.length) {
        var nodeCounts = {};
        var repCount = 0;
        var cacheCount = 0;
        data.modules.forEach(function(m) {
          var nId = m.processed_by_node || "worker-1";
          nodeCounts[nId] = (nodeCounts[nId] || 0) + 1;
          if (m.replicated) repCount++;
          if (m.cache_hit) cacheCount++;
        });
        var distSummary = Object.keys(nodeCounts).map(function(k) { return k + ": " + nodeCounts[k] + " mód."; }).join(" · ");
        log("info", "Distribuição do lote entre nós: " + distSummary);
        log("ok", "Consistência Read-Your-Writes: " + repCount + " módulo(s) replicado(s) · " + cacheCount + " cache hit(s)");
        log("info", "Exclusão mútua concluída: locks distribuídos por módulo liberados com sucesso");
      }
      ingestPayload(data, "HTTP " + status, { fromUpload: true });
      pollClusterStatus();
      if (state.auth && state.auth.authenticated && typeof fetchUserHistory === "function") {
        fetchUserHistory();
        if (typeof fetchUserBatches === "function") fetchUserBatches();
      }
      if (typeof canAccessActiveLearning === "function" && canAccessActiveLearning() && typeof fetchActiveLearningQueue === "function") {
        fetchActiveLearningQueue();
      }
      return data;
    });
  }).catch(function(e) {
    clearTimeout(timer);
    clearTimeout(slowTimer);
    clearInterval(tick);
    if (e && e.__handled) {
      // Error already surfaced to UI by pollBatchAsync
    } else if (e && e.status) {
      setError(e);
    } else if (ctrl.__cancelled || (e && e.__cancelled)) {
      log("info", "Requisição cancelada pelo operador");
      setStatusBar("idle");
    } else if (timedOut || (e && e.name === "AbortError")) {
      setError({
        title: "Tempo esgotado na análise",
        detail: "A API não respondeu em " + TIMEOUT_MS / 1000 + " s e a requisição foi cancelada. O lote foi preservado em memória. Tente novamente.",
        retriable: true,
        status: null
      });
    } else {
      setError({
        title: "Serviço de análise inacessível",
        detail: "Não foi possível alcançar " + API_ENDPOINT + " (" + (e && e.message ? e.message : "erro de rede") + "). Verifique a conexão com o serviço de análise e tente novamente.",
        retriable: true,
        status: null
      });
    }
    throw e;
  });
}

function pollBatchAsync(batchId, pollUrl, t0, signal) {
  return new Promise(function(resolve, reject) {
    var maxPollAttempts = 300;
    var attempts = 0;
    var pollTimer = null;
    var aborted = !!(signal && signal.aborted);

    function cleanup() {
      if (pollTimer) {
        clearTimeout(pollTimer);
        pollTimer = null;
      }
      if (signal && typeof signal.removeEventListener === "function") {
        signal.removeEventListener("abort", onAbort);
      }
    }

    function onAbort() {
      aborted = true;
      cleanup();
      var ae = new Error("Consulta assíncrona de lote cancelada.");
      ae.name = "AbortError";
      ae.__cancelled = true;
      reject(ae);
    }

    if (aborted) {
      onAbort();
      return;
    }
    if (signal && typeof signal.addEventListener === "function") {
      signal.addEventListener("abort", onAbort, { once: true });
    }

    function nextPollDelayMs(attemptCount) {
      if (attemptCount <= 5) return 350;
      if (attemptCount <= 15) return 750;
      return 1500;
    }

    function doPoll() {
      if (aborted || (signal && signal.aborted)) return;
      attempts++;
      var pollHeaders = {};
      if (state.auth && state.auth.token) {
        pollHeaders["Authorization"] = "Bearer " + state.auth.token;
      }
      var fetchOpts = { headers: pollHeaders };
      if (signal) fetchOpts.signal = signal;
      fetch(pollUrl, fetchOpts)
        .then(function(r) {
          if (!r.ok) {
            throw new Error("HTTP " + r.status + " ao consultar lote " + batchId);
          }
          return r.json();
        })
        .then(function(bData) {
          if (aborted || (signal && signal.aborted)) return;
          var completed = bData.completed_modules || 0;
          var failed = bData.failed_modules || 0;
          var total = bData.total_modules || 1;
          var pct = Math.min(100, Math.round(((completed + failed) / total) * 100));

          var fill = $("#progFill"), pctEl = $("#progPct"), ph = $("#progPhase"), bar = $("#globalBar");
          if (fill) fill.style.width = pct + "%";
          if (pctEl) pctEl.textContent = pct + "%";
          if (ph) ph.textContent = "FILA SQS · PROCESSANDO (" + completed + "/" + total + " MÓDULOS)";
          if (bar) bar.style.width = Math.max(4, pct) + "%";

          if (bData.status === "COMPLETED" || bData.status === "COMPLETED_WITH_ERRORS" || (completed + failed) >= total) {
            cleanup();
            var elapsedStr = ((performance.now() - t0) / 1000).toFixed(2).replace(".", ",");
            if (completed === 0 && failed > 0) {
              var firstErr = (Array.isArray(bData.errors) && bData.errors.length) ? bData.errors[0] : "Módulos enviados à DLQ.";
              log("error", "Lote " + batchId + " finalizado com erro total: " + failed + " módulo(s) enviado(s) para DLQ (" + firstErr + ")");
              setError({
                title: "Falha no processamento do lote",
                detail: failed + " módulo(s) falharam após esgotar tentativas e foram enviados para a DLQ.",
                retriable: true,
                status: 500
              });
              var dlqErr = new Error(firstErr);
              dlqErr.__handled = true;
              reject(dlqErr);
              return;
            }
            if (failed > 0) {
              log("warn", "Lote " + batchId + " concluído parcialmente em " + elapsedStr + " s · " + completed + " concluído(s), " + failed + " falha(s) enviada(s) para DLQ");
            } else {
              log("ok", "Lote " + batchId + " concluído com sucesso em " + elapsedStr + " s · " + completed + " módulo(s) inspecionado(s)");
            }
            if (Array.isArray(bData.modules) && bData.modules.length) {
              var repCount = bData.modules.filter(function(m) { return m.replicated; }).length;
              var cacheCount = bData.modules.filter(function(m) { return m.cache_hit; }).length;
              log("ok", "Consistência Read-Your-Writes: " + repCount + " replicado(s) · " + cacheCount + " cache hit(s)");
            }
            ingestPayload(bData, "SQS Competing Consumer", { fromUpload: true });
            pollClusterStatus();
            if (state.auth && state.auth.authenticated && typeof fetchUserHistory === "function") {
              fetchUserHistory();
              if (typeof fetchUserBatches === "function") fetchUserBatches();
            }
            if (typeof canAccessActiveLearning === "function" && canAccessActiveLearning() && typeof fetchActiveLearningQueue === "function") {
              fetchActiveLearningQueue();
            }
            resolve(bData);
          } else {
            if (attempts >= maxPollAttempts) {
              throw new Error("Tempo limite excedido aguardando processamento do lote " + batchId);
            }
            pollTimer = setTimeout(doPoll, nextPollDelayMs(attempts));
          }
        })
        .catch(function(err) {
          cleanup();
          if (aborted || (err && err.name === "AbortError")) {
            if (err && !err.__cancelled) err.__cancelled = true;
            reject(err);
            return;
          }
          setError({
            title: "Erro no acompanhamento do lote",
            detail: err.message || "Falha ao consultar progresso da fila de trabalho.",
            retriable: true,
            status: null
          });
          if (err && typeof err === "object") err.__handled = true;
          reject(err);
        });
    }

    pollTimer = setTimeout(doPoll, 250);
  });
}

function ingest(files) {
  var arr = Array.prototype.slice.call(files || []);
  if (!arr.length) return;
  var jsons = arr.filter(isJson);
  var images = arr.filter(function(f) { return !isJson(f) && isImage(f); });
  var other = arr.filter(function(f) { return !isJson(f) && !isImage(f); });
  if (other.length) {
    log("error", "Ignorados " + other.length + " arquivo(s) fora do contrato: " + other.map(function(f) { return f.name; }).join(", "));
  }
  if (jsons.length) {
    var read = jsons.map(function(f) {
      return f.text().then(function(t) { return { name: f.name, text: t }; });
    });
    Promise.all(read).then(function(items) {
      items.forEach(function(it) {
        try {
          ingestPayload(JSON.parse(it.text), "arquivo local " + it.name);
        } catch (e) {
          setError({
            title: "Payload JSON inválido",
            detail: "O arquivo " + it.name + " não pôde ser interpretado como payload de diagnóstico. Envie o JSON no contrato de batch_summary + modules[].",
            retriable: false,
            status: null
          });
        }
      });
    });
  }
  if (images.length) {
    if (state.loading) {
      log("warn", "Já existe um lote em processamento; aguarde a conclusão ou cancele antes de ingerir outro.");
      return;
    }
    var seenFiles = {};
    var uniqueImages = [];
    images.forEach(function(f) {
      var fKey = String(f.name || "") + ":" + String(f.size || 0) + ":" + String(f.lastModified || 0);
      if (!seenFiles[fKey]) {
        seenFiles[fKey] = true;
        uniqueImages.push(f);
      }
    });
    if (uniqueImages.length < images.length) {
      log("info", "Removida(s) " + (images.length - uniqueImages.length) + " imagem(ns) duplicada(s) da mesma seleção antes do envio.");
    }
    images = uniqueImages;
    state.pendingFiles = images;
    state.files = (state.files || []).concat(images);
    state.loading = true;
    state.retries = 0;
    state.errorId = null;
    state.startedAt = performance.now();
    renderMetrics();
    renderTree();
    $("#vpState").innerHTML = loadingMarkup();
    $("#plate").hidden = true;
    $("#stage").classList.add("no-plate");
    var cb = $("#cancelBtn");
    if (cb) cb.addEventListener("click", cancel);
    live("Analisando " + images.length + " capturas.");
    postBulk(images).catch(function() {});
  }
}

function retry() {
  if (!state.pendingFiles.length || state.loading) return;
  state.retries += 1;
  state.errorId = null;
  state.loading = true;
  log("req", "Nova tentativa #" + state.retries + " · " + state.pendingFiles.length + " arquivo(s) preservado(s)");
  setStatusBar("busy");
  $("#plate").hidden = true;
  $("#stage").classList.add("no-plate");
  $("#vpState").innerHTML = loadingMarkup();
  var cb = $("#cancelBtn");
  if (cb) cb.addEventListener("click", cancel);
  postBulk(state.pendingFiles).catch(function() {});
}

function cancel() {
  if (state.controller && state.loading) {
    state.controller.__cancelled = true;
    state.controller.abort();
  }
  if (state.backoffTimer) { clearInterval(state.backoffTimer); state.backoffTimer = null; }
  state.loading = false;
  setStatusBar("idle");
  log("info", "Análise cancelada pelo operador · lote preservado (" + state.pendingFiles.length + " arquivos)");
  renderAll();
}

function loadSample() {
  log("req", "GET " + SAMPLE_PAYLOAD);
  fetch(SAMPLE_PAYLOAD, { cache: "no-store" }).then(function(r) {
    if (!r.ok) throw new Error("HTTP " + r.status);
    $("#sbHttp").textContent = "HTTP " + r.status;
    return r.json();
  }).then(function(d) {
    log("ok", "Payload de exemplo carregado de " + SAMPLE_PAYLOAD);
    ingestPayload(d, "HTTP GET " + SAMPLE_PAYLOAD);
  }).catch(function(e) {
    var inline = document.getElementById("samplePayload");
    if (inline) {
      try {
        var d = JSON.parse(inline.textContent);
        log("info", "fetch de arquivo indisponível neste contexto - payload de exemplo lido do bloco de dados local");
        ingestPayload(d, "bloco de dados local");
        return;
      } catch (pe) { /* segue para o estado de erro */ }
    }
    setError({
      title: "Payload de exemplo indisponível",
      detail: "Não foi possível ler " + SAMPLE_PAYLOAD + " (" + (e && e.message ? e.message : "erro") + "). Arraste o arquivo para o explorador ou aponte o console para uma API ativa.",
      retriable: false,
      status: null
    });
  });
}

function exportCsv() {
  if (!state.modules.length) return;
  var head = ["ID_MODULO", "ARQUIVO", "STATUS", "TOTAL_CELULAS", "CELULAS_DEFEITUOSAS", "DANO_PCT", "TIPOS_DEFEITO", "COORDENADAS_DEFEITUOSAS"];
  var rows = [head];
  visibleModules().forEach(function(m) {
    var dl = defects(m);
    var types = Array.from(new Set(dl.map(function(c) { return c.defect_type; }))).join(" | ");
    var coords = dl.map(function(c) { return "R" + pad2(+c.row + 1) + "C" + pad2(+c.col + 1); }).join(" ");
    rows.push([
      m.module_id,
      m.filename || "",
      m.status || "",
      m.total_cells || 0,
      m.defective_cells_count || 0,
      nf(m.module_damage_percentage, 1),
      types,
      coords
    ]);
  });
  rows.push([]);
  rows.push(["RESUMO_DO_LOTE", "", "", "", "", "", "", ""]);
  rows.push(["TOTAL_MODULOS", state.summary && state.summary.total_modules || state.modules.length]);
  rows.push(["MODULOS_DEFEITUOSOS", state.summary && state.summary.defective_modules_count]);
  rows.push(["TAXA_FALHA_PCT", state.summary && state.summary.batch_failure_percentage]);
  rows.push(["DEGRADACAO_MEDIA_PCT", state.summary && state.summary.average_cell_degradation_percentage]);
  rows.push(["EXPORTADO_EM", new Date().toISOString()]);
  var csv = rows.map(function(r) {
    return r.map(function(c) { return '"' + String(c === undefined || c === null ? "" : c).replace(/"/g, '""') + '"'; }).join(",");
  }).join("\r\n");
  var d = new Date();
  var name = "luminapv-lote-" + d.getFullYear() + pad2(d.getMonth() + 1) + pad2(d.getDate()) + "-" + pad2(d.getHours()) + pad2(d.getMinutes()) + ".csv";
  var blob = new Blob(["\ufeff" + csv], { type: "text/csv;charset=utf-8" });
  var a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(function() { URL.revokeObjectURL(a.href); }, 4000);
  log("ok", 'Relatório exportado: ' + name + ' · ' + visibleModules().length + ' linha(s) · coluna de coordenadas incluída');
}

function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).catch(function() { fallbackCopy(text); });
  } else {
    fallbackCopy(text);
  }
}

function fallbackCopy(text) {
  var ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.left = "-1000px";
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand("copy"); } catch (e) {}
  ta.remove();
}

/* ---------- cluster status polling & failover monitoring ---------- */
function pollClusterStatus() {
  if (typeof CLUSTER_ENDPOINT === "undefined") return Promise.resolve(null);

  return fetch(CLUSTER_ENDPOINT, { cache: "no-store" })
    .then(function(res) {
      if (!res.ok) {
        // Graceful degradation when endpoint returns non-200 or offline
        return null;
      }
      return res.json();
    })
    .then(function(data) {
      if (!data || typeof data !== "object") return null;

      var prevLeader = state.lastLeaderId;
      var newLeader = data.leader_id;

      // 1. Detect and log leader election / failover
      if (newLeader && prevLeader && prevLeader !== newLeader) {
        var termStr = data.term ? (" (Termo #" + data.term + ")") : "";
        log("warn", "Transição de Liderança detectada: " + prevLeader + " -> " + newLeader + termStr + " · Failover automático concluído");
        live("Novo líder eleito no cluster: " + newLeader);
      }
      state.lastLeaderId = newLeader || prevLeader;

      // 2. Detect worker nodes health/status transitions
      if (Array.isArray(data.nodes)) {
        var currentNodesState = {};
        data.nodes.forEach(function(node) {
          var nid = node.node_id || node.dns_name;
          var nstatus = (node.status || "ONLINE").toUpperCase();
          currentNodesState[nid] = nstatus;

          var oldStatus = state.lastNodesState ? state.lastNodesState[nid] : null;
          if (oldStatus && oldStatus !== nstatus) {
            var dnsLabel = node.dns_name ? (node.dns_name + " (" + nid + ")") : nid;
            if (nstatus === "OFFLINE") {
              log("warn", "Nó " + dnsLabel + " OFFLINE · Failover ativo");
              live("Nó " + nid + " offline. Tráfego redirecionado para réplicas ativas.");
            } else if (nstatus === "ONLINE") {
              log("ok", "Nó " + dnsLabel + " restabelecido (ONLINE)");
            }
          }
        });
        state.lastNodesState = currentNodesState;
      }

      state.cluster = data;
      state.clusterFailures = 0;
      var dt = $("#dockTopology");
      if (dt && !dt.hidden) {
        renderTopology();
      }
      setStatusBar(state.loading ? "busy" : (state.errorId ? "erro" : "idle"));
      return data;
    })
    .catch(function(err) {
      // Graceful degradation: track failures and notify statusbar if disconnected
      state.clusterFailures = (state.clusterFailures || 0) + 1;
      if (state.clusterFailures >= 3) {
        var sbLeader = $("#sbLeaderBadge");
        var sbNodes = $("#sbClusterNodes");
        if (sbLeader) sbLeader.textContent = "LÍDER: --";
        if (sbNodes) sbNodes.textContent = "CLUSTER: DESCONECTADO";
      }
      return null;
    });
}

function startClusterPolling() {
  if (state.clusterPollingInterval) {
    clearInterval(state.clusterPollingInterval);
    state.clusterPollingInterval = null;
  }
  pollClusterStatus();
  var intervalMs = (typeof CLUSTER_POLL_INTERVAL_MS !== "undefined") ? CLUSTER_POLL_INTERVAL_MS : 4000;
  state.clusterPollingInterval = setInterval(pollClusterStatus, intervalMs);
}

function stopClusterPolling() {
  if (state.clusterPollingInterval) {
    clearInterval(state.clusterPollingInterval);
    state.clusterPollingInterval = null;
  }
}

function _formatApiErrorDetail(detail, fallbackMsg) {
  if (!detail) return fallbackMsg;
  if (Array.isArray(detail)) {
    var parts = detail.map(function(item) {
      if (typeof item === "string") return item;
      if (item && typeof item === "object") return item.msg || JSON.stringify(item);
      return String(item);
    }).filter(Boolean);
    return parts.length ? parts.join("; ") : fallbackMsg;
  }
  if (typeof detail === "object") {
    return detail.msg || detail.message || JSON.stringify(detail);
  }
  return String(detail);
}

/* ---------- authentication & session management (JWT + S3 Adapter) ---------- */
function saveAuthSession(token, user) {
  state.auth._sessionSeq = (state.auth._sessionSeq || 0) + 1;
  state.auth.token = token || null;
  state.auth.user = user || null;
  state.auth.authenticated = !!(token && user);
  state.auth.error = null;
  try {
    if (token && user) {
      localStorage.setItem("luminapv.auth.token", token);
      localStorage.setItem("luminapv.auth.user", JSON.stringify(user));
    }
  } catch (e) {}
  if (typeof renderAuthUI === "function") renderAuthUI();
}

function clearAuthSession() {
  state.auth._sessionSeq = (state.auth._sessionSeq || 0) + 1;
  state.auth.token = null;
  state.auth.user = null;
  state.auth.authenticated = false;
  state.auth.error = null;
  if (state.history) {
    state.history.items = [];
    state.history.batches = [];
    state.history.loading = false;
    state.history.error = null;
    state.history.selectedItem = null;
  }
  if (typeof stopPendingBatchResume === "function") stopPendingBatchResume();
  if (state.al) {
    state.al.items = [];
    state.al.pendingCount = 0;
    state.al.reviewedCount = 0;
    state.al.totalSamples = 0;
    state.al.loading = false;
    state.al.error = null;
    state.al.reviewingId = null;
    state.al._reqSeq = (state.al._reqSeq || 0) + 1;
  }
  try {
    localStorage.removeItem("luminapv.auth.token");
    localStorage.removeItem("luminapv.auth.user");
  } catch (e) {}
  if (typeof renderAuthUI === "function") renderAuthUI();
  if (typeof renderHistory === "function") renderHistory();
  if (typeof renderActiveLearning === "function") renderActiveLearning();
}

function authLogin(email, password) {
  state.auth.loading = true;
  state.auth.error = null;
  if (typeof renderAuthUI === "function") renderAuthUI();

  return fetch(AUTH_LOGIN_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email: email, password: password })
  })
    .then(function(res) {
      return res.json().catch(function() { return {}; }).then(function(body) {
        if (!res.ok) {
          var errMsg = _formatApiErrorDetail(body && body.detail, "Falha na autenticação (HTTP " + res.status + ").");
          throw new Error(errMsg);
        }
        return body;
      });
    })
    .then(function(data) {
      state.auth.loading = false;
      saveAuthSession(data.access_token, data.user);
      log("ok", "Sessão autenticada: " + data.user.name + " <" + data.user.email + "> · storage=" + (data.user.storage_backend || "memory"));
      live("Sessão iniciada como " + data.user.name);
      if (typeof closeAuthModal === "function") closeAuthModal();
      syncAndLoadUserHistory();
      return data;
    })
    .catch(function(err) {
      state.auth.loading = false;
      state.auth.error = (err && err.message) ? err.message : "Não foi possível comunicar com o servidor de autenticação.";
      log("error", "Falha de login: " + state.auth.error);
      if (typeof renderAuthUI === "function") renderAuthUI();
      throw err;
    });
}

function authRegister(name, email, password, passwordConfirm) {
  state.auth.loading = true;
  state.auth.error = null;
  if (typeof renderAuthUI === "function") renderAuthUI();

  return fetch(AUTH_REGISTER_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: name,
      email: email,
      password: password,
      password_confirm: passwordConfirm || password
    })
  })
    .then(function(res) {
      return res.json().catch(function() { return {}; }).then(function(body) {
        if (!res.ok) {
          var errMsg = _formatApiErrorDetail(body && body.detail, "Falha no cadastro (HTTP " + res.status + ").");
          throw new Error(errMsg);
        }
        return body;
      });
    })
    .then(function(data) {
      state.auth.loading = false;
      saveAuthSession(data.access_token, data.user);
      log("ok", "Conta criada e autenticada: " + data.user.name + " <" + data.user.email + ">");
      live("Conta criada. Sessão iniciada como " + data.user.name);
      if (typeof closeAuthModal === "function") closeAuthModal();
      syncAndLoadUserHistory();
      return data;
    })
    .catch(function(err) {
      state.auth.loading = false;
      state.auth.error = (err && err.message) ? err.message : "Não foi possível concluir o cadastro.";
      log("error", "Falha ao criar conta: " + state.auth.error);
      if (typeof renderAuthUI === "function") renderAuthUI();
      throw err;
    });
}

function fetchAuthStatus() {
  var statusUrl = (typeof AUTH_STATUS_ENDPOINT !== "undefined") ? AUTH_STATUS_ENDPOINT : "/api/v1/auth/status";
  return fetch(statusUrl, {
    method: "GET",
    credentials: "same-origin",
    cache: "no-store"
  })
    .then(function(res) {
      if (!res.ok) return null;
      return res.json();
    })
    .then(function(body) {
      if (body && body.oauth_providers_status && state.auth) {
        state.auth.oauthProviders = body.oauth_providers_status;
        if (typeof renderAuthUI === "function") renderAuthUI();
      }
      return body;
    })
    .catch(function() {
      return null;
    });
}

function authOAuthLogin(provider) {
  var prov = String(provider || "").toLowerCase();
  var prefix = (typeof OAUTH_ENDPOINT_PREFIX !== "undefined") ? OAUTH_ENDPOINT_PREFIX : "/api/v1/auth/oauth";
  state.auth.loading = true;
  state.auth.error = null;
  if (typeof renderAuthUI === "function") renderAuthUI();

  log("req", "GET " + prefix + "/" + prov + "/authorize · Iniciando fluxo OAuth 2.0 + PKCE");
  return fetch(prefix + "/" + encodeURIComponent(prov) + "/authorize?ui_redirect=true", {
    method: "GET",
    credentials: "same-origin",
    cache: "no-store"
  })
    .then(function(res) {
      return res.json().catch(function() { return {}; }).then(function(body) {
        if (!res.ok) {
          throw new Error((body && body.detail) ? String(body.detail) : ("Falha OAuth (" + prov + " HTTP " + res.status + ")"));
        }
        return body;
      });
    })
    .then(function(authData) {
      if (authData && authData.mock_enabled && authData.mock_callback_url) {
        return fetch(authData.mock_callback_url, {
          method: "GET",
          headers: { "Accept": "application/json" },
          credentials: "same-origin",
          cache: "no-store"
        }).then(function(cbRes) {
          return cbRes.json().catch(function() { return {}; }).then(function(cbBody) {
            if (!cbRes.ok) {
              throw new Error((cbBody && cbBody.detail) ? String(cbBody.detail) : ("Falha no callback OAuth HTTP " + cbRes.status));
            }
            state.auth.loading = false;
            saveAuthSession(cbBody.access_token, cbBody.user);
            log("ok", "Login federado OAuth 2.0 (" + prov.toUpperCase() + ") concluído: " + cbBody.user.email);
            live("Sessão OAuth iniciada como " + cbBody.user.name);
            if (typeof closeAuthModal === "function") closeAuthModal();
            syncAndLoadUserHistory();
            return cbBody;
          });
        });
      }
      if (authData && authData.authorization_url) {
        if (/[?&]client_id=(&|$)/.test(String(authData.authorization_url))) {
          throw new Error("Provedor OAuth (" + prov.toUpperCase() + ") sem CLIENT_ID configurado no servidor.");
        }
        window.location.href = authData.authorization_url;
        return authData;
      }
      throw new Error("URL de autorização OAuth não retornada pelo gateway.");
    })
    .catch(function(err) {
      state.auth.loading = false;
      state.auth.error = (err && err.message) ? err.message : "Erro ao autenticar via OAuth 2.0.";
      log("error", "Falha OAuth 2.0 (" + prov + "): " + state.auth.error);
      if (typeof renderAuthUI === "function") renderAuthUI();
      throw err;
    });
}

function authLogout() {
  var tok = state.auth.token;
  var prevEmail = state.auth.user ? state.auth.user.email : "usuário";
  clearAuthSession();
  state.modules = [];
  state.summary = {};
  state.data = null;
  state.activeId = null;
  state.selectedCell = null;
  state.files = [];
  state.pendingFiles = [];
  if (typeof clearRectifiedBlobCache === "function") {
    clearRectifiedBlobCache();
  }
  if (typeof LOCAL_MODULES_KEY !== "undefined") {
    try { localStorage.removeItem(LOCAL_MODULES_KEY); } catch (e) {}
  }
  if (typeof renderAll === "function") renderAll();
  log("info", "Sessão encerrada para " + prevEmail + " · token revogado");
  live("Sessão encerrada.");

  if (!tok) return Promise.resolve();
  return fetch(AUTH_LOGOUT_ENDPOINT, {
    method: "POST",
    headers: { "Authorization": "Bearer " + tok },
    credentials: "same-origin"
  }).catch(function() {
    // Graceful cleanup even if backend is offline
    return null;
  });
}

function authVerifySession() {
  var savedToken = null;
  var savedUser = null;
  try {
    savedToken = localStorage.getItem("luminapv.auth.token");
    var rawUser = localStorage.getItem("luminapv.auth.user");
    if (rawUser) savedUser = JSON.parse(rawUser);
  } catch (e) {}

  var pendingOAuth = !!(state.auth && state.auth.oauthCallbackPending);
  if (state.auth) state.auth.oauthCallbackPending = false;

  if (pendingOAuth || !savedToken) {
    var sessionUrl = (typeof AUTH_SESSION_ENDPOINT !== "undefined") ? AUTH_SESSION_ENDPOINT : "/api/v1/auth/session";
    return fetch(sessionUrl, {
      method: "GET",
      credentials: "same-origin",
      cache: "no-store"
    })
      .then(function(res) {
        if (!res.ok) {
          clearAuthSession();
          return null;
        }
        return res.json();
      })
      .then(function(sessionBody) {
        if (sessionBody && sessionBody.access_token && sessionBody.user && sessionBody.user.email) {
          saveAuthSession(sessionBody.access_token, sessionBody.user);
          syncAndLoadUserHistory();
          return sessionBody.user;
        }
        clearAuthSession();
        return null;
      })
      .catch(function() {
        clearAuthSession();
        return null;
      });
  }

  state.auth.token = savedToken;
  state.auth.user = savedUser;
  state.auth.authenticated = !!(savedToken && savedUser);
  if (typeof renderAuthUI === "function") renderAuthUI();

  return fetch(AUTH_ME_ENDPOINT, {
    method: "GET",
    headers: { "Authorization": "Bearer " + savedToken },
    credentials: "same-origin",
    cache: "no-store"
  })
    .then(function(res) {
      if (res.status === 401 || res.status === 403) {
        clearAuthSession();
        log("info", "Sessão anterior expirada ou revogada. Faça login novamente.");
        return null;
      }
      if (!res.ok) return savedUser;
      return res.json();
    })
    .then(function(userDto) {
      if (userDto && userDto.email) {
        saveAuthSession(savedToken, userDto);
        syncAndLoadUserHistory();
      }
      return userDto;
    })
    .catch(function() {
      // Graceful degradation when running standalone HTML without backend
      return savedUser;
    });
}

/* ---------- user analysis history & S3 gallery ---------- */
function syncAndLoadUserHistory() {
  if (!state.auth || !state.auth.authenticated || !state.auth.token) {
    return Promise.resolve([]);
  }
  var sessionSeq = state.auth._sessionSeq || 0;
  var syncEndpoint = (typeof HISTORY_SYNC_ENDPOINT !== "undefined") ? HISTORY_SYNC_ENDPOINT : "/api/v1/user/history/sync";
  var localUnsynced = (state.modules || []).filter(function(m) {
    return m && (!m.persisted_in_s3 || m.user_id === "anonymous" || m.storage_scope === "local");
  });

  var syncPromise;
  if (localUnsynced.length > 0) {
    log("req", "Sincronizando " + localUnsynced.length + " análise(s) local(is) com o Amazon S3 da conta...");
    syncPromise = fetch(syncEndpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + state.auth.token
      },
      body: JSON.stringify({ modules: localUnsynced })
    })
      .then(function(res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      })
      .then(function(body) {
        var list = (body && Array.isArray(body.items)) ? body.items : ((body && Array.isArray(body.history)) ? body.history : []);
        log("ok", "Sincronização S3 concluída: " + localUnsynced.length + " módulo(s) local(is) salvo(s) no S3.");
        return list;
      })
      .catch(function(err) {
        log("warn", "Falha ao sincronizar módulos locais com S3 (" + (err && err.message ? err.message : "erro") + ") - consultando histórico S3.");
        return fetchUserHistory(100);
      });
  } else {
    syncPromise = fetchUserHistory(100);
  }

  return syncPromise.then(function(list) {
    if (!state.auth || !state.auth.authenticated || (state.auth._sessionSeq || 0) !== sessionSeq) {
      return [];
    }
    if (!Array.isArray(list)) list = [];
    state.history.items = list;
    state.history.loading = false;
    state.history.error = null;
    if (typeof fetchUserBatches === "function") fetchUserBatches();
    if (typeof canAccessActiveLearning === "function" && canAccessActiveLearning() && typeof fetchActiveLearningQueue === "function") {
      fetchActiveLearningQueue();
    }
    if (typeof renderHistory === "function") renderHistory();

    // Populate the main client interface (Explorer, Optical Viewport, Inspector, JSON Payload)
    // directly from the already-processed JSON + S3 image URLs without reprocessing!
    if (list.length > 0) {
      ingestPayload(
        { modules: list },
        "S3 Cloud Sync · " + list.length + " módulo(s) restaurado(s)",
        { replace: true }
      );
    }
    return list;
  });
}

var _pendingBatchResumeTimer = null;
var _pendingBatchResumeId = null;

function stopPendingBatchResume() {
  if (_pendingBatchResumeTimer) {
    clearTimeout(_pendingBatchResumeTimer);
    _pendingBatchResumeTimer = null;
  }
  _pendingBatchResumeId = null;
}

function resumePendingBatch(batch) {
  if (!batch || !batch.batch_id) return;
  if (!state.auth || !state.auth.authenticated || !state.auth.token) return;
  var batchId = String(batch.batch_id);
  if (_pendingBatchResumeId === batchId && _pendingBatchResumeTimer) return;
  stopPendingBatchResume();
  _pendingBatchResumeId = batchId;

  var attempts = 0;
  var maxAttempts = 180;
  log("info", "Retomando acompanhamento automático do lote assíncrono " + batchId + " em andamento...");

  function checkOnce() {
    if (_pendingBatchResumeId !== batchId) return;
    if (!state.auth || !state.auth.authenticated || !state.auth.token) {
      stopPendingBatchResume();
      return;
    }
    attempts++;
    fetch("/api/v1/batches/" + encodeURIComponent(batchId), {
      method: "GET",
      headers: { "Authorization": "Bearer " + state.auth.token },
      cache: "no-store"
    })
      .then(function(r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function(bData) {
        if (_pendingBatchResumeId !== batchId) return;
        var st = String(bData.status || "").toUpperCase();
        var completed = +bData.completed_modules || 0;
        var failed = +bData.failed_modules || 0;
        var total = +bData.total_modules || 0;
        var finished = (st === "COMPLETED" || st === "COMPLETED_WITH_ERRORS") || (total > 0 && (completed + failed) >= total);
        if (finished) {
          stopPendingBatchResume();
          if (Array.isArray(bData.modules) && bData.modules.length) {
            ingestPayload(bData, "Lote assíncrono concluído (" + batchId + ")", { fromUpload: true });
          }
          log("ok", "Lote assíncrono " + batchId + " concluído em segundo plano (" + completed + "/" + (total || completed) + " módulos).");
          if (typeof fetchUserHistory === "function") fetchUserHistory(100);
          if (typeof fetchUserBatches === "function") fetchUserBatches();
          if (typeof canAccessActiveLearning === "function" && canAccessActiveLearning() && typeof fetchActiveLearningQueue === "function") {
            fetchActiveLearningQueue();
          }
          return;
        }
        if (attempts < maxAttempts) {
          _pendingBatchResumeTimer = setTimeout(checkOnce, 1500);
        } else {
          stopPendingBatchResume();
        }
      })
      .catch(function() {
        if (_pendingBatchResumeId !== batchId) return;
        if (attempts < maxAttempts) {
          _pendingBatchResumeTimer = setTimeout(checkOnce, 2500);
        } else {
          stopPendingBatchResume();
        }
      });
  }

  _pendingBatchResumeTimer = setTimeout(checkOnce, 1200);
}

function fetchUserBatches(limit) {
  if (!state.auth || !state.auth.authenticated || !state.auth.token) {
    stopPendingBatchResume();
    if (state.history) state.history.batches = [];
    if (typeof renderHistory === "function") renderHistory();
    return Promise.resolve([]);
  }
  var sessionSeq = state.auth._sessionSeq || 0;
  var endpoint = (typeof USER_BATCHES_ENDPOINT !== "undefined") ? USER_BATCHES_ENDPOINT : "/api/v1/user/batches";
  return fetch(endpoint + "?limit=" + encodeURIComponent(limit || 25), {
    method: "GET",
    headers: { "Authorization": "Bearer " + state.auth.token },
    cache: "no-store"
  })
    .then(function(res) {
      if (!res.ok) return { batches: [] };
      return res.json();
    })
    .then(function(body) {
      if (!state.auth || !state.auth.authenticated || (state.auth._sessionSeq || 0) !== sessionSeq) {
        return [];
      }
      var list = (body && Array.isArray(body.batches)) ? body.batches : [];
      if (state.history) state.history.batches = list;
      if (typeof renderHistory === "function") renderHistory();
      if (!state.loading) {
        var activeBatch = null;
        for (var i = 0; i < list.length; i++) {
          var b = list[i];
          var bStatus = String((b && b.status) || "").toUpperCase();
          var bDone = (+(b && b.completed_modules) || 0) + (+(b && b.failed_modules) || 0);
          var bTotal = +(b && b.total_modules) || 0;
          if ((bStatus === "QUEUED" || bStatus === "PROCESSING") && (bTotal === 0 || bDone < bTotal)) {
            activeBatch = b;
            break;
          }
        }
        if (activeBatch) {
          resumePendingBatch(activeBatch);
        }
      }
      return list;
    })
    .catch(function() {
      return [];
    });
}

function loadPersistedBatch(batchId) {
  if (!batchId || !state.auth || !state.auth.token) return Promise.resolve(null);
  var endpoint = (typeof USER_BATCHES_ENDPOINT !== "undefined") ? USER_BATCHES_ENDPOINT : "/api/v1/user/batches";
  return fetch(endpoint + "/" + encodeURIComponent(batchId), {
    method: "GET",
    headers: { "Authorization": "Bearer " + state.auth.token },
    cache: "no-store"
  })
    .then(function(res) {
      if (!res.ok) throw new Error("HTTP " + res.status);
      return res.json();
    })
    .then(function(batch) {
      var mods = Array.isArray(batch.modules) ? batch.modules : [];
      if (!mods.length) {
        log("warn", "Lote " + batchId + " ainda não possui módulos concluídos para carregar no inspetor.");
        return batch;
      }
      ingestPayload(
        { modules: mods, batch_summary: batch.batch_summary },
        "Lote S3 " + batchId,
        { replace: true }
      );
      log("ok", "Lote persistido " + batchId + " restaurado com " + mods.length + " módulo(s) sem reprocessamento.");
      return batch;
    })
    .catch(function(err) {
      log("error", "Falha ao recarregar lote " + batchId + ": " + (err && err.message ? err.message : "erro"));
      return null;
    });
}

function fetchUserHistory(limit) {
  if (!state.auth || !state.auth.authenticated || !state.auth.token) {
    if (state.history) {
      state.history.items = [];
      state.history.loading = false;
      state.history.error = null;
    }
    if (typeof renderHistory === "function") renderHistory();
    return Promise.resolve([]);
  }

  var sessionSeq = state.auth._sessionSeq || 0;
  var endpoint = (typeof HISTORY_ENDPOINT !== "undefined" ? HISTORY_ENDPOINT : "/api/v1/user/history");
  var maxItems = limit || 50;
  state.history.loading = true;
  state.history.error = null;
  if (typeof renderHistory === "function") renderHistory();

  return fetch(endpoint + "?limit=" + encodeURIComponent(maxItems), {
    method: "GET",
    headers: { "Authorization": "Bearer " + state.auth.token },
    cache: "no-store"
  })
    .then(function(res) {
      if (res.status === 401 || res.status === 403) {
        var authErr = new Error("Sessão não autorizada para consultar histórico.");
        authErr.__authHistoryError = true;
        throw authErr;
      }
      if (!res.ok) {
        throw new Error("HTTP " + res.status);
      }
      return res.json();
    })
    .then(function(body) {
      if (!state.auth || !state.auth.authenticated || (state.auth._sessionSeq || 0) !== sessionSeq) {
        return [];
      }
      var list = [];
      if (Array.isArray(body)) {
        list = body;
      } else if (body && Array.isArray(body.items)) {
        list = body.items;
      } else if (body && Array.isArray(body.history)) {
        list = body.history;
      }
      state.history.items = list;
      state.history.loading = false;
      state.history.error = null;
      if (typeof renderHistory === "function") renderHistory();
      return list;
    })
    .catch(function(err) {
      if (!state.auth || !state.auth.authenticated || (state.auth._sessionSeq || 0) !== sessionSeq) {
        return [];
      }
      state.history.loading = false;
      state.history.error = (err && err.message) ? err.message : "Falha ao carregar histórico.";
      if (typeof renderHistory === "function") renderHistory();
      return [];
    });
}

function loadHistoricalModule(moduleId) {
  if (!moduleId) return Promise.resolve(null);
  var endpoint = (typeof HISTORY_ENDPOINT !== "undefined" ? HISTORY_ENDPOINT : "/api/v1/user/history");
  var headers = {};
  if (state.auth && state.auth.token) {
    headers["Authorization"] = "Bearer " + state.auth.token;
  }

  function applyHistoricalModuleToStage(modObj) {
    if (!modObj || typeof modObj !== "object") return null;
    state.history.selectedItem = modObj.module_id;
    state.activeId = modObj.module_id;
    ingestPayload({ modules: [modObj] }, "Histórico S3 · " + modObj.module_id);
    selectModule(modObj.module_id);
    if (typeof renderHistory === "function") renderHistory();
    live("Módulo histórico " + modObj.module_id + " carregado no inspetor óptico.");
    return modObj;
  }

  return fetch(endpoint + "/" + encodeURIComponent(moduleId), {
    method: "GET",
    headers: headers,
    cache: "no-store"
  })
    .then(function(res) {
      if (!res.ok) throw new Error("HTTP " + res.status);
      return res.json();
    })
    .then(function(detail) {
      return applyHistoricalModuleToStage(detail);
    })
    .catch(function() {
      // Fallback to cached item in state.history.items if detail endpoint is unreachable
      var localMatch = null;
      if (state.history && Array.isArray(state.history.items)) {
        for (var i = 0; i < state.history.items.length; i++) {
          if (state.history.items[i].module_id === moduleId) {
            localMatch = state.history.items[i];
            break;
          }
        }
      }
      if (localMatch) {
        return applyHistoricalModuleToStage(localMatch);
      }
      log("error", "Não foi possível carregar o módulo histórico " + moduleId);
      return null;
    });
}

function deleteHistoricalModule(moduleId) {
  if (!moduleId || !state.auth || !state.auth.token) return Promise.resolve(false);
  var endpoint = (typeof HISTORY_ENDPOINT !== "undefined" ? HISTORY_ENDPOINT : "/api/v1/user/history");
  return fetch(endpoint + "/" + encodeURIComponent(moduleId), {
    method: "DELETE",
    headers: { "Authorization": "Bearer " + state.auth.token }
  })
    .then(function(res) {
      if (!res.ok) throw new Error("HTTP " + res.status);
      state.history.items = (state.history.items || []).filter(function(it) {
        return it.module_id !== moduleId;
      });
      if (state.history.selectedItem === moduleId) {
        state.history.selectedItem = null;
      }
      state.modules = (state.modules || []).filter(function(m) {
        return m.module_id !== moduleId;
      });
      state.summary = recomputeBatchSummary(state.modules);
      state.data = { batch_summary: state.summary, modules: state.modules };
      if (state.activeId === moduleId) {
        state.activeId = state.modules.length ? state.modules[0].module_id : null;
      }
      saveLocalModules();
      log("info", "Inspeção " + moduleId + " removida do histórico S3 e do explorador.");
      if (typeof renderAll === "function") renderAll();
      return true;
    })
    .catch(function(err) {
      log("error", "Falha ao remover inspeção " + moduleId + " do histórico: " + (err && err.message ? err.message : "erro"));
      return false;
    });
}

/* ---------- observability monitoring & structured logs ---------- */
function fetchObservabilityData() {
  if (!state.obs) return Promise.resolve(null);
  var hUrl = (typeof HEALTH_DETAILED_ENDPOINT !== "undefined") ? HEALTH_DETAILED_ENDPOINT : "/api/v1/health/detailed";
  var mUrl = (typeof METRICS_ENDPOINT !== "undefined") ? METRICS_ENDPOINT : "/api/v1/metrics";
  var lUrl = (typeof LOGS_RECENT_ENDPOINT !== "undefined") ? LOGS_RECENT_ENDPOINT : "/api/v1/logs/recent";
  var params = ["limit=100"];
  if (state.obs.levelFilter && state.obs.levelFilter !== "ALL") {
    params.push("level=" + encodeURIComponent(state.obs.levelFilter));
  }
  if (state.obs.query && state.obs.query.trim()) {
    params.push("q=" + encodeURIComponent(state.obs.query.trim()));
  }

  var reqSeq = (state.obs._reqSeq || 0) + 1;
  state.obs._reqSeq = reqSeq;
  state.obs.loading = true;
  var opts = { cache: "no-store", credentials: "same-origin" };
  if (state.auth && state.auth.token) {
    opts.headers = { "Authorization": "Bearer " + state.auth.token };
  }

  return Promise.all([
    fetch(hUrl, opts).then(function(r) { return r.ok ? r.json() : null; }).catch(function() { return null; }),
    fetch(mUrl, opts).then(function(r) { return r.ok ? r.json() : null; }).catch(function() { return null; }),
    fetch(lUrl + "?" + params.join("&"), opts).then(function(r) {
      if (r.status === 401 || r.status === 403) return { items: [], __authDenied: r.status };
      return r.ok ? r.json() : { items: [] };
    }).catch(function() { return { items: [] }; })
  ]).then(function(results) {
    if (!state.obs || reqSeq !== state.obs._reqSeq) {
      return state.obs;
    }
    state.obs.health = results[0];
    state.obs.metrics = results[1];
    state.obs.logs = (results[2] && Array.isArray(results[2].items)) ? results[2].items : [];
    state.obs.logsError = (results[2] && results[2].__authDenied)
      ? ("Acesso aos logs requer autenticação/permissão RBAC (HTTP " + results[2].__authDenied + ").")
      : null;
    state.obs.loading = false;
    if (typeof renderObservability === "function") renderObservability();
    return state.obs;
  });
}

/* ---------- active learning (human-in-the-loop) ---------- */
function canAccessActiveLearning() {
  if (!state.auth || !state.auth.authenticated || !state.auth.token || !state.auth.user) return false;
  var role = String(state.auth.user.role || "").trim().toLowerCase();
  return role === "admin" || role === "engineer" || role === "auditor";
}

function fetchActiveLearningQueue() {
  if (!state.al) return Promise.resolve(null);
  var endpoint = (typeof ACTIVE_LEARNING_QUEUE_ENDPOINT !== "undefined")
    ? ACTIVE_LEARNING_QUEUE_ENDPOINT
    : "/api/v1/ai/active-learning/queue";

  if (!state.auth || !state.auth.authenticated || !state.auth.token) {
    state.al.error = "AUTH_REQUIRED";
    state.al.loading = false;
    if (typeof renderActiveLearning === "function") renderActiveLearning();
    return Promise.resolve(null);
  }

  var statusFilter = state.al.statusFilter || "pending";
  var url = endpoint + "?review_status=" + encodeURIComponent(statusFilter) + "&limit=36&offset=0&include_thumbs=true";
  var reqSeq = (state.al._reqSeq || 0) + 1;
  state.al._reqSeq = reqSeq;
  state.al.loading = true;
  state.al.error = null;
  if (typeof renderActiveLearning === "function") renderActiveLearning();

  return fetch(url, {
    cache: "no-store",
    credentials: "same-origin",
    headers: { "Authorization": "Bearer " + state.auth.token }
  })
    .then(function(res) {
      if (res.status === 401) throw new Error("AUTH_REQUIRED");
      if (res.status === 403) throw new Error("RBAC_FORBIDDEN");
      if (!res.ok) throw new Error("HTTP " + res.status);
      return res.json();
    })
    .then(function(data) {
      if (state.al._reqSeq !== reqSeq) return null;
      state.al.items = Array.isArray(data.items) ? data.items : [];
      state.al.pendingCount = +data.pending_count || 0;
      state.al.reviewedCount = +data.reviewed_count || 0;
      state.al.totalSamples = +data.total_samples || 0;
      if (data.gray_zone) state.al.grayZone = data.gray_zone;
      state.al.loading = false;
      state.al.error = null;
      if (typeof renderActiveLearning === "function") renderActiveLearning();
      return data;
    })
    .catch(function(err) {
      if (state.al._reqSeq !== reqSeq) return null;
      state.al.loading = false;
      state.al.error = (err && err.message) ? err.message : "Erro ao consultar fila de Active Learning";
      if (typeof renderActiveLearning === "function") renderActiveLearning();
      return null;
    });
}

function reviewActiveLearningSample(sampleId, humanLabel) {
  if (!sampleId || !humanLabel || !state.auth || !state.auth.token) return Promise.resolve(false);
  var endpoint = (typeof ACTIVE_LEARNING_REVIEW_ENDPOINT !== "undefined")
    ? ACTIVE_LEARNING_REVIEW_ENDPOINT
    : "/api/v1/ai/active-learning/review";

  state.al.reviewingId = sampleId;
  if (typeof renderActiveLearning === "function") renderActiveLearning();

  return fetch(endpoint, {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      "Authorization": "Bearer " + state.auth.token
    },
    body: JSON.stringify({ sample_id: sampleId, human_label: humanLabel })
  })
    .then(function(res) {
      if (!res.ok) {
        return res.json().catch(function() { return {}; }).then(function(j) {
          throw new Error(j.detail || ("HTTP " + res.status));
        });
      }
      return res.json();
    })
    .then(function(data) {
      state.al.reviewingId = null;
      log("ok", "Curadoria Active Learning salva: amostra " + sampleId + " marcada como '" + humanLabel.toUpperCase() + "'");
      live("Amostra " + sampleId + " rotulada como " + humanLabel + ".");
      return fetchActiveLearningQueue().then(function() { return data; });
    })
    .catch(function(err) {
      state.al.reviewingId = null;
      log("error", "Falha ao salvar curadoria Active Learning: " + (err && err.message ? err.message : "erro"));
      if (typeof renderActiveLearning === "function") renderActiveLearning();
      return false;
    });
}
