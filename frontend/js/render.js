/**
 * LuminaPV - DOM Render Pipeline
 * Orchestrates viewport layout, optical grid transformation, inspector panels, tree explorer, and status updates.
 */

/* ---------- rectified base64 -> cached Blob URL helper ---------- */
var _rectifiedBlobCache = {};

function getRectifiedObjectUrl(moduleObj) {
  if (!moduleObj || !moduleObj.rectified_image) return null;
  var src = String(moduleObj.rectified_image);
  if (src.indexOf("data:") !== 0) return src;
  var cacheKey = (moduleObj.content_sha256 || moduleObj.module_id || "") + ":" + src.length;
  if (_rectifiedBlobCache[cacheKey]) return _rectifiedBlobCache[cacheKey];
  try {
    var commaIdx = src.indexOf(",");
    if (commaIdx < 0) return src;
    var header = src.slice(5, commaIdx);
    var mime = header.split(";")[0] || "image/jpeg";
    var bin = atob(src.slice(commaIdx + 1));
    var len = bin.length;
    var bytes = new Uint8Array(len);
    for (var i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
    var blobUrl = URL.createObjectURL(new Blob([bytes], { type: mime }));
    _rectifiedBlobCache[cacheKey] = blobUrl;
    return blobUrl;
  } catch (e) {
    return src;
  }
}

function clearRectifiedBlobCache() {
  Object.keys(_rectifiedBlobCache).forEach(function(k) {
    try { URL.revokeObjectURL(_rectifiedBlobCache[k]); } catch (e) {}
  });
  _rectifiedBlobCache = {};
}

function safeCssUrl(rawUrl) {
  if (!rawUrl) return "";
  var s = String(rawUrl).trim();
  if (!/^(blob:|data:image\/|https?:\/\/|\/)/i.test(s)) return "";
  return s.replace(/[\r\n]/g, "").replace(/[\\'"()]/g, function(ch) { return "\\" + ch; });
}

/* ---------- render: metrics ---------- */
function renderMetrics() {
  var s = state.summary;
  var has = !state.loading && !!s && state.modules.length > 0;
  var mIns = $("#mInspected");
  if (mIns) mIns.textContent = has ? pad2(+summaryOr(s.total_modules, 0)) : "--";
  var mInsSub = $("#mInspectedSub");
  if (mInsSub) mInsSub.textContent = has ? "módulos no lote inspecionado" : (state.loading ? "analisando..." : "aguardando lote");

  var dm = has ? +summaryOr(s.defective_modules_count, 0) : null;
  var tm = has ? (+summaryOr(s.total_modules, 0) || 0) : null;
  var rate = has ? summaryOr(s.batch_failure_percentage, tm ? (dm / tm * 100) : null) : null;
  var fv = $("#mFailure");
  if (fv) {
    fv.textContent = has ? pct(rate) : "--";
    fv.className = "metric-v" + (has ? (rate > 0 ? " is-fail" : " is-pass") : "");
  }
  var mFailSub = $("#mFailureSub");
  if (mFailSub) mFailSub.textContent = has ? (int(dm) + "/" + int(tm) + " módulos reprovados") : (state.loading ? "analisando..." : "aguardando lote");

  var ct = computeCellTotals();
  var mCells = $("#mCells");
  if (mCells) mCells.textContent = has ? int(ct.defective) : "--";
  var mCellsSub = $("#mCellsSub");
  if (mCellsSub) mCellsSub.textContent = has ? (int(ct.defective) + " de " + int(ct.total) + " células (" + pct(ct.total ? ct.defective / ct.total * 100 : 0) + ")") : (state.loading ? "analisando..." : "aguardando lote");

  var mDegr = $("#mDegr");
  if (mDegr) mDegr.textContent = has ? pct(summaryOr(s.average_cell_degradation_percentage, ct.total ? ct.defective / ct.total * 100 : 0)) : "--";
  var mDegrSub = $("#mDegrSub");
  if (mDegrSub) mDegrSub.textContent = has ? "perda média de área por célula" : (state.loading ? "analisando..." : "aguardando lote");

  var ing = $("#ingestBtn");
  if (ing) ing.disabled = !!state.loading;

  var exp = $("#exportBtn");
  if (exp) exp.disabled = !has || state.loading;

  var clr = $("#clearBatchBtn");
  if (clr) clr.disabled = !state.modules.length || state.loading;

  var worst = 0;
  state.modules.forEach(function(m) { worst = Math.max(worst, +m.module_damage_percentage || 0); });
  var bar = $("#globalBar");
  if (bar) bar.style.width = has ? Math.min(100, worst) + "%" : "0%";
}

/* ---------- render: explorer ---------- */
function renderTree() {
  var ul = $("#tree");
  if (!ul) return;
  var countEl = $("#treeCount");
  if (countEl) countEl.textContent = state.modules.length ? String(visibleModules().length) + "/" + String(state.modules.length) : "0";
  var clr = $("#clearBatchBtn");
  if (clr) clr.disabled = !state.modules.length || state.loading;

  if (!state.modules.length) {
    ul.innerHTML = '<li class="empty-mini" role="presentation" style="padding:16px 10px">Fila vazia.<br>Nenhum módulo ingerido no lote.</li>';
    return;
  }
  var list = visibleModules();
  if (!list.length) {
    ul.innerHTML = '<li class="empty-mini" role="presentation" style="padding:16px 10px">Nenhum módulo com o filtro "' + esc(state.filter.toUpperCase()) + '".</li>';
    return;
  }
  ul.innerHTML = list.map(function(m) {
    var fail = m.status === "FAIL";
    var tag = '<span class="tag ' + (fail ? "tag-fail" : "tag-pass") + '">' + (fail ? "FALHA" : "APROVADO") + '</span>';
    var nodeTag = m.processed_by_node ? '<span class="tag-node" title="Processado por ' + esc(m.processed_by_node) + '">' + esc(m.processed_by_node) + '</span>' : '';
    var repTag = m.cache_hit ? '<span class="tag-cache" title="Inferência recuperada do cache distribuído">CACHE</span>' : (m.replicated ? '<span class="tag-rep" title="Resultado replicado com consistência Read-Your-Writes">REPLICADO</span>' : '');
    return '<li role="option" aria-selected="' + (m.module_id === state.activeId) + '" data-id="' + esc(m.module_id) + '" class="mod' + (m.module_id === state.activeId ? " is-active" : "") + '" tabindex="' + (m.module_id === state.activeId ? "0" : "-1") + '">' +
      '<span class="mod-top"><span class="mod-name" title="' + esc(m.filename || m.module_id) + '">' + esc(m.filename || m.module_id) + '</span>' + tag + '</span>' +
      '<span class="mod-meta"><span>' + esc(m.module_id) + '</span><span>' + (+m.defective_cells_count || 0) + '/' + (+m.total_cells || 0) + ' cél.</span><span>dano ' + pct(m.module_damage_percentage) + '</span>' + nodeTag + repTag + '</span></li>';
  }).join("");

  var act = ul.querySelector('.mod.is-active');
  if (act) act.setAttribute("aria-selected", "true");
}

/* ---------- render: viewport ---------- */
function renderViewport() {
  var m = activeModule();
  var stage = $("#stage");
  var plate = $("#plate");
  if (!stage || !plate) return;

  var vpFile = $("#vpFile");
  if (vpFile) vpFile.textContent = m ? (m.filename || m.module_id) : "--";
  var vpGrid = $("#vpGrid");
  if (vpGrid) vpGrid.textContent = m ? ("GRADE " + gridDims(m).rows + "×" + gridDims(m).cols) : "GRADE --";
  var vpStatus = $("#vpStatus");
  if (vpStatus) vpStatus.innerHTML = m ? (m.status === "FAIL" ? '<span class="tag tag-fail">REPROVADO</span>' : '<span class="tag tag-pass">APROVADO</span>') : "";

  stage.classList.toggle("no-plate", state.loading || !m);
  if (state.loading || !m) {
    plate.hidden = true;
    applyTransform();
    return;
  }
  plate.hidden = false;

  var g = gridDims(m);
  plate.style.setProperty("--cols", g.cols);
  plate.style.setProperty("--rows", g.rows);

  // Determine true aspect ratio:
  // 1. From API metadata (image_width / image_height)
  // 2. Or from loaded natural image dimensions (state.zoom.natW / natH)
  // 3. Or fallback to topological cell ratio (cols / rows)
  var ar;
  if (m.image_width && m.image_height) {
    ar = m.image_width / m.image_height;
  } else if (state.zoom.natW && state.zoom.natH) {
    ar = state.zoom.natW / state.zoom.natH;
  } else {
    ar = g.cols / g.rows;
  }
  plate.style.aspectRatio = String(ar);

  // Build cell lookup by coordinate "r:c"
  var cellMap = {};
  (m.cells || []).forEach(function(c) {
    cellMap[(+c.row) + ":" + (+c.col)] = c;
  });

  var dmap = {};
  defects(m).forEach(function(c) { dmap[(+c.row) + ":" + (+c.col)] = c; });
  state.cellsByIndex = {};

  var html = "";
  var cw = 100 / g.cols, ch = 100 / g.rows;

  // Track column horizontal bounds and row vertical bounds for precise ruler alignment
  var colBounds = [];
  var rowBounds = [];

  for (var cIdx = 0; cIdx < g.cols; cIdx++) {
    var cLeft, cWidth;
    if (m.x_bounds && m.image_width && m.x_bounds.length > cIdx + 1) {
      cLeft = (m.x_bounds[cIdx] / m.image_width) * 100;
      cWidth = ((m.x_bounds[cIdx + 1] - m.x_bounds[cIdx]) / m.image_width) * 100;
    } else {
      var sampleCell = cellMap["0:" + cIdx];
      if (sampleCell && sampleCell.bbox) {
        cLeft = sampleCell.bbox.x_pct;
        cWidth = sampleCell.bbox.width_pct;
      } else {
        cLeft = cIdx * cw;
        cWidth = cw;
      }
    }
    colBounds.push({ left: cLeft, width: cWidth });
  }

  for (var rIdx = 0; rIdx < g.rows; rIdx++) {
    var rTop, rHeight;
    if (m.y_bounds && m.image_height && m.y_bounds.length > rIdx + 1) {
      rTop = (m.y_bounds[rIdx] / m.image_height) * 100;
      rHeight = ((m.y_bounds[rIdx + 1] - m.y_bounds[rIdx]) / m.image_height) * 100;
    } else {
      var sampleRowCell = cellMap[rIdx + ":0"];
      if (sampleRowCell && sampleRowCell.bbox) {
        rTop = sampleRowCell.bbox.y_pct;
        rHeight = sampleRowCell.bbox.height_pct;
      } else {
        rTop = rIdx * ch;
        rHeight = ch;
      }
    }
    rowBounds.push({ top: rTop, height: rHeight });
  }

  // Generate accurately aligned ruler spans
  var colsHtml = colBounds.map(function(cb, i) {
    return '<span style="left:' + cb.left.toFixed(3) + '%;width:' + cb.width.toFixed(3) + '%">' + pad2(i + 1) + '</span>';
  }).join("");

  var rowsHtml = rowBounds.map(function(rb, r) {
    return '<span style="top:' + rb.top.toFixed(3) + '%;height:' + rb.height.toFixed(3) + '%">' + pad2(r + 1) + '</span>';
  }).join("");

  var rc = $("#rulerCols"), rr = $("#rulerRows");
  if (rc) rc.innerHTML = colsHtml;
  if (rr) rr.innerHTML = rowsHtml;

  // Generate cell overlays mapped with bounding box coordinates
  for (var rowIdx = 0; rowIdx < g.rows; rowIdx++) {
    for (var colIdx = 0; colIdx < g.cols; colIdx++) {
      var cellData = cellMap[rowIdx + ":" + colIdx];
      var d = (cellData && cellData.is_defective) ? cellData : dmap[rowIdx + ":" + colIdx];
      var idx = (cellData && cellData.index !== undefined) ? +cellData.index : (rowIdx * g.cols + colIdx);
      var cls = "cell";
      if (d) {
        cls += (d.defect_type === "dead" ? " is-dead" : " is-defect");
        state.cellsByIndex[idx] = d;
      }

      var leftPct, topPct, widthPct, heightPct;
      if (cellData && cellData.bbox) {
        leftPct = cellData.bbox.x_pct;
        topPct = cellData.bbox.y_pct;
        widthPct = cellData.bbox.width_pct;
        heightPct = cellData.bbox.height_pct;
      } else if (colBounds[colIdx] && rowBounds[rowIdx]) {
        leftPct = colBounds[colIdx].left;
        topPct = rowBounds[rowIdx].top;
        widthPct = colBounds[colIdx].width;
        heightPct = rowBounds[rowIdx].height;
      } else {
        leftPct = colIdx * cw;
        topPct = rowIdx * ch;
        widthPct = cw;
        heightPct = ch;
      }

      var style = "left:" + leftPct.toFixed(3) + "%;top:" + topPct.toFixed(3) + "%;width:" + widthPct.toFixed(3) + "%;height:" + heightPct.toFixed(3) + "%";
      var tag = d ? '<span class="cell-tag">C[' + pad2(rowIdx + 1) + ',' + pad2(colIdx + 1) + ']</span>' : "";
      var ti = d ? ("C[" + pad2(rowIdx + 1) + "," + pad2(colIdx + 1) + "] · #" + pad2(idx) + " · " + (DEFECT_LABEL[d.defect_type] || d.defect_type) + " · " + confPct(d.confidence, 1)) : "";
      html += '<div class="' + cls + '" data-r="' + rowIdx + '" data-c="' + colIdx + '" data-i="' + idx + '" style="' + style + '" title="' + esc(ti) + '">' + tag + '</div>';
    }
  }

  var cellsHost = $("#cells");
  if (cellsHost) {
    cellsHost.innerHTML = html;
    var zGrid = $("#zGrid");
    cellsHost.hidden = zGrid && zGrid.getAttribute("aria-pressed") === "false";
  }

  // Handle raster image display (rectified image from backend or original uploaded file)
  var raster = m.filename ? findFile(m.filename) : null;
  var ga = $(".grid-area", plate);
  var rb = $("#rasterBadge");

  if (m.rectified_image && ga) {
    state.zoom.raster = true;
    if (rb) rb.hidden = true;
    if (ga.dataset.url) {
      URL.revokeObjectURL(ga.dataset.url);
      delete ga.dataset.url;
    }
    var rectUrl = getRectifiedObjectUrl(m);
    if (ga.dataset.for !== m.module_id || ga.dataset.rectUrl !== rectUrl) {
      var cssRect = safeCssUrl(rectUrl);
      ga.style.backgroundImage = cssRect ? ("url('" + cssRect + "')") : "none";
      ga.dataset.for = m.module_id;
      ga.dataset.rectUrl = rectUrl;
    }
    if (m.image_width && m.image_height) {
      state.zoom.natW = m.image_width;
      state.zoom.natH = m.image_height;
      plate.style.aspectRatio = String(m.image_width / m.image_height);
    }
  } else if (raster && ga) {
    state.zoom.raster = true;
    if (rb) rb.hidden = true;
    delete ga.dataset.rectUrl;
    if (ga.dataset.for !== m.filename) {
      if (ga.dataset.url) URL.revokeObjectURL(ga.dataset.url);
      ga.dataset.url = URL.createObjectURL(raster);
      ga.dataset.for = m.filename;
      var url = ga.dataset.url;
      var img = new Image();
      img.onload = function() {
        if (ga.dataset.url !== url) return;
        state.zoom.natW = img.naturalWidth;
        state.zoom.natH = img.naturalHeight;
        plate.style.aspectRatio = String(img.naturalWidth / img.naturalHeight);
        fitPlate();
        updateZoomChip();
      };
      img.src = url;
    }
    var cssBlob = safeCssUrl(ga.dataset.url);
    ga.style.backgroundImage = cssBlob ? ("url('" + cssBlob + "')") : "none";
  } else if ((m.image_url || m.presigned_url) && ga) {
    state.zoom.raster = true;
    if (rb) rb.hidden = true;
    delete ga.dataset.rectUrl;
    if (ga.dataset.url) {
      URL.revokeObjectURL(ga.dataset.url);
      delete ga.dataset.url;
    }
    var remoteUrl = m.image_url || m.presigned_url;
    var cssRemote = safeCssUrl(remoteUrl);
    ga.style.backgroundImage = cssRemote ? ("url('" + cssRemote + "')") : "none";
    ga.dataset.for = m.module_id;
    if (m.image_width && m.image_height) {
      state.zoom.natW = m.image_width;
      state.zoom.natH = m.image_height;
      plate.style.aspectRatio = String(m.image_width / m.image_height);
    }
  } else if (ga) {
    state.zoom.raster = false;
    if (rb) rb.hidden = false;
    delete ga.dataset.rectUrl;
    if (ga.dataset.url) {
      URL.revokeObjectURL(ga.dataset.url);
      delete ga.dataset.url;
    }
    delete ga.dataset.for;
    ga.style.backgroundImage = "none";
    state.zoom.natW = 0;
    state.zoom.natH = 0;
    if (!(m.image_width && m.image_height)) {
      plate.style.aspectRatio = String(g.cols / g.rows);
    }
  }

  applyCellSelection();
  fitPlate();
  applyTransform();
  updateZoomChip();
}

function findFile(name) {
  if (!name) return null;
  var base = String(name).toLowerCase();
  for (var i = 0; i < state.files.length; i++) {
    var fn = state.files[i].name.toLowerCase();
    if (fn === base || fn.endsWith("/" + base) || fn.endsWith("\\" + base)) return state.files[i];
  }
  return null;
}

function fitPlate() {
  var plate = $("#plate"), stage = $("#stage");
  if (!plate || !stage || plate.hidden) return;
  var colHead = 14, rowHead = 18, pad = 30;
  var availW = Math.max(140, stage.clientWidth - pad * 2) - rowHead;
  var availH = Math.max(100, stage.clientHeight - pad * 2) - colHead;
  var ar = parseFloat(plate.style.aspectRatio) || 1.6;
  var w = availW, h = availW / ar;
  if (h > availH) { h = availH; w = availH * ar; }
  plate.style.width = Math.round(w + rowHead) + "px";
  plate.style.height = Math.round(h + colHead) + "px";
  state.zoom.fitScale = state.zoom.natW ? w / state.zoom.natW : 1;
}

function applyTransform() {
  var plate = $("#plate");
  if (!plate) return;
  var z = state.zoom;
  plate.style.transform = "translate(calc(-50% + " + z.tx + "px), calc(-50% + " + z.ty + "px)) scale(" + z.scale + ")";
  plate.classList.toggle("compact", z.scale < 0.62);
}

function updateZoomChip() {
  var z = state.zoom;
  var pctv = z.raster ? (z.scale / (z.fitScale || 1)) * 100 : z.scale * 100;
  var zv = $("#zoomVal");
  if (zv) zv.textContent = Math.round(pctv) + "%";
}

function setScale(scale) {
  state.zoom.scale = Math.max(0.25, Math.min(8, scale));
  applyTransform();
  updateZoomChip();
}

function zoomFit() {
  state.zoom.scale = 1;
  state.zoom.tx = 0;
  state.zoom.ty = 0;
  applyTransform();
  updateZoomChip();
}

function zoom11() {
  state.zoom.scale = state.zoom.fitScale ? 1 / Math.max(state.zoom.fitScale, 0.001) : 1;
  state.zoom.tx = 0;
  state.zoom.ty = 0;
  applyTransform();
  updateZoomChip();
}

function renderViewportState() {
  var host = $("#vpState");
  if (!host) return;
  var m = activeModule();
  if (state.loading) {
    host.innerHTML = loadingMarkup();
    var cb = $("#cancelBtn");
    if (cb && typeof cancel === "function") cb.addEventListener("click", cancel);
    return;
  }
  if (!m) {
    host.innerHTML = '<div class="statebox">' +
      '<svg class="ico" width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="square" aria-hidden="true"><path d="M3 4h18v16H3zM3 9h18M9 9v11"/></svg>' +
      '<h2>Nenhuma captura carregada</h2>' +
      '<p>Ingira capturas de eletroluminescência (.png, .jpg, .tif) para o endpoint <span class="mono">' + API_ENDPOINT + '</span>. A grade de células, a matriz de coordenadas e o payload bruto só são renderizados a partir da resposta real da API, sem simulação no cliente.</p>' +
      '<div class="acts"><button class="btn" type="button" id="emptyIngest">Ingerir lote de capturas</button><button class="linkbtn" type="button" id="emptySample">carregar payload de exemplo (.json)</button></div>' +
      '<div class="hint">POST multipart/form-data · múltipla seleção · timeout 60 s</div>' +
      '</div>';
    var ei = $("#emptyIngest");
    if (ei) ei.addEventListener("click", function() { $("#fileInput").click(); });
    var es = $("#emptySample");
    if (es) es.addEventListener("click", loadSample);
    return;
  }
  host.innerHTML = "";
}

function loadingMarkup() {
  return '<div class="statebox">' +
    '<svg class="ico" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="square" aria-hidden="true"><path d="M4 12h16M4 6h16M4 18h10"/></svg>' +
    '<h2 id="loadTitle">Analisando lote pela API</h2>' +
    '<p id="loadSub">Enviando ' + state.pendingFiles.length + ' arquivo(s) para <span class="mono">' + API_ENDPOINT + '</span>.</p>' +
    '<div class="progwrap"><div class="prog" id="prog"><i id="progFill"></i></div>' +
    '<div class="progmeta"><span id="progPhase">UPLINK</span><span id="progPct">0%</span><span id="progTime">0,0 s</span></div></div>' +
    '<div class="acts"><button class="btn" type="button" id="cancelBtn">Cancelar</button></div>' +
    '<div class="hint" id="slowNote" hidden>a análise está demorando mais que o esperado: o serviço ainda não respondeu</div>' +
    '</div>';
}

/* ---------- render: error ---------- */
function errorMarkup(err) {
  var retriable = err.retriable !== false;
  var acts = "";
  if (retriable && state.retries < 3) {
    acts += '<button class="btn" type="button" id="retryBtn">Tentar novamente</button>';
  } else if (retriable) {
    acts += '<button class="btn" type="button" id="copyErrBtn">Copiar ID do erro</button>';
  }
  acts += '<button class="btn" type="button" id="pickBtn">Selecionar outros arquivos</button>';
  return '<div class="statebox"><div class="alert" role="alert">' +
    '<svg class="ico" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="square" aria-hidden="true"><path d="M12 8v5m0 3h.01M10.3 4.3 2.6 18a1 1 0 0 0 .9 1.5h17a1 1 0 0 0 .9-1.5L13.7 4.3a1 1 0 0 0-1.7 0Z"/></svg>' +
    '<div><h3>' + esc(err.title) + '</h3><p>' + esc(err.detail) + '</p>' +
    '<div class="acts">' + acts + '</div>' +
    (state.retries >= 3 ? '<div class="err-id">tentativas esgotadas · ' + esc(state.retries) + '/3 · acione o suporte com o ID ' + esc(state.errorId || "--") + '</div>' : '') +
    '<div class="err-id">última tentativa ' + esc(state.lastAttempt || "--") + ' · ID ' + esc(state.errorId || "--") + ' · ' + state.pendingFiles.length + ' arquivo(s) preservados em memória</div>' +
    '</div></div></div>';
}

function renderErrorState(err) {
  var vps = $("#vpState");
  if (vps) vps.innerHTML = errorMarkup(err);
  var plate = $("#plate");
  if (plate) plate.hidden = true;
  var stage = $("#stage");
  if (stage) stage.classList.add("no-plate");

  var rb = $("#retryBtn");
  if (rb) rb.addEventListener("click", retry);
  var pb = $("#pickBtn");
  if (pb) pb.addEventListener("click", function() { $("#fileInput").click(); });
  var cb = $("#copyErrBtn");
  if (cb) cb.addEventListener("click", function() {
    copyText(state.errorId || "");
    log("ok", "ID do erro copiado: " + (state.errorId || "--"));
  });

  if (state.backoffTimer) { clearInterval(state.backoffTimer); state.backoffTimer = null; }
  if (rb && state.retries >= 1) {
    var wait = Math.min(8, Math.pow(2, state.retries));
    rb.disabled = true;
    var left = wait;
    rb.textContent = "Tentar novamente em " + left + "s";
    log("info", "Recuo exponencial antes da próxima tentativa: " + wait + " s");
    state.backoffTimer = setInterval(function() {
      left -= 1;
      if (left <= 0) {
        clearInterval(state.backoffTimer);
        state.backoffTimer = null;
        rb.disabled = false;
        rb.textContent = "Tentar novamente";
      } else {
        rb.textContent = "Tentar novamente em " + left + "s";
      }
    }, 1000);
  }
  setStatusBar("erro");
}

/* ---------- render: inspector ---------- */
function renderInspector() {
  var m = activeModule();
  var insId = $("#insId");
  if (insId) insId.textContent = m ? (m.module_id) : "Nenhum módulo selecionado";

  var sev = m ? severity(m) : null;
  var insStatus = $("#insStatus");
  if (insStatus) {
    insStatus.innerHTML = m ? ((m.status === "FAIL" ? '<span class="tag tag-fail">REPROVADO</span>' : '<span class="tag tag-pass">APROVADO</span>') + ' <span class="tag tag-open">' + sev.label + '</span>') : "";
  }

  var dmg = $("#insDamage");
  if (dmg) {
    if (m) {
      dmg.textContent = pct(m.module_damage_percentage);
      dmg.className = "damage" + (isFinite(+m.module_damage_percentage) && +m.module_damage_percentage < 5 ? " ok" : "");
    } else {
      dmg.textContent = "--";
      dmg.className = "damage";
    }
  }

  var g = m ? gridDims(m) : null;
  var insTally = $("#insTally");
  if (insTally) insTally.innerHTML = m ? (int(+m.defective_cells_count || 0) + '<small> / ' + int(+m.total_cells || 0) + '</small>') : "--";
  var insGrid = $("#insGrid");
  if (insGrid) insGrid.textContent = m ? ("grade " + g.rows + "×" + g.cols + " · " + int(g.rows * g.cols) + " células") : "grade --";

  var dl = m ? defects(m) : [];
  var byType = {};
  dl.forEach(function(c) { byType[c.defect_type] = (byType[c.defect_type] || 0) + 1; });
  var dom = null, dc = -1;
  Object.keys(byType).forEach(function(k) {
    if (byType[k] > dc) { dc = byType[k]; dom = k; }
  });
  var insDom = $("#insDominant");
  if (insDom) insDom.textContent = dom ? (DEFECT_LABEL[dom] || dom) : (m ? "NENHUM" : "--");

  var confPool = dl.length ? dl : (m && Array.isArray(m.cells) ? m.cells : []);
  var confs = confPool.map(function(c) {
    var v = +c.confidence || 0;
    return (v > 0 && v <= 1.0) ? (v * 100.0) : v;
  });
  var insConf = $("#insConf");
  if (insConf) insConf.textContent = confs.length ? pct(confs.reduce(function(a, b) { return a + b; }, 0) / confs.length, 1) : "--";

  var insNode = $("#insNode");
  if (insNode) {
    if (m) {
      var nName = m.processed_by_node;
      if (nName) {
        var isL = state.cluster && state.cluster.leader_id && (nName.indexOf(state.cluster.leader_id) >= 0 || nName === state.cluster.leader_id);
        insNode.innerHTML = '<span class="mono">' + esc(nName) + '</span>' + (isL ? ' <span class="tag-leader" style="font-size:8.5px">LÍDER</span>' : ' <span class="tag-replica" style="font-size:8.5px">RÉPLICA</span>');
      } else {
        insNode.innerHTML = '<span class="mono" style="color:var(--muted2)">--</span>';
      }
    } else {
      insNode.textContent = "--";
    }
  }

  var insRep = $("#insRep");
  if (insRep) {
    if (m) {
      var rHtml = m.cache_hit ? '<span class="tag-cache">CACHE HIT</span>' : (m.replicated ? '<span class="tag-rep">REPLICADO (RYW)</span>' : '<span class="tag-replica">SÍNCRONO</span>');
      if (m.model_sha256) {
        rHtml += ' <span class="mono" style="font-size:9.5px;color:var(--muted2)" title="SHA-256 do best.pt: ' + esc(m.model_sha256) + '">[' + esc(String(m.model_sha256).slice(0, 6)) + '…]</span>';
      }
      insRep.innerHTML = rHtml;
    } else {
      insRep.textContent = "--";
    }
  }

  var countSpan = $("#cellPanelCount");
  if (countSpan) countSpan.textContent = dl.length ? (dl.length + " anomalias") : "0";

  var body = $("#cellBody");
  if (body) {
    if (!m) {
      body.innerHTML = '<tr><td colspan="5" class="empty-mini">Selecione um módulo no explorador para ver a matriz de coordenadas.</td></tr>';
    } else if (!dl.length) {
      body.innerHTML = '<tr><td colspan="5" class="empty-mini">Nenhuma célula defeituosa detectada neste módulo.<br>' + int(+m.total_cells || 0) + ' células aprovadas na inspeção.</td></tr>';
    } else {
      body.innerHTML = dl.slice().sort(function(a, b) { return (+a.index || 0) - (+b.index || 0); }).map(function(c) {
        var r = +c.row || 0, cc = +c.col || 0;
        return '<tr tabindex="0" data-i="' + esc(c.index) + '" data-r="' + r + '" data-c="' + cc + '">' +
          '<td>#' + pad2(+c.index || 0) + '</td><td>' + pad2(r + 1) + '</td><td>' + pad2(cc + 1) + '</td>' +
          '<td class="c-status">' + esc(DEFECT_LABEL[c.defect_type] || String(c.defect_type || "--").toUpperCase()) + '</td>' +
          '<td class="c-conf">' + confPct(c.confidence, 1) + '</td></tr>';
      }).join("");
    }
  }
  drawSpark();
}

/* ---------- render: dock ---------- */
function sanitizeModuleForJsonDisplay(m) {
  if (!m || typeof m !== "object") return m;
  var copy = Object.assign({}, m);
  if (typeof copy.rectified_image === "string" && copy.rectified_image.length > 256) {
    var kb = (copy.rectified_image.length / 1024).toFixed(1);
    var prefix = copy.rectified_image.slice(0, 32);
    copy.rectified_image = prefix + "... [" + kb + " KB base64 omitido na visualização]";
  }
  return copy;
}

function renderJson() {
  var dp = $("#dockPayload");
  if (dp && dp.hidden) return;
  var m = activeModule();
  var out = m ? JSON.stringify(sanitizeModuleForJsonDisplay(m), null, 2) : "{ }";
  var jsonEl = $("#jsonOut");
  if (jsonEl) jsonEl.innerHTML = highlightJson(out);
}

function highlightJson(text) {
  var raw = String(text);
  var re = /("(?:\\u[\da-fA-F]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(?:true|false)\b|\bnull\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g;
  var out = "";
  var lastIdx = 0;
  var m;
  while ((m = re.exec(raw)) !== null) {
    if (m.index > lastIdx) out += esc(raw.slice(lastIdx, m.index));
    var match = m[0];
    var cls = "j-num";
    if (match.charAt(0) === '"') cls = /:\s*$/.test(match) ? "j-key" : "j-str";
    else if (match === "true" || match === "false") cls = "j-bool";
    else if (match === "null") cls = "j-null";
    out += '<span class="' + cls + '">' + esc(match) + '</span>';
    lastIdx = re.lastIndex;
  }
  if (lastIdx < raw.length) out += esc(raw.slice(lastIdx));
  return out;
}

function setDockTab(name) {
  $$(".dock-tabs button").forEach(function(b) {
    var on = b.dataset.tab === name;
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  var dp = $("#dockPayload"), dd = $("#dockDist"), dl = $("#dockLog"), dt = $("#dockTopology"), dobs = $("#dockObs"), dal = $("#dockAl"), dh = $("#dockHistory"), cb = $("#copyBtn");
  if (dp) dp.hidden = name !== "payload";
  if (dd) dd.hidden = name !== "dist";
  if (dl) dl.hidden = name !== "log";
  if (dt) dt.hidden = name !== "topology";
  if (dobs) dobs.hidden = name !== "obs";
  if (dal) dal.hidden = name !== "al";
  if (dh) dh.hidden = name !== "history";
  if (cb) cb.style.visibility = name === "payload" ? "visible" : "hidden";

  try { if (history.replaceState) history.replaceState(null, "", "#" + name); } catch (e) {}
  if (name === "payload") {
    renderJson();
  } else if (name === "dist") {
    if (!state.distAnimated) {
      state.distValues = distData();
      if (state.distValues.length) animateDist(); else drawDist(1);
      state.distAnimated = true;
    } else {
      drawDist(1);
    }
  } else if (name === "topology") {
    renderTopology();
  } else if (name === "obs") {
    if (typeof fetchObservabilityData === "function") fetchObservabilityData();
    if (typeof renderObservability === "function") renderObservability();
  } else if (name === "al") {
    if (typeof fetchActiveLearningQueue === "function") fetchActiveLearningQueue();
    if (typeof renderActiveLearning === "function") renderActiveLearning();
  } else if (name === "history") {
    renderHistory();
  }
}

/* ---------- render: observability & monitoring ---------- */
function renderObservability() {
  var obs = state.obs || { health: null, metrics: null, logs: [] };
  var subHost = $("#obsSubsystems");
  var metHost = $("#obsMetricsRow");
  var logBody = $("#obsLogsBody");

  var h = obs.health || {};
  if (subHost) {
    var gwStatus = (h.gateway && h.gateway.status) || "--";
    var rInfo = h.redis || {};
    var rStatus = rInfo.status || (rInfo.connected === true ? "UP" : (rInfo.connected === false ? "FALLBACK" : "--"));
    var rLat = rInfo.latency_ms !== null && rInfo.latency_ms !== undefined ? (rInfo.latency_ms + " ms") : "fallback";
    var workers = Array.isArray(h.workers) ? h.workers : ((h.workers && Array.isArray(h.workers.nodes)) ? h.workers.nodes : []);
    var workerCount = (h.workers && typeof h.workers.count === "number") ? h.workers.count : workers.length;
    var s3On = h.storage_s3 && h.storage_s3.enabled ? "S3 ATIVO" : "FALLBACK";
    var sqsOn = h.sqs_queue && h.sqs_queue.enabled ? "SQS ATIVO" : "FILA LOCAL";
    subHost.innerHTML =
      '<div class="obs-card"><span class="topo-card-title">Gateway</span><strong class="tag tag-pass">' + esc(gwStatus) + '</strong></div>' +
      '<div class="obs-card"><span class="topo-card-title">Redis</span><span><strong>' + esc(rStatus) + '</strong> · ' + esc(rLat) + '</span></div>' +
      '<div class="obs-card"><span class="topo-card-title">Workers</span><span><strong>' + workerCount + '</strong> ativo(s)</span></div>' +
      '<div class="obs-card"><span class="topo-card-title">Storage S3</span><span>' + esc(s3On) + '</span></div>' +
      '<div class="obs-card"><span class="topo-card-title">Fila / SQS</span><span>' + esc(sqsOn) + '</span></div>';
  }

  var m = obs.metrics || {};
  if (metHost) {
    var inf = m.inference_latency_ms || {};
    var st = inf.stages_avg_ms || {};
    var q = m.queues || {};
    var mods = m.modules || {};
    var hitRate = mods.cache_hit_rate !== undefined ? pct(mods.cache_hit_rate * 100, 1) : "--";
    metHost.innerHTML =
      '<div class="obs-card"><span class="topo-card-title">Latência Inferência (Avg / P95)</span><strong>' + esc(inf.avg_ms || 0) + ' / ' + esc(inf.p95_ms || 0) + ' ms</strong><span class="topo-card-sub">' + esc(inf.avg_per_cell_ms || 0) + ' ms/cél.</span></div>' +
      '<div class="obs-card"><span class="topo-card-title">Estágios CV (H / G / Y)</span><span>' + esc(st.homography_ms || 0) + ' / ' + esc(st.grid_segmentation_ms || 0) + ' / ' + esc(st.yolo_inference_ms || 0) + ' ms</span></div>' +
      '<div class="obs-card"><span class="topo-card-title">Filas (Pend / Voo / DLQ)</span><span><strong>' + (+q.pending || 0) + '</strong> / ' + (+q.inflight || 0) + ' / ' + (+q.dlq || 0) + '</span></div>' +
      '<div class="obs-card"><span class="topo-card-title">Cache Hits</span><strong>' + (+mods.cache_hits || 0) + ' (' + esc(hitRate) + ')</strong><span class="topo-card-sub">módulos: ' + (+mods.processed_total || 0) + '</span></div>';
  }

  if (logBody) {
    var logs = Array.isArray(obs.logs) ? obs.logs : [];
    if (obs.logsError) {
      logBody.innerHTML = '<tr><td colspan="6" class="empty-mini">' + esc(obs.logsError) + '</td></tr>';
    } else if (!logs.length) {
      logBody.innerHTML = '<tr><td colspan="6" class="empty-mini">Nenhum log estruturado encontrado para o filtro atual.</td></tr>';
    } else {
      logBody.innerHTML = logs.map(function(entry) {
        var lvl = String(entry.level || "INFO").toUpperCase();
        var tagCls = lvl === "ERROR" ? "tag-fail" : (lvl === "WARN" ? "tag-leader" : "tag-pass");
        var lat = (entry.latency_ms !== null && entry.latency_ms !== undefined) ? (entry.latency_ms + " ms") : "--";
        return '<tr>' +
          '<td>' + esc(formatHistoryTimestamp(entry.timestamp)) + '</td>' +
          '<td><span class="tag ' + tagCls + '">' + esc(lvl) + '</span></td>' +
          '<td>' + esc(entry.service || "--") + '</td>' +
          '<td>' + esc(entry.correlation_id || "--") + '</td>' +
          '<td>' + esc(lat) + '</td>' +
          '<td class="obs-msg"><strong>' + esc(entry.event || "") + '</strong> ' + esc(entry.message || "") + '</td>' +
        '</tr>';
      }).join("");
    }
  }
}

/* ---------- render: active learning (human-in-the-loop) ---------- */
function renderActiveLearning() {
  var al = state.al || { items: [], pendingCount: 0, reviewedCount: 0, totalSamples: 0, grayZone: { min_conf: 0.5, max_conf: 0.75 }, statusFilter: "pending" };
  var grid = $("#alGrid");
  var tabBadge = $("#alTabCount");
  var statsBadge = $("#alStatsBadge");
  var statusLabel = $("#alStatusLabel");

  if (tabBadge) tabBadge.textContent = String(al.pendingCount || 0);
  if (statusLabel && al.grayZone) {
    var minP = Math.round((al.grayZone.min_conf || 0.5) * 100);
    var maxP = Math.round((al.grayZone.max_conf || 0.75) * 100);
    statusLabel.textContent = "Active Learning · Zona Cinzenta (" + minP + "%–" + maxP + "%)";
  }
  if (statsBadge) {
    statsBadge.textContent = "Pendentes: " + int(al.pendingCount || 0) + " · Revisadas: " + int(al.reviewedCount || 0) + " · Total: " + int(al.totalSamples || 0);
  }

  if (!grid) return;

  if (al.error === "AUTH_REQUIRED" || !state.auth || !state.auth.authenticated) {
    grid.innerHTML = '<div class="empty-mini history-empty">' +
      'A fila de curadoria Active Learning é protegida por <strong>RBAC</strong> (roles <span class="mono">engineer</span>, <span class="mono">auditor</span> ou <span class="mono">admin</span>).<br>' +
      'Faça login com uma conta autorizada para inspecionar e rotular células incertas.' +
      '<div style="margin-top:8px"><button type="button" class="btn btn-primary" id="alLoginBtn">Entrar para Curadoria</button></div>' +
      '</div>';
    var loginBtn = $("#alLoginBtn");
    if (loginBtn) loginBtn.addEventListener("click", function() { openAuthModal("login"); });
    return;
  }

  if (al.error === "RBAC_FORBIDDEN") {
    grid.innerHTML = '<div class="empty-mini history-empty" style="color:var(--defect-ink)">' +
      'Acesso negado (HTTP 403 RBAC): seu perfil atual não possui permissão para curadoria de Active Learning (requer <span class="mono">engineer</span>, <span class="mono">auditor</span> ou <span class="mono">admin</span>).' +
      '</div>';
    return;
  }

  if (al.loading && !(al.items && al.items.length)) {
    grid.innerHTML = '<div class="empty-mini history-empty">Carregando recortes incertos da fila Active Learning...</div>';
    return;
  }

  if (al.error) {
    grid.innerHTML = '<div class="empty-mini history-empty" style="color:var(--defect-ink)">Falha ao consultar fila Active Learning: ' + esc(al.error) + '</div>';
    return;
  }

  var items = Array.isArray(al.items) ? al.items : [];
  if (!items.length) {
    grid.innerHTML = '<div class="empty-mini history-empty">' +
      'Nenhuma célula encontrada para o filtro atual (<span class="mono">' + esc((al.statusFilter || "pending").toUpperCase()) + '</span>).<br>' +
      'Envie painéis EL para capturar automaticamente células com probabilidade bruta entre 50% e 75%.' +
      '</div>';
    return;
  }

  grid.innerHTML = items.map(function(it) {
    var sid = String(it.sample_id || "");
    var rawProb = (it.prob_defeituosa != null) ? it.prob_defeituosa : it.raw_prob_defeituosa;
    var prob = confPct(rawProb, 1);
    var pred = String(it.predicted_label || "--").toUpperCase();
    var rStatus = String(it.review_status || "pending").toLowerCase();
    var hLabel = it.human_label ? String(it.human_label).toUpperCase() : null;
    var isBusy = al.reviewingId === sid;
    var thumbHtml = it.thumb_data_uri
      ? '<button type="button" class="al-thumb-btn" data-al-zoom="' + esc(sid) + '" aria-label="Ampliar imagem da célula ' + esc(sid) + '" title="Clique para abrir e dar zoom"><img class="al-thumb" src="' + esc(it.thumb_data_uri) + '" alt="Crop célula ' + esc(sid) + '" /></button>'
      : '<div class="al-thumb al-thumb-empty mono">SEM IMG</div>';

    var statusTag = rStatus === "pending"
      ? '<span class="tag tag-leader">PENDENTE</span>'
      : '<span class="tag ' + (hLabel === "BOA" ? "tag-pass" : "tag-fail") + '">REVISADA: ' + esc(hLabel || "OK") + '</span>';

    return '<article class="al-card' + (rStatus !== "pending" ? " is-reviewed" : "") + '" role="listitem" data-sample-id="' + esc(sid) + '">' +
      '<div class="al-thumb-wrap">' + thumbHtml + '</div>' +
      '<div class="al-body">' +
        '<div class="al-head"><strong class="mono">' + esc(it.module_id || "--") + ' · R' + pad2((+it.row || 0) + 1) + 'C' + pad2((+it.col || 0) + 1) + '</strong>' + statusTag + '</div>' +
        '<div class="mono al-meta"><span>P(def): <strong>' + esc(prob) + '</strong></span><span>IA: ' + esc(pred) + '</span><span>' + esc(it.filename || "--") + '</span></div>' +
        '<div class="al-actions">' +
          '<button type="button" class="btn al-btn-good" data-al-review="boa" data-sample-id="' + esc(sid) + '"' + (isBusy ? " disabled" : "") + '>✓ Boa</button>' +
          '<button type="button" class="btn al-btn-bad" data-al-review="defeituosa" data-sample-id="' + esc(sid) + '"' + (isBusy ? " disabled" : "") + '>✕ Defeituosa</button>' +
        '</div>' +
      '</div>' +
    '</article>';
  }).join("");

  if (typeof syncAlZoomModalWithList === "function") syncAlZoomModalWithList();
}

/* ---------- active learning zoom modal ---------- */
var _alZoomState = {
  open: false,
  sampleId: null,
  scale: 1,
  tx: 0,
  ty: 0,
  pixelated: true
};

function applyAlZoomTransform() {
  var img = $("#alZoomImg");
  var pctEl = $("#alZoomPct");
  if (img) {
    img.style.transform = "translate3d(" + _alZoomState.tx.toFixed(1) + "px, " + _alZoomState.ty.toFixed(1) + "px, 0) scale(" + _alZoomState.scale.toFixed(3) + ")";
    img.classList.toggle("is-pixelated", !!_alZoomState.pixelated);
  }
  if (pctEl) pctEl.textContent = Math.round(_alZoomState.scale * 100) + "%";
  var pixBtn = $("#alZoomPixel");
  if (pixBtn) pixBtn.setAttribute("aria-pressed", _alZoomState.pixelated ? "true" : "false");
}

function setAlZoomScale(nextScale, resetPan) {
  _alZoomState.scale = Math.max(1, Math.min(8, Number(nextScale) || 1));
  if (resetPan || _alZoomState.scale <= 1.001) {
    _alZoomState.tx = 0;
    _alZoomState.ty = 0;
  }
  applyAlZoomTransform();
}

function _getAlZoomItems() {
  return (state.al && Array.isArray(state.al.items))
    ? state.al.items.filter(function(it) { return !!(it && it.thumb_data_uri); })
    : [];
}

function openAlZoomModal(sampleId) {
  var backdrop = $("#alZoomBackdrop");
  if (!backdrop) return;
  var items = _getAlZoomItems();
  var idx = -1;
  for (var i = 0; i < items.length; i++) {
    if (String(items[i].sample_id || "") === String(sampleId || "")) {
      idx = i;
      break;
    }
  }
  if (idx < 0) return;
  var it = items[idx];
  _alZoomState.open = true;
  _alZoomState.sampleId = String(it.sample_id || "");
  _alZoomState.scale = 1;
  _alZoomState.tx = 0;
  _alZoomState.ty = 0;

  var titleEl = $("#alZoomTitle");
  var metaEl = $("#alZoomMeta");
  var imgEl = $("#alZoomImg");
  var posEl = $("#alZoomPos");
  var prevBtn = $("#alZoomPrev");
  var nextBtn = $("#alZoomNext");
  var goodBtn = $("#alZoomGood");
  var badBtn = $("#alZoomBad");

  var rawProb = (it.prob_defeituosa != null) ? it.prob_defeituosa : it.raw_prob_defeituosa;
  var prob = confPct(rawProb, 1);
  var pred = String(it.predicted_label || "--").toUpperCase();
  var rStatus = String(it.review_status || "pending").toLowerCase();
  var hLabel = it.human_label ? String(it.human_label).toUpperCase() : null;
  var isBusy = !!(state.al && state.al.reviewingId === _alZoomState.sampleId);

  if (titleEl) {
    titleEl.textContent = (it.module_id || "--") + " · R" + pad2((+it.row || 0) + 1) + "C" + pad2((+it.col || 0) + 1);
  }
  if (metaEl) {
    metaEl.textContent = "P(def): " + prob + " · IA: " + pred +
      (rStatus !== "pending" ? (" · Revisada: " + (hLabel || "OK")) : " · Pendente") +
      " · " + (it.filename || "--");
  }
  if (imgEl) {
    imgEl.src = it.thumb_data_uri;
    imgEl.alt = "Recorte ampliado da célula " + _alZoomState.sampleId;
  }
  if (posEl) posEl.textContent = (idx + 1) + "/" + items.length;
  if (prevBtn) prevBtn.disabled = items.length <= 1;
  if (nextBtn) nextBtn.disabled = items.length <= 1;
  if (goodBtn) goodBtn.disabled = isBusy;
  if (badBtn) badBtn.disabled = isBusy;

  backdrop.hidden = false;
  applyAlZoomTransform();
}

function closeAlZoomModal() {
  var backdrop = $("#alZoomBackdrop");
  if (backdrop) backdrop.hidden = true;
  _alZoomState.open = false;
  _alZoomState.sampleId = null;
}

function stepAlZoomSample(delta) {
  if (!_alZoomState.open) return;
  var items = _getAlZoomItems();
  if (!items.length) {
    closeAlZoomModal();
    return;
  }
  var idx = 0;
  for (var i = 0; i < items.length; i++) {
    if (String(items[i].sample_id || "") === _alZoomState.sampleId) {
      idx = i;
      break;
    }
  }
  var nextIdx = (idx + delta + items.length) % items.length;
  openAlZoomModal(items[nextIdx].sample_id);
}

function syncAlZoomModalWithList() {
  if (!_alZoomState.open) return;
  var items = _getAlZoomItems();
  if (!items.length) {
    closeAlZoomModal();
    return;
  }
  for (var i = 0; i < items.length; i++) {
    if (String(items[i].sample_id || "") === _alZoomState.sampleId) {
      openAlZoomModal(_alZoomState.sampleId);
      return;
    }
  }
  // Current sample left the filtered list (e.g. pending -> reviewed); advance to first remaining item
  openAlZoomModal(items[0].sample_id);
}

/* ---------- render: cluster topology ---------- */
function renderTopology() {
  var c = state.cluster;
  var lId = $("#topoLeaderId");
  var lTerm = $("#topoLeaderTerm");
  var lBadge = $("#topoLeaderBadge");
  var sName = $("#topoServiceName");
  var dDomain = $("#topoDnsDomain");
  var cModel = $("#topoConsistency");
  var rSync = $("#topoReplicaSync");
  var rCount = $("#topoReplicationCount");
  var mInteg = $("#topoModelIntegrity");
  var nBody = $("#topoNodesBody");
  var aLocks = $("#topoActiveLocks");
  var cTime = $("#topoClusterTime");

  if (!c) {
    if (lId) lId.textContent = "STANDALONE / LOCAL";
    if (lTerm) lTerm.textContent = "Aguardando telemetria do cluster";
    if (nBody) {
      nBody.innerHTML = '<tr>' +
        '<td><strong>worker-1</strong></td>' +
        '<td class="mono">worker-1.luminapv.local</td>' +
        '<td><span class="tag-leader">LÍDER</span></td>' +
        '<td><span class="tag tag-pass">ONLINE</span></td>' +
        '<td class="mono" style="color:var(--muted2)">http://localhost:8001</td>' +
        '<td><span class="mono">best.pt (local)</span></td>' +
        '<td class="mono">ativo</td>' +
        '</tr>';
    }
    return;
  }

  var leaderId = c.leader_id || "worker-1";
  var term = c.term || 1;
  if (lId) lId.textContent = leaderId;
  if (lTerm) lTerm.textContent = "Termo #" + term + " · Concessão Ativa (Redis Lease)";
  if (lBadge) lBadge.textContent = "LEADER";

  var naming = c.naming_scheme || {};
  if (sName) sName.textContent = naming.service_name || "service://luminapv-vision-worker";
  if (dDomain) dDomain.textContent = "Domínio ." + (naming.dns_domain || "luminapv.local") + " · Catálogo Dinâmico";

  var repStats = c.replication_stats || {};
  if (cModel) cModel.textContent = (repStats.consistency_model || c.consistency_model || "Read-Your-Writes").toUpperCase();
  if (rSync) rSync.textContent = "Sincronização Réplicas: " + (repStats.secondary_replica_sync || "Eventual");
  if (rCount) rCount.textContent = int(repStats.total_replicated_modules !== undefined ? repStats.total_replicated_modules : 0);
  if (mInteg) {
    var consistent = repStats.model_consistent !== false;
    mInteg.innerHTML = consistent ? '<span style="color:var(--pass)">Pesos IA: Íntegros (SHA-256)</span>' : '<span style="color:var(--defect-ink)">Divergência de Pesos IA</span>';
  }

  var nodes = Array.isArray(c.nodes) ? c.nodes : [];
  if (nBody) {
    if (!nodes.length) {
      nBody.innerHTML = '<tr><td colspan="7" class="empty-mini">Nenhum nó registrado no catálogo no momento.</td></tr>';
    } else {
      nBody.innerHTML = nodes.map(function(n) {
        var isLeader = n.role === "LEADER" || n.node_id === leaderId;
        var isOnline = (n.status || "ONLINE").toUpperCase() === "ONLINE";
        var roleBadge = isLeader ? '<span class="tag-leader">LÍDER</span>' : '<span class="tag-replica">RÉPLICA</span>';
        var statusBadge = isOnline ? '<span class="tag tag-pass">ONLINE</span>' : '<span class="tag tag-fail">OFFLINE</span>';
        var shaShort = n.model_sha256 ? ('<span title="' + esc(n.model_sha256) + '" class="mono">' + esc(n.model_sha256.slice(0, 10)) + '…</span>') : '<span class="mono" style="color:var(--muted2)">--</span>';
        var lastSeen = "ativo agora";
        if (n.last_seen) {
          var d = isNaN(n.last_seen) ? new Date(n.last_seen) : new Date(Number(n.last_seen) * 1000);
          lastSeen = !isNaN(d.getTime()) ? d.toLocaleTimeString("pt-BR") : "ativo agora";
        }
        return '<tr>' +
          '<td><strong>' + esc(n.node_id || "--") + '</strong></td>' +
          '<td class="mono">' + esc(n.dns_name || (n.node_id + ".luminapv.local")) + '</td>' +
          '<td>' + roleBadge + '</td>' +
          '<td>' + statusBadge + '</td>' +
          '<td class="mono" style="color:var(--muted2)">' + esc(n.endpoint || "--") + '</td>' +
          '<td>' + shaShort + '</td>' +
          '<td class="mono">' + esc(lastSeen) + '</td>' +
          '</tr>';
      }).join("");
    }
  }

  var locks = Array.isArray(c.active_locks) ? c.active_locks : [];
  if (aLocks) {
    if (!locks.length) {
      aLocks.innerHTML = 'Locks Distribuídos Ativos: <span style="color:var(--pass)">Nenhum (seção crítica livre)</span>';
    } else {
      var lockNames = locks.map(function(lk) { return esc(lk.resource || lk); }).join(", ");
      aLocks.innerHTML = 'Locks Distribuídos Ativos: <span style="color:var(--warn)">' + locks.length + ' em vigor (' + lockNames + ')</span>';
    }
  }

  if (cTime) {
    var ts = c.timestamp ? new Date(c.timestamp).toLocaleTimeString("pt-BR") : now();
    cTime.textContent = "Última sincronização: " + ts;
  }
}

/* ---------- render: status bar ---------- */
function setStatusBar(mode, http) {
  var dot = $("#sbDot");
  var st = $("#sbState");
  if (dot) dot.className = "dot" + (mode === "busy" ? " busy" : (mode === "erro" ? " err" : ""));
  if (st) st.textContent = mode === "busy" ? "ANALISANDO" : (mode === "erro" ? "FALHA" : "PRONTO");
  if (http !== undefined) {
    var sbH = $("#sbHttp");
    if (sbH) sbH.textContent = "HTTP " + (http || "--");
  }
  var m = activeModule();
  var sbA = $("#sbActive");
  if (sbA) sbA.textContent = m ? ("MÓDULO " + m.module_id + (m.status === "FAIL" ? " · REPROVADO" : " · APROVADO")) : "MÓDULO --";
  var ct = computeCellTotals();
  var sbB = $("#sbBatch");
  if (sbB) sbB.textContent = state.modules.length ? ("LOTE " + state.modules.length + " MÓD · " + int(ct.defective) + " CÉL. ANÔMALAS") : "LOTE --";

  var c = state.cluster;
  var sbLeader = $("#sbLeaderBadge");
  if (sbLeader) {
    sbLeader.textContent = c && c.leader_id ? ("LÍDER: " + c.leader_id) : "LÍDER: --";
  }
  var sbNodes = $("#sbClusterNodes");
  if (sbNodes) {
    var count = (c && Array.isArray(c.nodes)) ? c.nodes.length : 0;
    sbNodes.textContent = count ? (count + " NÓ" + (count > 1 ? "S" : "")) : "CLUSTER --";
  }
  var sbCons = $("#sbConsistency");
  if (sbCons) {
    var cm = (c && c.consistency_model) ? (c.consistency_model === "read-your-writes" ? "RYW / EVENTUAL" : c.consistency_model.toUpperCase()) : "RYW";
    sbCons.textContent = "CONSISTÊNCIA: " + cm;
  }
}

/* ---------- master render ---------- */
function renderAll() {
  renderMetrics();
  renderTree();
  renderViewportState();
  renderViewport();
  renderInspector();
  renderJson();
  renderTopology();
  renderHistory();
  renderAuthUI();
  if (typeof renderActiveLearning === "function") renderActiveLearning();
  setStatusBar(state.loading ? "busy" : (state.errorId ? "erro" : "idle"));
  var dd = $("#dockDist");
  if (state.distAnimated && dd && !dd.hidden) {
    state.distValues = distData();
    drawDist(1);
  }
}

/* ---------- render: user analysis history & S3 gallery ---------- */
function buildSyntheticThumbDataUri(item) {
  var rows = +(item && item.rows) || 6;
  var cols = +(item && item.cols) || 10;
  var isFail = item && item.status === "FAIL";
  var stroke = isFail ? "#F44747" : "#4EC9B0";
  var svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 72" width="120" height="72">' +
    '<rect width="120" height="72" fill="#141414"/>' +
    '<rect x="4" y="4" width="112" height="64" fill="#1E1E1E" stroke="' + stroke + '" stroke-width="1"/>' +
    '<text x="60" y="34" fill="#CCCCCC" font-family="monospace" font-size="9" text-anchor="middle">' + esc(item && item.module_id ? item.module_id : "EL SCAN") + '</text>' +
    '<text x="60" y="48" fill="#858585" font-family="monospace" font-size="8" text-anchor="middle">GRADE ' + rows + 'x' + cols + '</text>' +
    '</svg>';
  return "data:image/svg+xml;utf8," + encodeURIComponent(svg);
}

function formatHistoryTimestamp(isoStr) {
  if (!isoStr) return "--";
  try {
    var d = new Date(isoStr);
    if (isNaN(d.getTime())) return String(isoStr);
    return d.toLocaleDateString("pt-BR") + " " + pad2(d.getHours()) + ":" + pad2(d.getMinutes()) + ":" + pad2(d.getSeconds());
  } catch (e) {
    return String(isoStr);
  }
}

function renderHistory() {
  var h = state.history || { items: [], batches: [], loading: false, error: null, selectedItem: null };
  var a = state.auth || {};
  var grid = $("#historyGrid");
  var batchesHost = $("#historyBatchesList");
  var tabCount = $("#historyTabCount");
  var prefixBadge = $("#historyPrefixBadge");
  var statusLabel = $("#historyStatusLabel");
  var refreshBtn = $("#historyRefreshBtn");

  var items = Array.isArray(h.items) ? h.items : [];
  var batches = Array.isArray(h.batches) ? h.batches : [];
  if (tabCount) {
    tabCount.textContent = String(items.length);
  }

  if (batchesHost) {
    if (!a.authenticated || !batches.length) {
      batchesHost.innerHTML = "";
    } else {
      batchesHost.innerHTML = batches.map(function(b) {
        var modCount = Array.isArray(b.modules) ? b.modules.length : (+b.total_modules || 0);
        return '<div class="batch-row">' +
          '<div class="batch-row-meta"><strong>' + esc(b.batch_id) + '</strong><span>' + esc(b.status || "PROCESSING") + '</span><span>' + modCount + ' módulo(s)</span><span>' + esc(formatHistoryTimestamp(b.updated_at || b.created_at)) + '</span></div>' +
          '<button type="button" class="btn batch-load-btn" data-load-batch="' + esc(b.batch_id) + '">Recarregar Lote</button>' +
        '</div>';
      }).join("");
    }
  }

  if (prefixBadge) {
    if (a.authenticated && a.user && a.user.user_id) {
      prefixBadge.textContent = "s3://users/" + a.user.user_id + "/scans/*";
    } else {
      prefixBadge.textContent = "armazenamento local (não salvo no S3)";
    }
  }

  if (refreshBtn) {
    refreshBtn.disabled = !a.authenticated || !!h.loading;
  }

  if (!grid) return;

  if (!a.authenticated || !a.user) {
    var localCount = Array.isArray(state.modules) ? state.modules.length : 0;
    if (statusLabel) statusLabel.textContent = "Minhas análises · Persistência Local (" + localCount + " no navegador)";
    grid.innerHTML = '<div class="empty-mini history-empty">' +
      'Você não está logado. As imagens enviadas permanecem salvas apenas localmente neste navegador e <strong>não são enviadas ao Amazon S3</strong>.<br>' +
      'Faça login ou crie uma conta para sincronizar automaticamente suas imagens e relatórios JSON processados no S3 (<span class="mono">users/{user_id}/</span>).' +
      '<div style="margin-top:8px"><button type="button" class="btn" id="historyAuthPromptBtn">Entrar ou Criar Conta</button></div>' +
      '</div>';
    var promptBtn = $("#historyAuthPromptBtn");
    if (promptBtn) {
      promptBtn.addEventListener("click", function() { openAuthModal("login"); });
    }
    return;
  }

  if (statusLabel) {
    statusLabel.textContent = "Minhas análises no S3 · " + (a.user.name || a.user.email) + " (" + items.length + " registro" + (items.length === 1 ? "" : "s") + ")";
  }

  if (h.loading) {
    grid.innerHTML = '<div class="empty-mini history-empty">Sincronizando histórico de inspeções e gerando URLs pré-assinadas do Amazon S3...</div>';
    return;
  }

  if (h.error) {
    grid.innerHTML = '<div class="empty-mini history-empty" style="color:var(--defect-ink)">Falha ao consultar histórico: ' + esc(h.error) + '</div>';
    return;
  }

  if (!items.length) {
    grid.innerHTML = '<div class="empty-mini history-empty">' +
      'Nenhuma inspeção persistida no S3 para <span class="mono">' + esc(a.user.email) + '</span>.<br>' +
      'Ingira capturas EL para salvar automaticamente em <span class="mono">users/' + esc(a.user.user_id) + '/scans/</span>.' +
      '</div>';
    return;
  }

  grid.innerHTML = items.map(function(item) {
    var modId = item.module_id || "--";
    var isFail = item.status === "FAIL";
    var isSelected = state.activeId === modId || h.selectedItem === modId;
    var badgeHtml = isFail
      ? '<span class="tag tag-fail">REPROVADO</span>'
      : '<span class="tag tag-pass">APROVADO</span>';
    var thumbSrc = item.rectified_image || item.image_url || item.presigned_url || buildSyntheticThumbDataUri(item);
    var fallbackThumb = item.rectified_image || buildSyntheticThumbDataUri(item);
    var s3Key = item.s3_image_key || ("users/" + a.user.user_id + "/scans/" + (item.filename || modId));
    var tsFormatted = formatHistoryTimestamp(item.timestamp);

    return '<article class="history-card' + (isSelected ? ' is-selected' : '') + '" role="listitem" data-module-id="' + esc(modId) + '">' +
      '<div class="history-thumb-wrap">' +
        '<img class="history-thumb" width="84" height="64" src="' + esc(thumbSrc) + '" data-fallback="' + esc(fallbackThumb) + '" alt="Preview EL ' + esc(item.filename || modId) + '" loading="lazy" />' +
        '<span class="history-thumb-badge">' + badgeHtml + '</span>' +
      '</div>' +
      '<div class="history-card-body">' +
        '<div class="history-card-head">' +
          '<strong class="mono history-mod-id" title="' + esc(modId) + '">' + esc(modId) + '</strong>' +
          '<span class="mono history-dmg ' + (isFail ? 'is-fail' : 'is-pass') + '">dano ' + pct(item.module_damage_percentage) + '</span>' +
        '</div>' +
        '<div class="mono history-file" title="' + esc(item.filename || "") + '">' + esc(item.filename || "module.png") + '</div>' +
        '<div class="mono history-meta">' +
          '<span>' + (+item.defective_cells_count || 0) + '/' + (+item.total_cells || 0) + ' cél.</span>' +
          '<span>grade ' + (+item.rows || 6) + '×' + (+item.cols || 10) + '</span>' +
          '<span>' + esc(tsFormatted) + '</span>' +
        '</div>' +
        '<div class="mono history-s3-key" title="S3 Object Key: ' + esc(s3Key) + ' | Pre-signed URL ativa">' + esc(s3Key) + '</div>' +
        '<div class="history-card-actions">' +
          '<button type="button" class="btn history-load-btn" data-load-module="' + esc(modId) + '">Carregar no Inspetor</button>' +
          '<button type="button" class="btn btn-icon history-del-btn" data-delete-module="' + esc(modId) + '" title="Remover inspeção do histórico" aria-label="Remover inspeção ' + esc(modId) + '">×</button>' +
        '</div>' +
      '</div>' +
    '</article>';
  }).join("");

  // Attach image error fallback so S3 offline URLs in local dev degrade cleanly to SVG/rectified preview
  $$("img.history-thumb", grid).forEach(function(imgEl) {
    imgEl.addEventListener("error", function() {
      var fb = imgEl.getAttribute("data-fallback");
      if (fb && imgEl.src !== fb) {
        imgEl.src = fb;
      }
    }, { once: true });
  });
}

/* ---------- render: authentication UI & modal ---------- */
function renderAuthUI() {
  var a = state.auth || {};
  var badge = $("#authUserBadge");
  var btnLabel = $("#authBtnLabel");
  var alertBox = $("#authAlert");
  var submitBtn = $("#authSubmitBtn");
  var nameField = $("#authNameField");
  var confirmField = $("#authConfirmField");
  var tabLogin = $("#authTabLogin");
  var tabReg = $("#authTabRegister");
  var modalDesc = $("#authModalDesc");

  var isReg = a.mode === "register";
  if (tabLogin) tabLogin.setAttribute("aria-selected", isReg ? "false" : "true");
  if (tabReg) tabReg.setAttribute("aria-selected", isReg ? "true" : "false");
  if (nameField) nameField.hidden = !isReg;
  if (confirmField) confirmField.hidden = !isReg;
  if (modalDesc) {
    modalDesc.textContent = isReg
      ? "Preencha nome, e-mail e senha para criar sua conta e salvar suas análises no Amazon S3."
      : "Entre com seu e-mail e senha para sincronizar suas imagens e análises com a nuvem (Amazon S3).";
  }

  if (badge) {
    if (a.authenticated && a.user) {
      var prov = a.user.auth_provider ? String(a.user.auth_provider).toUpperCase() : "CONTA";
      var labelPrefix = (prov === "GITHUB" || prov === "GOOGLE") ? prov : "CONTA";
      var rawAvatar = a.user.avatar_url ? String(a.user.avatar_url).trim() : "";
      var safeAvatar = /^https?:\/\//i.test(rawAvatar) ? rawAvatar : "";
      var avatarHtml = safeAvatar
        ? '<img class="auth-avatar" width="16" height="16" src="' + esc(safeAvatar) + '" alt="Avatar de ' + esc(a.user.name || a.user.email) + '" />'
        : "";
      badge.className = "tag-auth-ok";
      badge.innerHTML = avatarHtml + '<span>' + esc(labelPrefix + ": " + (a.user.name || a.user.email)) + '</span>';
      badge.title = "Autenticado como " + a.user.email + " (" + labelPrefix + ") · Sincronização S3 ativa";
      var avEl = badge.querySelector("img.auth-avatar");
      if (avEl) {
        avEl.addEventListener("error", function() { avEl.hidden = true; });
      }
    } else {
      badge.className = "tag-replica";
      badge.textContent = "MODO LOCAL · NÃO LOGADO";
      badge.title = "Imagens salvas apenas localmente. Faça login para salvar no Amazon S3.";
    }
  }

  var oauthGhBtn = $("#oauthGithubBtn");
  var oauthGgBtn = $("#oauthGoogleBtn");
  var oauthHint = $("#oauthStatusHint");
  var providersStatus = a.oauthProviders || null;
  var ghStatus = (providersStatus && providersStatus.github) ? providersStatus.github : null;
  var ggStatus = (providersStatus && providersStatus.google) ? providersStatus.google : null;

  if (oauthGhBtn) {
    var ghUnavailable = !!(ghStatus && ghStatus.available === false);
    oauthGhBtn.disabled = !!a.loading || ghUnavailable;
    if (ghUnavailable) {
      oauthGhBtn.setAttribute("aria-disabled", "true");
      oauthGhBtn.title = "OAuth GitHub não configurado no servidor.";
    } else {
      oauthGhBtn.removeAttribute("aria-disabled");
      oauthGhBtn.title = (ghStatus && ghStatus.mock_enabled)
        ? "Modo desenvolvimento OAuth (GitHub simulado)"
        : "Entrar com GitHub";
    }
  }
  if (oauthGgBtn) {
    var ggUnavailable = !!(ggStatus && ggStatus.available === false);
    oauthGgBtn.disabled = !!a.loading || ggUnavailable;
    if (ggUnavailable) {
      oauthGgBtn.setAttribute("aria-disabled", "true");
      oauthGgBtn.title = "OAuth Google não configurado no servidor.";
    } else {
      oauthGgBtn.removeAttribute("aria-disabled");
      oauthGgBtn.title = (ggStatus && ggStatus.mock_enabled)
        ? "Modo desenvolvimento OAuth (Google simulado)"
        : "Entrar com Google";
    }
  }
  if (oauthHint) {
    if (ghStatus && ggStatus && ghStatus.available === false && ggStatus.available === false) {
      oauthHint.hidden = false;
      oauthHint.textContent = "Login OAuth indisponível no momento (credenciais não configuradas). Entre com e-mail e senha.";
    } else if ((ghStatus && ghStatus.mock_enabled) || (ggStatus && ggStatus.mock_enabled)) {
      oauthHint.hidden = false;
      oauthHint.textContent = "OAuth em modo sandbox de desenvolvimento local.";
    } else {
      oauthHint.hidden = true;
      oauthHint.textContent = "";
    }
  }

  if (btnLabel) {
    btnLabel.textContent = (a.authenticated && a.user) ? "Sair" : "Entrar";
  }

  if (alertBox) {
    if (a.error) {
      alertBox.hidden = false;
      alertBox.textContent = a.error;
    } else {
      alertBox.hidden = true;
      alertBox.textContent = "";
    }
  }

  if (submitBtn) {
    submitBtn.disabled = !!a.loading;
    if (a.loading) {
      submitBtn.textContent = isReg ? "Criando conta..." : "Entrando...";
    } else {
      submitBtn.textContent = isReg ? "Criar Conta" : "Entrar";
    }
  }
}

function setAuthMode(mode) {
  if (!state.auth) return;
  state.auth.mode = mode === "register" ? "register" : "login";
  state.auth.error = null;
  renderAuthUI();
  var targetInput = state.auth.mode === "register" ? $("#authName") : $("#authEmail");
  if (targetInput) setTimeout(function() { targetInput.focus(); }, 20);
}

function openAuthModal(mode, errorMsg) {
  var backdrop = $("#authModalBackdrop");
  if (!backdrop) return;
  state.auth.mode = mode === "register" ? "register" : "login";
  state.auth.error = errorMsg || null;
  backdrop.hidden = false;
  renderAuthUI();
  if (state.auth.oauthProviders === null && typeof fetchAuthStatus === "function") {
    fetchAuthStatus();
  }
  var firstInput = state.auth.mode === "register" ? $("#authName") : $("#authEmail");
  if (firstInput) setTimeout(function() { firstInput.focus(); }, 30);
}

function closeAuthModal() {
  var backdrop = $("#authModalBackdrop");
  if (!backdrop) return;
  backdrop.hidden = true;
  state.auth.error = null;
  renderAuthUI();
  var openBtn = $("#authOpenBtn");
  if (openBtn) setTimeout(function() { openBtn.focus(); }, 20);
}

/* ---------- selection ---------- */
function selectModule(id, opts) {
  if (!moduleById(id)) return;
  if (state.activeId !== id) {
    state.zoom.scale = 1;
    state.zoom.tx = 0;
    state.zoom.ty = 0;
    state.zoom.natW = 0;
    state.zoom.natH = 0;
    var zf = $("#zFit");
    if (zf) zf.setAttribute("aria-pressed", "true");
  }
  state.activeId = id;
  state.selectedCell = null;
  try { localStorage.setItem("luminapv.module", id); } catch (e) {}
  renderTree();
  renderViewport();
  renderInspector();
  renderJson();
  setStatusBar(state.loading ? "busy" : (state.errorId ? "erro" : "idle"));
  if (opts && opts.focus) focusTreeItem(id);
  var m = moduleById(id);
  log("info", "Módulo " + id + " (" + (m.filename || "--") + ") carregado no inspetor · " + defects(m).length + " anomalias");
}

function applyCellSelection() {
  $$(".cell.is-sel").forEach(function(el) { el.classList.remove("is-sel"); });
  if (state.selectedCell === null) return;
  var el = $('#cells .cell[data-i="' + state.selectedCell + '"]');
  if (el) el.classList.add("is-sel");
}

function selectCell(index, row, col) {
  state.selectedCell = index;
  applyCellSelection();
  $$("#cellBody tr").forEach(function(tr) {
    var on = String(tr.dataset.i) === String(index);
    tr.classList.toggle("is-sel", on);
    if (on) {
      var wrap = $("#cellTableWrap");
      if (wrap) {
        var top = tr.offsetTop - wrap.clientHeight / 2 + tr.clientHeight / 2;
        wrap.scrollTop = Math.max(0, top);
      }
    }
  });
}
