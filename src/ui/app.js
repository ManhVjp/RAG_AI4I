/* src/ui/app.js — Buồng lái F1 Progressive Display (100% Zero-CDN, SSE 3 nhịp, phím tắt F1-F5/Ctrl+Enter/Shift+Enter) */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const els = {
    healthBadge: $("healthBadge"),
    timerDisplay: $("timerDisplay"),
    resetTimerBtn: $("resetTimerBtn"),
    questionInput: $("questionInput"),
    negationBadge: $("negationBadge"),
    enterSendToggle: $("enterSendToggle"),
    autoPasteToggle: $("autoPasteToggle"),
    forceDeepToggle: $("forceDeepToggle"),
    sendBtn: $("sendBtn"),
    stemOnlyBtn: $("stemOnlyBtn"),
    clearBtn: $("clearBtn"),
    detectedMeta: $("detectedMeta"),
    previewStem: $("previewStem"),
    previewOptions: $("previewOptions"),
    beat1: $("beat1"),
    beat2: $("beat2"),
    beat3: $("beat3"),
    mRouter: $("mRouter"),
    mRetrieval: $("mRetrieval"),
    mRerank: $("mRerank"),
    mLlm: $("mLlm"),
    mTotal: $("mTotal"),
    answerCard: $("answerCard"),
    statusBadge: $("statusBadge"),
    pathBadge: $("pathBadge"),
    qTypeBadge: $("qTypeBadge"),
    zeroBBadge: $("zeroBBadge"),
    agreeVal: $("agreeVal"),
    rerankTop1: $("rerankTop1"),
    rerankMargin: $("rerankMargin"),
    answerBig: $("answerBig"),
    confPct: $("confPct"),
    confFill: $("confFill"),
    gateReasons: $("gateReasons"),
    probsGrid: $("probsGrid"),
    reasoningCard: $("reasoningCard"),
    formulaTag: $("formulaTag"),
    reasoningBody: $("reasoningBody"),
    citeCount: $("citeCount"),
    evidenceList: $("evidenceList"),
  };

  const modeButtons = Array.from(document.querySelectorAll(".mode-btn"));
  let selectedType = "auto";
  let activeController = null;
  let timerInterval = null;
  let timerStartMs = null;
  const BUZZER_SECONDS = 90.0;

  const QTYPE_LABELS = {
    auto: "AUTO",
    single_choice: "1 ĐÁP ÁN",
    multi_choice: "NHIỀU ĐÁP ÁN",
    true_false: "ĐÚNG / SAI",
    calculation: "TÍNH TOÁN",
  };

  const NEGATION_PATTERNS = [
    /\b(?:không|chưa)\s+(?:đúng|chính\s+xác|phải|thuộc|hỗ\s+trợ|cho\s+phép|nằm\s+trong|hợp\s+lệ)\b/i,
    /\b(?:phát\s+biểu|nhận\s+định|khẳng\s+định|câu|ý|mệnh\s+đề|đặc\s+điểm|phương\s+án|đáp\s+án)\s+nào\s+(?:sau\s+đây\s+)?(?:là\s+)?sai\b/i,
    /\b(?:chọn|tìm|chỉ\s+ra)\s+(?:câu|ý|phát\s+biểu|nhận\s+định|khẳng\s+định|đáp\s+án|phương\s+án)\s+(?:là\s+)?sai\b/i,
    /\bngoại\s+trừ\b/i,
    /\btrừ\s+(?:trường\s+hợp|phương\s+án|đáp\s+án|yếu\s+tố)\b/i,
    /\bsai\s*(?:\?|:|$)/i,
  ];

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function escapeRegex(str) {
    return String(str).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function highlightSafe(text, terms) {
    const safe = escapeHtml(text);
    if (!terms || !terms.length) return safe;
    const cleanTerms = Array.from(
      new Set(
        terms
          .map((t) => String(t || "").trim())
          .filter((t) => t.length >= 2)
      )
    ).sort((a, b) => b.length - a.length);
    if (!cleanTerms.length) return safe;
    try {
      const re = new RegExp("(" + cleanTerms.map(escapeRegex).join("|") + ")", "gi");
      return safe.replace(re, "<mark>$1</mark>");
    } catch (_err) {
      return safe;
    }
  }

  function detectNegationLocal(stem) {
    const cleaned = String(stem || "")
      .toLowerCase()
      .replace(/\bđúng\s*(?:hay|\/)\s*sai\b/gi, "")
      .replace(/\b(?:không|chưa)\s+(?:có\s+(?:thành\s+phần\s+một\s+chiều|dc|nhiễu)|sử\s+dụng\s+(?:cơ\s+chế\s+)?chuyển\s+thẻ\s+bài)\b/gi, "");
    return NEGATION_PATTERNS.some((p) => p.test(cleaned));
  }

  function parseRawLocal(rawText) {
    const text = String(rawText || "").trim();
    if (!text) return { stem: "", options: {} };

    // 1. Tốc ký " // "
    if (text.includes(" // ")) {
      const parts = text.split(" // ").map((p) => p.trim()).filter(Boolean);
      if (parts.length >= 3) {
        const labels = ["A", "B", "C", "D"];
        const opts = {};
        for (let i = 0; i < Math.min(4, parts.length - 1); i++) {
          opts[labels[i]] = parts[i + 1];
        }
        return { stem: parts[0], options: opts };
      }
    }

    // 2. Tốc ký " / " an toàn (không cắt nhầm câu thường kết thúc bằng ?)
    if (text.includes(" / ") && !/(?:^|\s)[A-Da-d][\.\):]\s+/.test(text)) {
      const parts = text.split(" / ").map((p) => p.trim()).filter(Boolean);
      if (
        parts.length >= 3 &&
        !parts[parts.length - 1].endsWith("?") &&
        (parts.length === 4 || parts.length === 5 || /[?:]$/.test(parts[0]))
      ) {
        const labels = ["A", "B", "C", "D"];
        const opts = {};
        for (let i = 0; i < Math.min(4, parts.length - 1); i++) {
          opts[labels[i]] = parts[i + 1];
        }
        return { stem: parts[0], options: opts };
      }
    }

    // 3. Định dạng A. / a) / A: (nhiều dòng hoặc cùng 1 dòng)
    let matches = Array.from(text.matchAll(/(?:^|[\n\r]+|\s{2,})([A-Da-d])\s*[\.\):]\s+/g));
    if (matches.length < 2) {
      const cand = Array.from(text.matchAll(/(?:^|\s)([A-Da-d])\s*[\.\):]\s+/g));
      if (cand.length >= 2 && cand[0][1].toUpperCase() === "A" && cand[1][1].toUpperCase() === "B") {
        matches = cand;
      }
    }
    if (matches.length >= 2) {
      const filtered = [];
      const seen = new Set();
      for (const m of matches) {
        const lbl = m[1].toUpperCase();
        if (!filtered.length && lbl !== "A") continue;
        if (!seen.has(lbl)) {
          filtered.push(m);
          seen.add(lbl);
        }
      }
      if (filtered.length >= 2) {
        const stem = text.slice(0, filtered[0].index).trim();
        const opts = {};
        for (let i = 0; i < filtered.length; i++) {
          const m = filtered[i];
          const lbl = m[1].toUpperCase();
          const start = m.index + m[0].length;
          const end = i + 1 < filtered.length ? filtered[i + 1].index : text.length;
          opts[lbl] = text.slice(start, end).trim();
        }
        return { stem, options: opts };
      }
    }

    return { stem: text, options: {} };
  }

  function updateLocalPreview() {
    const parsed = parseRawLocal(els.questionInput.value);
    const optKeys = Object.keys(parsed.options);
    const isNeg = detectNegationLocal(parsed.stem);
    els.negationBadge.classList.toggle("hidden", !isNeg);

    if (!parsed.stem) {
      els.detectedMeta.textContent = "Chờ nhập đề...";
      els.previewStem.textContent = "Chưa có nội dung.";
      els.previewStem.classList.add("muted");
      els.previewOptions.innerHTML = "";
      return parsed;
    }

    els.detectedMeta.textContent =
      optKeys.length >= 2 ? `Đã tách ${optKeys.length} phương án` : "Stem-Only / Không có A-D";
    els.previewStem.textContent = parsed.stem;
    els.previewStem.classList.remove("muted");
    els.previewOptions.innerHTML = optKeys
      .map(
        (k) =>
          `<div class="preview-opt"><strong>${escapeHtml(k)}.</strong><span>${escapeHtml(parsed.options[k])}</span></div>`
      )
      .join("");
    return parsed;
  }

  /* 90s BUZZER COUNTDOWN TIMER */
  function renderTimer(remaining) {
    const clamped = Math.max(0, remaining);
    els.timerDisplay.textContent = clamped.toFixed(1) + "s";
    els.timerDisplay.classList.remove("timer-warn", "timer-danger");
    if (clamped < 10.0) {
      els.timerDisplay.classList.add("timer-danger");
    } else if (clamped < 25.0) {
      els.timerDisplay.classList.add("timer-warn");
    }
  }

  function resetAndStartTimer() {
    if (timerInterval) clearInterval(timerInterval);
    timerStartMs = performance.now();
    renderTimer(BUZZER_SECONDS);
    timerInterval = setInterval(() => {
      const elapsed = (performance.now() - timerStartMs) / 1000.0;
      const rem = BUZZER_SECONDS - elapsed;
      renderTimer(rem);
      if (rem <= 0) {
        clearInterval(timerInterval);
        timerInterval = null;
      }
    }, 100);
  }

  function resetTimerStatic() {
    if (timerInterval) {
      clearInterval(timerInterval);
      timerInterval = null;
    }
    renderTimer(BUZZER_SECONDS);
  }

  /* MODE SELECTION (F1-F5) */
  function setMode(qtype) {
    selectedType = qtype;
    for (const btn of modeButtons) {
      btn.classList.toggle("active", btn.dataset.type === qtype);
    }
  }

  /* UI STATE RENDERERS */
  function setBeats(b1, b2, b3) {
    const map = [
      [els.beat1, b1],
      [els.beat2, b2],
      [els.beat3, b3],
    ];
    for (const [el, st] of map) {
      el.classList.remove("beat-active", "beat-done");
      if (st === "active") el.classList.add("beat-active");
      if (st === "done") el.classList.add("beat-done");
    }
  }

  function setAnswerCardState(status, answer, conf, agree, gateReasons, probs) {
    els.answerCard.classList.remove("state-idle", "state-green", "state-yellow", "state-red");
    if (status === "GREEN_LOCK" || status === "FINAL_LOCK") {
      els.answerCard.classList.add("state-green");
    } else if (status === "YELLOW_VERIFYING") {
      els.answerCard.classList.add("state-yellow");
    } else if (status === "NEEDS_HUMAN_REVIEW" || status === "ERROR") {
      els.answerCard.classList.add("state-red");
    } else {
      els.answerCard.classList.add("state-idle");
    }

    const statusTextMap = {
      GREEN_LOCK: "GREEN_LOCK — CHỐT BUZZER NGAY",
      FINAL_LOCK: "FINAL_LOCK — ĐÃ KIỂM CHỨNG SÂU",
      YELLOW_VERIFYING: "YELLOW_VERIFYING — ĐANG KIỂM CHỨNG...",
      NEEDS_HUMAN_REVIEW: "NEEDS_HUMAN_REVIEW — ĐỌC BẰNG CHỨNG TỰ CHỐT",
      IDLE: "SẴN SÀNG",
      ERROR: "LỖI KẾT NỐI",
    };
    els.statusBadge.textContent = statusTextMap[status] || status;

    const disp = answer === null || answer === undefined || answer === "" ? (status === "NEEDS_HUMAN_REVIEW" ? "XEM SÁCH" : "...") : String(answer);
    els.answerBig.textContent = disp;
    els.answerBig.classList.remove("answer-text-md", "answer-text-sm");
    if (disp.length > 16) {
      els.answerBig.classList.add("answer-text-sm");
    } else if (disp.length > 4) {
      els.answerBig.classList.add("answer-text-md");
    }

    const pct = Math.max(0, Math.min(100, Math.round((Number(conf) || 0) * 100)));
    els.confPct.textContent = pct + "%";
    els.confFill.style.width = pct + "%";
    if (agree !== undefined && agree !== null) {
      els.agreeVal.textContent = String(agree);
    }

    els.gateReasons.textContent =
      Array.isArray(gateReasons) && gateReasons.length ? "Lý do Cổng Tự Tin: " + gateReasons.join(" | ") : "";

    if (probs && typeof probs === "object") {
      const entries = Object.entries(probs);
      if (entries.length) {
        let bestK = null;
        let bestV = -1;
        for (const [k, v] of entries) {
          if (Number(v) > bestV) {
            bestV = Number(v);
            bestK = k;
          }
        }
        els.probsGrid.innerHTML = entries
          .map(([k, v]) => {
            const p = Math.round(Number(v) * 100);
            const winCls = k === bestK ? " prob-win" : "";
            return `<div class="prob-chip${winCls}"><span>${escapeHtml(k)}</span><span>${p}%</span></div>`;
          })
          .join("");
      } else {
        els.probsGrid.innerHTML = "";
      }
    }
  }

  function renderCitations(citations, highlightTerms) {
    const list = Array.isArray(citations) ? citations : [];
    els.citeCount.textContent = `${list.length} đoạn`;
    if (!list.length) {
      els.evidenceList.innerHTML = '<div class="empty-evidence">Không có đoạn trích nào khớp truy vấn.</div>';
      return;
    }

    els.evidenceList.innerHTML = list
      .map((c, idx) => {
        const isCard = c.chunk_type === "knowledge_card";
        const isHop2 = Boolean(c.from_hop2);
        const cls = isCard ? "cite-item cite-card" : isHop2 ? "cite-item cite-hop2" : "cite-item";
        const pageStr =
          c.page_start && c.page_end && c.page_end !== c.page_start
            ? `Trang ${c.page_start}–${c.page_end}`
            : c.page_start
            ? `Trang ${c.page_start}`
            : "Trang ?";
        const chStr = c.chapter ? `Chương ${c.chapter}` : "Tài liệu 0B";
        const secStr = c.section_title ? ` • ${c.section_title}` : "";
        const tag = isHop2 ? " [HOP-2]" : isCard ? " [THẺ 0B]" : "";
        const rr = typeof c.rerank_score === "number" ? c.rerank_score.toFixed(3) : "—";
        const bodyHtml = highlightSafe(c.text || c.snippet || "", highlightTerms);

        return `
          <article class="${cls}">
            <div class="cite-meta">
              <span>#${idx + 1} ${escapeHtml(chStr + secStr + tag)}</span>
              <span>
                <span class="cite-page">${escapeHtml(pageStr)}</span>
                <span class="cite-score">RR ${escapeHtml(rr)}</span>
              </span>
            </div>
            <div class="cite-text">${bodyHtml}</div>
          </article>
        `;
      })
      .join("");
  }

  function renderTelemetry(tel) {
    if (!tel) return;
    const fmt = (v) => (typeof v === "number" ? `${Math.round(v)} ms` : "—");
    if (tel.router_ms !== undefined) els.mRouter.textContent = fmt(tel.router_ms);
    if (tel.retrieval_ms !== undefined) els.mRetrieval.textContent = fmt(tel.retrieval_ms);
    if (tel.rerank_ms !== undefined) els.mRerank.textContent = fmt(tel.rerank_ms);
    if (tel.llm_ms !== undefined) els.mLlm.textContent = fmt(tel.llm_ms);
    if (tel.total_ms !== undefined) els.mTotal.textContent = fmt(tel.total_ms);
  }

  function resetOutputForNewQuery() {
    setBeats("active", "", "");
    setAnswerCardState("YELLOW_VERIFYING", "...", 0, "—", [], {});
    els.pathBadge.textContent = "ĐANG TRUY XUẤT...";
    els.qTypeBadge.textContent = QTYPE_LABELS[selectedType] || selectedType;
    els.zeroBBadge.classList.add("hidden");
    els.rerankTop1.textContent = "—";
    els.rerankMargin.textContent = "—";
    els.reasoningCard.classList.add("hidden");
    els.formulaTag.classList.add("hidden");
    els.reasoningBody.textContent = "";
    els.mRouter.textContent = "—";
    els.mRetrieval.textContent = "—";
    els.mRerank.textContent = "—";
    els.mLlm.textContent = "—";
    els.mTotal.textContent = "—";
  }

  function handleSseEvent(eventName, data) {
    if (eventName === "retrieval") {
      setBeats("done", "active", "");
      els.qTypeBadge.textContent = QTYPE_LABELS[data.question_type] || data.question_type || "—";
      els.negationBadge.classList.toggle("hidden", !data.is_negation);
      els.zeroBBadge.classList.toggle("hidden", !data.has_0b_injection);
      els.rerankTop1.textContent = typeof data.top1_rerank_score === "number" ? data.top1_rerank_score.toFixed(3) : "—";
      els.rerankMargin.textContent = typeof data.rerank_margin === "number" ? data.rerank_margin.toFixed(3) : "—";
      renderCitations(data.citations, data.highlight_terms);
      renderTelemetry(data.telemetry);
      els.pathBadge.textContent = data.initial_path === "deep" ? "LUỒNG SÂU (TÍNH TOÁN)" : "LUỒNG NHANH";
      return;
    }

    if (eventName === "fast_path") {
      setBeats("done", "done", data.status === "GREEN_LOCK" ? "done" : "active");
      setAnswerCardState(
        data.status || "YELLOW_VERIFYING",
        data.answer,
        data.confidence,
        data.agreement,
        data.gate_reasons,
        data.probs
      );
      if (typeof data.fast_ms === "number") {
        els.mLlm.textContent = `${Math.round(data.fast_ms)} ms`;
      }
      return;
    }

    if (eventName === "final") {
      setBeats("done", "done", "done");
      els.pathBadge.textContent = data.path_used === "deep" ? "DEEP-PATH" : "FAST-PATH";
      els.qTypeBadge.textContent = QTYPE_LABELS[data.question_type] || data.question_type || "—";
      els.negationBadge.classList.toggle("hidden", !data.is_negation);

      setAnswerCardState(
        data.status || "NEEDS_HUMAN_REVIEW",
        data.answer,
        data.confidence,
        data.agreement,
        data.error ? [data.error] : [],
        null
      );

      if (data.citations && data.citations.length) {
        renderCitations(data.citations, data.highlight_terms);
      }
      renderTelemetry(data.telemetry);

      const dp = data.deep_path || {};
      const reasoningParts = [];
      if (dp.formula_id) {
        els.formulaTag.textContent = `SymPy: ${dp.formula_id}`;
        els.formulaTag.classList.remove("hidden");
      }
      if (dp.computed_value !== undefined && dp.computed_value !== null) {
        reasoningParts.push(`Kết quả SymPy: ${dp.computed_value}${dp.computed_unit ? " " + dp.computed_unit : ""}`);
      }
      if (data.reasoning) {
        reasoningParts.push(String(data.reasoning).trim());
      } else if (data.error) {
        reasoningParts.push(String(data.error));
      }

      if (reasoningParts.length) {
        els.reasoningBody.textContent = reasoningParts.join("\n");
        els.reasoningCard.classList.remove("hidden");
      } else {
        els.reasoningCard.classList.add("hidden");
      }
    }
  }

  async function submitQuestion({ stemOnly = false } = {}) {
    const raw = els.questionInput.value.trim();
    if (!raw) {
      els.questionInput.focus();
      return;
    }

    if (activeController) {
      activeController.abort();
    }
    activeController = new AbortController();

    resetAndStartTimer();
    resetOutputForNewQuery();

    const payload = {
      raw_text: raw,
      question_type: selectedType,
      stem_only: Boolean(stemOnly),
      force_deep: Boolean(els.forceDeepToggle.checked),
    };

    try {
      const resp = await fetch("/api/ask_stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: activeController.signal,
      });

      if (!resp.ok || !resp.body) {
        const errTxt = await resp.text();
        setAnswerCardState("ERROR", "LỖI", 0, "—", [`HTTP ${resp.status}: ${errTxt.slice(0, 120)}`], {});
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

        let sepIdx;
        while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
          const block = buffer.slice(0, sepIdx).trim();
          buffer = buffer.slice(sepIdx + 2);
          if (!block) continue;

          let evName = "message";
          const dataLines = [];
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) {
              evName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataLines.push(line.slice(5).trim());
            }
          }
          if (dataLines.length) {
            try {
              const obj = JSON.parse(dataLines.join("\n"));
              handleSseEvent(evName, obj);
            } catch (_parseErr) {
              // Bỏ qua khung SSE hỏng nếu có
            }
          }
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      setAnswerCardState("ERROR", "LỖI", 0, "—", [String(err)], {});
    }
  }

  function clearAll() {
    if (activeController) {
      activeController.abort();
      activeController = null;
    }
    els.questionInput.value = "";
    updateLocalPreview();
    resetTimerStatic();
    setBeats("", "", "");
    setAnswerCardState("IDLE", "—", 0, "—", [], {});
    els.pathBadge.textContent = "—";
    els.qTypeBadge.textContent = "—";
    els.zeroBBadge.classList.add("hidden");
    els.rerankTop1.textContent = "—";
    els.rerankMargin.textContent = "—";
    els.reasoningCard.classList.add("hidden");
    els.citeCount.textContent = "0 đoạn";
    els.evidenceList.innerHTML =
      '<div class="empty-evidence">Bằng chứng trích dẫn theo Chương / Trang (kèm tô sáng từ khóa) sẽ bật lên ngay ở Nhịp 1 (~100–350 ms).</div>';
    els.questionInput.focus();
  }

  async function pollHealth() {
    try {
      const resp = await fetch("/health", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const h = await resp.json();
      const dt = String(h.dtype || "bfloat16").toUpperCase().replace("BFLOAT16", "BF16").replace("FLOAT16", "FP16");
      const modeTag = h.env_mode === "prod" ? "OFFLINE READY" : `DEV:${String(h.env_mode || "local").toUpperCase()}/${String(h.llm_backend || "").toUpperCase()}`;
      if (h.status === "ok" && h.models_loaded) {
        els.healthBadge.textContent = `${modeTag} | ${dt} | ${h.total_params_label || "5.21B"}`;
        els.healthBadge.className = "health-badge badge-ok";
      } else {
        els.healthBadge.textContent = "ĐANG KHỞI ĐỘNG MÔ HÌNH...";
        els.healthBadge.className = "health-badge badge-init";
      }
    } catch (_err) {
      els.healthBadge.textContent = "MẤT KẾT NỐI SERVER";
      els.healthBadge.className = "health-badge badge-err";
    }
  }

  /* EVENT BINDINGS */
  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      setMode(btn.dataset.type);
      els.questionInput.focus();
    });
  });

  els.sendBtn.addEventListener("click", () => submitQuestion({ stemOnly: false }));
  els.stemOnlyBtn.addEventListener("click", () => submitQuestion({ stemOnly: true }));
  els.clearBtn.addEventListener("click", clearAll);
  els.resetTimerBtn.addEventListener("click", resetTimerStatic);

  els.questionInput.addEventListener("input", updateLocalPreview);
  els.questionInput.addEventListener("paste", () => {
    setTimeout(() => {
      const parsed = updateLocalPreview();
      if (els.autoPasteToggle.checked && parsed.stem.length >= 8) {
        submitQuestion({ stemOnly: false });
      }
    }, 40);
  });

  els.questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        submitQuestion({ stemOnly: false });
      } else if (e.shiftKey) {
        e.preventDefault();
        submitQuestion({ stemOnly: true });
      } else if (els.enterSendToggle.checked && !e.altKey) {
        e.preventDefault();
        submitQuestion({ stemOnly: false });
      }
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "F1") {
      e.preventDefault();
      setMode("single_choice");
      els.questionInput.focus();
    } else if (e.key === "F2") {
      e.preventDefault();
      setMode("multi_choice");
      els.questionInput.focus();
    } else if (e.key === "F3") {
      e.preventDefault();
      setMode("true_false");
      els.questionInput.focus();
    } else if (e.key === "F4") {
      e.preventDefault();
      setMode("calculation");
      els.questionInput.focus();
    } else if (e.key === "F5") {
      e.preventDefault();
      setMode("auto");
      els.questionInput.focus();
    } else if (e.key === "Escape") {
      e.preventDefault();
      clearAll();
    }
  });

  /* BOOT */
  updateLocalPreview();
  resetTimerStatic();
  pollHealth();
  setInterval(pollHealth, 5000);
})();