/* src/ui/app.js — Giao diện tra cứu sáng, tối giản, 100% bàn phím (1 ô nhập duy nhất, Zero-CDN) */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const els = {
    healthBadge: $("healthBadge"),
    timerDisplay: $("timerDisplay"),
    resetTimerBtn: $("resetTimerBtn"),
    questionInput: $("questionInput"),
    parseStatus: $("parseStatus"),
    negationBadge: $("negationBadge"),
    abbrToggle: $("abbrToggle"),
    autoPasteToggle: $("autoPasteToggle"),
    forceDeepToggle: $("forceDeepToggle"),
    abbrHelpBtn: $("abbrHelpBtn"),
    abbrCheatSheet: $("abbrCheatSheet"),
    autoOcrToggle: $("autoOcrToggle"),
    ocrPickBtn: $("ocrPickBtn"),
    ocrFileInput: $("ocrFileInput"),
    ocrPanel: $("ocrPanel"),
    ocrStatusBadge: $("ocrStatusBadge"),
    ocrMetaText: $("ocrMetaText"),
    ocrThumbBtn: $("ocrThumbBtn"),
    ocrThumb: $("ocrThumb"),
    ocrReviewNote: $("ocrReviewNote"),
    ocrHighlightsWrap: $("ocrHighlightsWrap"),
    ocrHighlights: $("ocrHighlights"),
    ocrRerunVlmBtn: $("ocrRerunVlmBtn"),
    ocrRerunTableBtn: $("ocrRerunTableBtn"),
    ocrRerunFormulaBtn: $("ocrRerunFormulaBtn"),
    ocrCloseBtn: $("ocrCloseBtn"),
    ocrLightbox: $("ocrLightbox"),
    ocrLightboxImg: $("ocrLightboxImg"),
    ocrLightboxClose: $("ocrLightboxClose"),
    sendBtn: $("sendBtn"),
    stemOnlyBtn: $("stemOnlyBtn"),
    clearBtn: $("clearBtn"),
    beat1: $("beat1"),
    beat2: $("beat2"),
    beat3: $("beat3"),
    mRetrieval: $("mRetrieval"),
    mLlm: $("mLlm"),
    mTotal: $("mTotal"),
    answerCard: $("answerCard"),
    statusBadge: $("statusBadge"),
    pathBadge: $("pathBadge"),
    qTypeBadge: $("qTypeBadge"),
    zeroBBadge: $("zeroBBadge"),
    agreeVal: $("agreeVal"),
    rerankTop1: $("rerankTop1"),
    answerBig: $("answerBig"),
    answerOptText: $("answerOptText"),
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
  let currentOptionsMap = {};
  const BUZZER_SECONDS = 90.0;

  const QTYPE_LABELS = {
    auto: "Tự động",
    single_choice: "1 đáp án",
    multi_choice: "Nhiều đáp án",
    true_false: "Đúng / Sai",
    calculation: "Tính toán",
  };

  const ABBR_MAP = {
    pb: "PROFIBUS",
    pbdp: "PROFIBUS-DP",
    pbpa: "PROFIBUS-PA",
    pbfms: "PROFIBUS-FMS",
    dn: "DeviceNet",
    ib: "INTERBUS",
    mb: "Modbus",
    mbrtu: "Modbus RTU",
    mbasc: "Modbus ASCII",
    mbtcp: "Modbus/TCP",
    ff: "Foundation Fieldbus",
    ffh1: "Foundation Fieldbus H1",
    asi: "AS-i",
    eth: "Ethernet",
    feth: "Fast Ethernet",
    rs485: "RS-485",
    rs232: "RS-232",
    rs422: "RS-422",
    man: "Manchester",
    nrz: "NRZ",
    apm: "APM",
    csmacd: "CSMA/CD",
    csmaca: "CSMA/CA",
    tp: "Token Passing",
    ms: "Master/Slave",
    hd: "khoảng cách Hamming",
    cd: "chiều dài tối đa",
    td: "tốc độ truyền",
    tb: "thời gian truyền 1 bit",
    ts: "thời gian lan truyền tín hiệu",
    ckq: "chu kỳ quét",
    tnd: "truy nhập đường truyền",
    dtn: "đồng tải nguồn",
    atcn: "an toàn cháy nổ",
    kd: "KHÔNG đúng",
    kth: "KHÔNG thuộc",
    kph: "KHÔNG phải",
    tc: "Chọn tất cả các",
    ds: "Đúng hay Sai:",
  };

  const NEGATION_PATTERNS = [
    /\b(?:không|chưa)\s+(?:đúng|chính\s+xác|phải)\b/i,
    /\b(?:phát\s+biểu|nhận\s+định|khẳng\s+định|câu|ý|mệnh\s+đề|đặc\s+điểm|phương\s+án|đáp\s+án)\s+nào\s+(?:sau\s+đây\s+)?(?:là\s+)?sai\b/i,
    /\b(?:chọn|tìm|chỉ\s+ra)\s+(?:các\s+|những\s+|1\s+|một\s+)?(?:câu|ý|phát\s+biểu|nhận\s+định|khẳng\s+định|đáp\s+án|phương\s+án)\s+(?:là\s+|bị\s+)?sai\b/i,
    /\bngoại\s+trừ\b/i,
    /\btrừ\s+(?:trường\s+hợp|phương\s+án|đáp\s+án|yếu\s+tố)\b/i,
    /\b(?:là|bị)\s+sai\s*(?:\?|:|$)/i,
    /\b(?:nào|gì)(?:\s+sau\s+đây)?\s+(?:là\s+)?(?:không|chưa)\s+(?:thuộc|có|sử\s+dụng|dùng|bao\s+gồm|hỗ\s+trợ|cho\s+phép|nằm\s+trong|hợp\s+lệ)\b/i,
    /\b(?:không|chưa)\s+(?:thuộc|bao\s+gồm|sử\s+dụng|dùng|hỗ\s+trợ|cho\s+phép|nằm\s+trong)\s+(?:[a-zà-ỹ0-9/_-]+\s+){0,4}?(?:nào|gì)\b/i,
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
    const raw = String(text || "");
    if (!terms || !terms.length) return escapeHtml(raw);
    const cleanTerms = Array.from(
      new Set(
        terms
          .map((t) => String(t || "").trim())
          .filter((t) => t.length >= 2)
      )
    ).sort((a, b) => b.length - a.length);
    if (!cleanTerms.length) return escapeHtml(raw);
    try {
      const re = new RegExp("(?<![A-Za-z0-9À-ỹ])(" + cleanTerms.map(escapeRegex).join("|") + ")(?![A-Za-z0-9À-ỹ])", "gi");
      let out = "";
      let lastIdx = 0;
      let m;
      while ((m = re.exec(raw)) !== null) {
        if (m.index > lastIdx) out += escapeHtml(raw.slice(lastIdx, m.index));
        out += "<mark>" + escapeHtml(m[0]) + "</mark>";
        lastIdx = m.index + m[0].length;
        if (m[0].length === 0) re.lastIndex++;
      }
      if (lastIdx < raw.length) out += escapeHtml(raw.slice(lastIdx));
      return out;
    } catch (_err) {
      return escapeHtml(raw);
    }
  }

  function detectNegationLocal(stem) {
    const cleaned = String(stem || "")
      .toLowerCase()
      .replace(/\bđúng\s*(?:hay|\/)\s*sai\b/gi, "")
      .replace(/\b(?:không|chưa)\s+(?:có\s+(?:thành\s+phần\s+một\s+chiều|dc|nhiễu)|sử\s+dụng\s+(?:cơ\s+chế\s+)?chuyển\s+thẻ\s+bài)\b/gi, "");
    return NEGATION_PATTERNS.some((p) => p.test(cleaned));
  }

  function tryExpandAbbreviation(inputEl) {
    if (!els.abbrToggle.checked) return false;
    const pos = inputEl.selectionStart;
    if (pos === null || pos !== inputEl.selectionEnd) return false;
    const before = inputEl.value.slice(0, pos);
    const m = before.match(/(?:^|\s)([a-z0-9]{2,8})$/i);
    if (!m) return false;
    const expanded = ABBR_MAP[m[1].toLowerCase()];
    if (!expanded) return false;
    const startIdx = pos - m[1].length;
    const after = inputEl.value.slice(pos);
    inputEl.value = inputEl.value.slice(0, startIdx) + expanded + " " + after;
    const newPos = startIdx + expanded.length + 1;
    inputEl.setSelectionRange(newPos, newPos);
    return true;
  }

  function pickLastOptionSeq(matches) {
    const order = ["A", "B", "C", "D"];
    const labels = matches.map((m) => (m[1] || m[2]).toUpperCase());
    let bestStrict = [];
    let bestAsc = [];
    for (let i = 0; i < labels.length; i++) {
      if (labels[i] !== "A") continue;
      const strictSeq = [matches[i]];
      let want = 1;
      const ascSeq = [matches[i]];
      let lastIdx = 0;
      for (let j = i + 1; j < labels.length; j++) {
        const curIdx = order.indexOf(labels[j]);
        if (labels[j] === "A") break;
        if (want < order.length && labels[j] === order[want]) {
          strictSeq.push(matches[j]);
          want++;
        }
        if (curIdx > lastIdx) {
          ascSeq.push(matches[j]);
          lastIdx = curIdx;
        }
      }
      if (strictSeq.length >= 2 && strictSeq.length >= bestStrict.length) bestStrict = strictSeq;
      if (ascSeq.length >= 2 && ascSeq.length >= bestAsc.length) bestAsc = ascSeq;
    }
    return bestAsc.length > bestStrict.length ? bestAsc : bestStrict;
  }

  /* TÁCH NHANH ĐỀ TỪ 1 Ô DUY NHẤT: A. / a) / (A) / - A. / A - / A.100m / "A 100 m" / " / " */
  function parseRawLocal(rawText) {
    const text = String(rawText || "").trim();
    if (!text) return { stem: "", options: {} };

    if (text.includes(" // ")) {
      const parts = text.split(" // ").map((p) => p.trim()).filter(Boolean);
      if (parts.length >= 3) {
        const labels = ["A", "B", "C", "D"];
        const opts = {};
        for (let i = 0; i < Math.min(4, parts.length - 1); i++) opts[labels[i]] = parts[i + 1];
        return { stem: parts[0], options: opts };
      }
    }

    if (text.includes(" / ") && !/(?:^|\s)[A-Da-d][\.\):]\s*/.test(text)) {
      const parts = text.split(" / ").map((p) => p.trim()).filter(Boolean);
      if (
        parts.length >= 3 &&
        !parts[parts.length - 1].endsWith("?") &&
        (parts.length === 4 || parts.length === 5 || /[?:]$/.test(parts[0]))
      ) {
        const labels = ["A", "B", "C", "D"];
        const opts = {};
        for (let i = 0; i < Math.min(4, parts.length - 1); i++) opts[labels[i]] = parts[i + 1];
        return { stem: parts[0], options: opts };
      }
    }

    let filtered = pickLastOptionSeq(
      Array.from(
        text.matchAll(
          /(?:^|[\n\r]+[ \t]*(?:[-•*][ \t]+)?|[ \t]{2,})(?:[\(\[]([A-Da-d])[\)\]][ \t]*|([A-Da-d])(?:[ \t]*[\.\):][ \t]*|[ \t]+[-–—][ \t]+))/g
        )
      )
    );
    if (filtered.length < 2) {
      filtered = pickLastOptionSeq(
        Array.from(text.matchAll(/(?:^|\s)(?:[\(\[]([A-Da-d])[\)\]][ \t]*|([A-Da-d])[ \t]*[\.\):][ \t]*)/g))
      );
    }
    if (filtered.length < 2) {
      filtered = pickLastOptionSeq(
        Array.from(text.matchAll(/(?<![A-Za-z0-9À-ỹ])([A-D])[ \t]*[\.\):][ \t]*/g))
      );
    }
    if (filtered.length < 2) {
      const candSp = pickLastOptionSeq(Array.from(text.matchAll(/(?:^|[\n\r]+)[ \t]*([A-Da-d])[ \t]+(?=\S)/g)));
      if (candSp.length >= 2 && candSp[0].index > 0) {
        filtered = candSp;
      }
    }
    if (filtered.length < 2) {
      const candInSp = pickLastOptionSeq(Array.from(text.matchAll(/(?:^|(?<=[\s?:.!)\]]))[ \t]*([A-Da-d])[ \t]+(?=\S)/g)));
      if (candInSp.length === 4 && candInSp[0].index > 0) {
        filtered = candInSp;
      } else if (candInSp.length === 2 && candInSp[0].index > 0) {
        const v0 = text.slice(candInSp[0].index + candInSp[0][0].length, candInSp[1].index).trim().replace(/[.!?:;]+$/g, "").toLowerCase();
        const v1 = text.slice(candInSp[1].index + candInSp[1][0].length).trim().replace(/[.!?:;]+$/g, "").toLowerCase();
        const tfSet = new Set(["đúng", "sai", "dung", "true", "false", "có", "không", "co", "khong"]);
        if (tfSet.has(v0) && tfSet.has(v1)) {
          filtered = candInSp;
        }
      }
    }

    if (filtered.length >= 2) {
      const stem = text.slice(0, filtered[0].index).trim();
      const opts = {};
      for (let i = 0; i < filtered.length; i++) {
        const m = filtered[i];
        const lbl = (m[1] || m[2]).toUpperCase();
        const start = m.index + m[0].length;
        const end = i + 1 < filtered.length ? filtered[i + 1].index : text.length;
        opts[lbl] = text.slice(start, end).trim();
      }
      return { stem, options: opts };
    }

    return { stem: text, options: {} };
  }

  /* 90S COUNTDOWN TIMER */
  function renderTimer(remaining) {
    const clamped = Math.max(0, remaining);
    els.timerDisplay.textContent = clamped.toFixed(1) + "s";
    els.timerDisplay.classList.remove("timer-warn", "timer-danger");
    if (clamped < 10.0) els.timerDisplay.classList.add("timer-danger");
    else if (clamped < 25.0) els.timerDisplay.classList.add("timer-warn");
  }

  function startTimerIfIdle() {
    if (timerInterval) return;
    timerStartMs = performance.now();
    renderTimer(BUZZER_SECONDS);
    timerInterval = setInterval(() => {
      const rem = BUZZER_SECONDS - (performance.now() - timerStartMs) / 1000.0;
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
    timerStartMs = null;
    renderTimer(BUZZER_SECONDS);
  }

  function updateInputHint() {
    const raw = els.questionInput.value.trim();
    if (!raw) {
      els.parseStatus.textContent = "Gõ đề + xuống dòng A B C D";
      els.parseStatus.classList.remove("parsed-ok");
      els.negationBadge.classList.add("hidden");
      return;
    }
    startTimerIfIdle();
    const parsed = parseRawLocal(raw);
    const keys = Object.keys(parsed.options);
    if (keys.length >= 2) {
      els.parseStatus.textContent = `Đã nhận ${keys.length} phương án (${keys.join(", ")})`;
      els.parseStatus.classList.add("parsed-ok");
    } else {
      els.parseStatus.textContent = "Câu hỏi mở / Đúng-Sai";
      els.parseStatus.classList.remove("parsed-ok");
    }
    els.negationBadge.classList.toggle("hidden", !(keys.length >= 2 && detectNegationLocal(parsed.stem)));
  }

  function setMode(qtype) {
    selectedType = qtype;
    for (const btn of modeButtons) {
      btn.classList.toggle("active", btn.dataset.type === qtype);
    }
  }

  function setBeats(b1, b2, b3) {
    const map = [
      [els.beat1, b1],
      [els.beat2, b2],
      [els.beat3, b3],
    ];
    for (const [el, st] of map) {
      el.classList.remove("beat-active", "beat-done", "beat-err");
      if (st === "active") el.classList.add("beat-active");
      if (st === "done") el.classList.add("beat-done");
      if (st === "err") el.classList.add("beat-err");
    }
  }

  function resolveAnswerOptionPreview(answer) {
    if (!answer) return "";
    const raw = String(answer).trim().toUpperCase();
    if (currentOptionsMap[raw]) return currentOptionsMap[raw];
    const labels = raw.split(/\s*,\s*/).filter((k) => currentOptionsMap[k]);
    if (labels.length >= 2) {
      return labels.map((k) => `${k}: ${currentOptionsMap[k]}`).join(" · ");
    }
    const lowAns = String(answer).trim().toLowerCase().replace(/[\.\!?:;]+$/g, "");
    const tfNorm = lowAns === "dung" ? "đúng" : lowAns;
    for (const [k, v] of Object.entries(currentOptionsMap)) {
      const lowV = String(v || "").trim().toLowerCase().replace(/[\.\!?:;]+$/g, "");
      if (lowV && (lowV === tfNorm || lowV === lowAns)) {
        return `${k}: ${v}`;
      }
    }
    return "";
  }

  function setAnswerCardState(status, answer, conf, agree, gateReasons, probs) {
    els.answerCard.classList.remove("state-idle", "state-green", "state-blue", "state-yellow", "state-red");
    if (status === "GREEN_LOCK") els.answerCard.classList.add("state-green");
    else if (status === "FINAL_LOCK") els.answerCard.classList.add("state-blue");
    else if (status === "YELLOW_VERIFYING") els.answerCard.classList.add("state-yellow");
    else if (status === "NEEDS_HUMAN_REVIEW" || status === "ERROR") els.answerCard.classList.add("state-red");
    else els.answerCard.classList.add("state-idle");

    const statusTextMap = {
      GREEN_LOCK: "Chắc chắn (Chốt nhanh)",
      FINAL_LOCK: "Đã kiểm chứng sâu",
      YELLOW_VERIFYING: "Đang kiểm chứng...",
      NEEDS_HUMAN_REVIEW: "Chốt dự phòng",
      IDLE: "Sẵn sàng",
      ERROR: "Lỗi xử lý",
    };
    els.statusBadge.textContent = statusTextMap[status] || status;

    const isVerifying = status === "YELLOW_VERIFYING";
    let safeAnswer = isVerifying ? null : answer;
    if (!isVerifying && (safeAnswer === null || safeAnswer === undefined || safeAnswer === "") && probs && typeof probs === "object") {
      const pEntries = Object.entries(probs);
      if (pEntries.length) {
        pEntries.sort((a, b) => Number(b[1]) - Number(a[1]));
        safeAnswer = pEntries[0][0];
      }
    }
    const disp =
      safeAnswer === null || safeAnswer === undefined || safeAnswer === ""
        ? status === "NEEDS_HUMAN_REVIEW"
          ? "—"
          : "..."
        : String(safeAnswer);
    els.answerBig.textContent = disp;
    els.answerBig.classList.remove("answer-text-md", "answer-text-sm");
    if (disp.length > 16) els.answerBig.classList.add("answer-text-sm");
    else if (disp.length > 4) els.answerBig.classList.add("answer-text-md");

    const optPreview = isVerifying ? "" : resolveAnswerOptionPreview(safeAnswer);
    if (optPreview && status !== "IDLE" && status !== "ERROR") {
      els.answerOptText.textContent = optPreview;
      els.answerOptText.classList.remove("hidden");
    } else {
      els.answerOptText.textContent = "";
      els.answerOptText.classList.add("hidden");
    }

    const pct = isVerifying ? 0 : Math.max(0, Math.min(100, Math.round((Number(conf) || 0) * 100)));
    els.confPct.textContent = pct + "%";
    els.confFill.style.width = pct + "%";
    if (agree !== undefined && agree !== null) {
      els.agreeVal.textContent = isVerifying ? "—" : String(agree);
    }

    els.gateReasons.textContent =
      Array.isArray(gateReasons) && gateReasons.length ? gateReasons.join(" · ") : "";

    if (isVerifying) {
      els.probsGrid.innerHTML = "";
    } else if (probs && typeof probs === "object") {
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
    } else {
      els.probsGrid.innerHTML = "";
    }
  }

  function renderCitations(citations, highlightTerms) {
    const list = Array.isArray(citations) ? citations : [];
    els.citeCount.textContent = `${list.length} đoạn`;
    if (!list.length) {
      els.evidenceList.innerHTML = '<div class="empty-evidence">Không tìm thấy đoạn trích phù hợp trong giáo trình.</div>';
      return;
    }

    els.evidenceList.innerHTML = list
      .map((c, idx) => {
        const isCard = c.chunk_type === "knowledge_card";
        const isHop2 = Boolean(c.from_hop2);
        const cls = isCard ? "cite-item cite-card" : isHop2 ? "cite-item cite-hop2" : "cite-item";
        const pageStr =
          c.page_start && c.page_end && c.page_end !== c.page_start
            ? `Tr.${c.page_start}–${c.page_end}`
            : c.page_start
            ? `Tr.${c.page_start}`
            : "Tr.?";
        const chStr = c.chapter ? `Chương ${c.chapter}` : "Tổng hợp";
        const secStr = c.section_title ? ` · ${c.section_title}` : "";
        const tag = isHop2 ? " (Bổ sung)" : isCard ? " (Thẻ tóm tắt)" : "";
        const rr = typeof c.rerank_score === "number" ? `${Math.round(c.rerank_score * 100)}%` : "—";
        const bodyHtml = highlightSafe(c.text || c.snippet || "", highlightTerms);

        return `
          <article class="${cls}">
            <div class="cite-meta">
              <span>#${idx + 1} ${escapeHtml(chStr + secStr + tag)}</span>
              <span>
                <span class="cite-page">${escapeHtml(pageStr)}</span>
                <span class="cite-score">${escapeHtml(rr)}</span>
              </span>
            </div>
            <div class="cite-text">${bodyHtml}</div>
          </article>
        `;
      })
      .join("");
  }

  function fmtSec(ms) {
    if (typeof ms !== "number") return "—";
    return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
  }

  function renderTelemetry(tel) {
    if (!tel) return;
    if (tel.retrieval_ms !== undefined) els.mRetrieval.textContent = fmtSec(tel.retrieval_ms);
    if (tel.llm_ms !== undefined) els.mLlm.textContent = fmtSec(tel.llm_ms);
    if (tel.total_ms !== undefined) els.mTotal.textContent = fmtSec(tel.total_ms);
  }

  function resetOutputForNewQuery() {
    setBeats("active", "", "");
    setAnswerCardState("YELLOW_VERIFYING", "...", 0, "—", [], {});
    els.pathBadge.textContent = "Đang tra sách";
    els.qTypeBadge.textContent = QTYPE_LABELS[selectedType] || selectedType;
    els.zeroBBadge.classList.add("hidden");
    els.rerankTop1.textContent = "—";
    els.reasoningCard.classList.add("hidden");
    els.formulaTag.classList.add("hidden");
    els.reasoningBody.textContent = "";
    els.mRetrieval.textContent = "—";
    els.mLlm.textContent = "—";
    els.mTotal.textContent = "—";
  }

  function handleSseEvent(eventName, data) {
    if (eventName === "retrieval") {
      setBeats("done", "active", "");
      if (data.options && Object.keys(data.options).length) {
        currentOptionsMap = data.options;
      }
      els.qTypeBadge.textContent = QTYPE_LABELS[data.question_type] || data.question_type || "—";
      els.negationBadge.classList.toggle("hidden", !(data.is_negation && Object.keys(currentOptionsMap).length >= 2));
      els.zeroBBadge.classList.toggle("hidden", !data.has_0b_injection);
      els.rerankTop1.textContent =
        typeof data.top1_rerank_score === "number" ? `${Math.round(data.top1_rerank_score * 100)}%` : "—";
      renderCitations(data.citations, data.highlight_terms);
      renderTelemetry(data.telemetry);
      els.pathBadge.textContent = data.initial_path === "deep" ? "Tính toán SymPy" : "Luồng nhanh";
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
        els.mLlm.textContent = fmtSec(data.fast_ms);
      }
      return;
    }

    if (eventName === "final") {
      const fb = Number(data.failed_beat || 0);
      if (fb === 1) setBeats("err", "", "");
      else if (fb === 2) setBeats("done", "err", "");
      else if (data.error) setBeats("done", "done", "err");
      else setBeats("done", "done", "done");

      const pathMap = { fast: "Luồng nhanh", deep: "Kiểm chứng sâu", error: "Lỗi" };
      els.pathBadge.textContent = pathMap[data.path_used] || "—";
      els.qTypeBadge.textContent = QTYPE_LABELS[data.question_type] || data.question_type || "—";
      els.negationBadge.classList.toggle("hidden", !(data.is_negation && Object.keys(currentOptionsMap).length >= 2));

      const verifiedProbs =
        data.probs && (data.status === "FINAL_LOCK" || data.status === "GREEN_LOCK")
          ? data.probs
          : null;
      setAnswerCardState(
        data.status || "NEEDS_HUMAN_REVIEW",
        data.answer,
        data.confidence,
        data.agreement,
        data.error ? [data.error] : [],
        verifiedProbs
      );

      if (data.citations && data.citations.length) {
        renderCitations(data.citations, data.highlight_terms);
      }
      renderTelemetry(data.telemetry);

      const dp = data.deep_path || {};
      const ct = dp.calc_trace || {};
      const ce = ct.catalog_exec || {};
      const cer = ce.result || {};
      const fId = dp.formula_id || ct.formula_id || ce.formula_id;
      const compVal = dp.computed_value !== undefined ? dp.computed_value : (ct.computed_value !== undefined ? ct.computed_value : cer.value);
      const compUnit = dp.computed_unit || ct.computed_unit || cer.unit || "";
      const reasoningParts = [];
      if (fId) {
        els.formulaTag.textContent = fId;
        els.formulaTag.classList.remove("hidden");
      }
      if (compVal !== undefined && compVal !== null) {
        reasoningParts.push(`Kết quả SymPy: ${compVal}${compUnit ? " " + compUnit : ""}`);
      }
      if (data.reasoning) reasoningParts.push(String(data.reasoning).trim());
      else if (data.error) reasoningParts.push(String(data.error));

      if (reasoningParts.length) {
        els.reasoningBody.textContent = reasoningParts.join("\n");
        els.reasoningCard.classList.remove("hidden");
      } else {
        els.reasoningCard.classList.add("hidden");
      }
    }
  }

  async function submitQuestion({ stemOnly = false } = {}) {
    const cleanedOnSubmit = normalizePastedQuestionText(els.questionInput.value);
    if (cleanedOnSubmit !== els.questionInput.value) {
      els.questionInput.value = cleanedOnSubmit;
      updateInputHint();
    }
    const rawText = els.questionInput.value.trim();
    if (!rawText) {
      els.questionInput.focus();
      return;
    }

    if (activeController) {
      activeController.abort();
    }
    activeController = new AbortController();

    startTimerIfIdle();
    resetOutputForNewQuery();

    const parsed = parseRawLocal(rawText);
    currentOptionsMap = stemOnly ? {} : parsed.options;

    const payload = {
      raw_text: rawText,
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
        setAnswerCardState("ERROR", "Lỗi", 0, "—", [`HTTP ${resp.status}: ${errTxt.slice(0, 120)}`], {});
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
            if (line.startsWith("event:")) evName = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (dataLines.length) {
            try {
              handleSseEvent(evName, JSON.parse(dataLines.join("\n")));
            } catch (_parseErr) {
              // Bỏ qua khung SSE hỏng
            }
          }
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      setAnswerCardState("ERROR", "Lỗi", 0, "—", [String(err)], {});
    }
  }


  /* === OCR GOOGLE MEET (PADDLEOCR-VL-1.8 OFFLINE) === */
  let activeOcrController = null;
  let lastOcrImageDataUrl = "";
  let ocrBackendEnabled = true;

  function setOcrPanelState(stateCls, badgeText, metaText) {
    if (!els.ocrPanel) return;
    els.ocrPanel.classList.remove("hidden", "ocr-state-loading", "ocr-state-ok", "ocr-state-review", "ocr-state-err");
    if (stateCls) els.ocrPanel.classList.add(stateCls);
    if (els.ocrStatusBadge) els.ocrStatusBadge.textContent = badgeText || "OCR";
    if (els.ocrMetaText) els.ocrMetaText.textContent = metaText || "";
  }

  function clearOcrPanel() {
    if (activeOcrController) {
      activeOcrController.abort();
      activeOcrController = null;
    }
    lastOcrImageDataUrl = "";
    if (els.ocrPanel) els.ocrPanel.classList.add("hidden");
    if (els.ocrThumb) els.ocrThumb.removeAttribute("src");
    if (els.ocrLightbox) els.ocrLightbox.classList.add("hidden");
    if (els.ocrLightboxImg) els.ocrLightboxImg.removeAttribute("src");
    if (els.ocrReviewNote) {
      els.ocrReviewNote.textContent = "";
      els.ocrReviewNote.classList.add("hidden");
    }
    if (els.ocrHighlights) els.ocrHighlights.innerHTML = "";
    if (els.ocrHighlightsWrap) els.ocrHighlightsWrap.classList.add("hidden");
    if (els.ocrFileInput) els.ocrFileInput.value = "";
  }

  function renderOcrHighlights(items) {
    if (!els.ocrHighlights || !els.ocrHighlightsWrap) return;
    if (!Array.isArray(items) || items.length === 0) {
      els.ocrHighlights.innerHTML = "";
      els.ocrHighlightsWrap.classList.add("hidden");
      return;
    }
    els.ocrHighlights.innerHTML = items
      .map((tok) => `<span class="ocr-hl-chip">${escapeHtml(String(tok))}</span>`)
      .join("");
    els.ocrHighlightsWrap.classList.remove("hidden");
  }

  function readBlobAsDataUrl(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => reject(new Error("Không đọc được dữ liệu ảnh từ clipboard/tệp."));
      reader.readAsDataURL(blob);
    });
  }

  async function runImageOcr(imageDataUrl, task = "ocr", engine = "auto") {
    if (!imageDataUrl) return;
    if (activeOcrController) {
      activeOcrController.abort();
    }
    activeOcrController = new AbortController();
    lastOcrImageDataUrl = imageDataUrl;

    startTimerIfIdle();
    if (els.ocrThumb) els.ocrThumb.src = imageDataUrl;
    if (els.ocrLightboxImg) els.ocrLightboxImg.src = imageDataUrl;
    if (els.ocrReviewNote) els.ocrReviewNote.classList.add("hidden");
    renderOcrHighlights([]);

    const taskLabel = task === "table" ? "Bảng" : task === "formula" ? "Công thức" : engine === "vlm" ? "VLM" : "Slide";
    const loadingMeta = engine === "vlm" ? "PaddleOCR-VL BF16..." : "FastOCR (<1s · 0MB VRAM)";
    setOcrPanelState("ocr-state-loading", `Đang đọc OCR (${taskLabel})...`, loadingMeta);

    try {
      const resp = await fetch("/api/ocr", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: imageDataUrl,
          task: task,
          preprocess: true,
          engine: engine,
        }),
        signal: activeOcrController.signal,
      });

      if (!resp.ok) {
        let detail = `HTTP ${resp.status}`;
        try {
          const errJson = await resp.json();
          if (errJson && errJson.detail) detail = String(errJson.detail);
        } catch (_e) {}
        throw new Error(detail);
      }

      const data = await resp.json();
      const formatted = String(data.formatted_input || data.normalized_text || "").trim();
      if (formatted) {
        els.questionInput.value = formatted;
        updateInputHint();
      }

      const tel = data.telemetry || {};
      const secText = tel.total_ms ? `${(Number(tel.total_ms) / 1000).toFixed(2)}s` : "";
      const devTag = tel.cpu_fallback ? "CPU-safe" : String(tel.device || "").toUpperCase();
      const engTag = tel.engine && String(tel.engine).includes("paddle") ? "VLM" : "FastOCR";
      const metaSummary = [engTag, secText, devTag].filter(Boolean).join(" · ");

      renderOcrHighlights(data.highlights || []);

      const isSafe = Boolean(data.auto_solve_safe);
      const canAutoSolve = isSafe && (!els.autoOcrToggle || els.autoOcrToggle.checked);
      if (data.is_calculation && data.question_type === "calculation" && (selectedType === "multi_choice" || selectedType === "true_false")) {
        setMode("auto");
      }

      if (isSafe) {
        setOcrPanelState(
          "ocr-state-ok",
          canAutoSolve ? "OCR sạch · Đang tự động chốt" : "OCR sạch · Sẵn sàng",
          metaSummary
        );
        if (els.ocrReviewNote) els.ocrReviewNote.classList.add("hidden");
        if (canAutoSolve && formatted.length >= 6) {
          submitQuestion({ stemOnly: false });
        } else {
          els.questionInput.focus();
        }
      } else {
        const reason = String(
          data.review_reason ||
            (Array.isArray(data.warnings) && data.warnings.length
              ? data.warnings.join(" ")
              : "Liếc nhanh các số liệu tô sáng với ảnh gốc rồi bấm Ctrl+Enter.")
        );
        setOcrPanelState(
          "ocr-state-review",
          data.is_calculation ? "Bài tính toán · Liếc số 1s rồi Ctrl+Enter" : "Cần kiểm tra nhanh · Ctrl+Enter",
          metaSummary
        );
        if (els.ocrReviewNote) {
          els.ocrReviewNote.textContent = reason;
          els.ocrReviewNote.classList.remove("hidden");
        }
        setAnswerCardState(
          "NEEDS_HUMAN_REVIEW",
          "Ctrl+Enter",
          0,
          "Đã đọc xong OCR",
          [reason + " (Bấm Ctrl+Enter hoặc nút Chốt đáp án để giải ngay.)"],
          {}
        );
        els.questionInput.focus();
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      setOcrPanelState("ocr-state-err", "Lỗi OCR", String(err.message || err));
      if (els.ocrReviewNote) {
        els.ocrReviewNote.textContent = `Không đọc được ảnh: ${String(err.message || err)}`;
        els.ocrReviewNote.classList.remove("hidden");
      }
    } finally {
      activeOcrController = null;
    }
  }

  async function handleImageBlob(blob, task = "ocr") {
    if (!blob) return;
    if (!ocrBackendEnabled) {
      setOcrPanelState("ocr-state-err", "OCR chưa bật", "Kiểm tra models/ocr");
      return;
    }
    try {
      const dataUrl = await readBlobAsDataUrl(blob);
      await runImageOcr(dataUrl, task);
    } catch (err) {
      setOcrPanelState("ocr-state-err", "Lỗi đọc ảnh", String(err.message || err));
    }
  }

  function extractImageFromClipboard(clipboardData) {
    if (!clipboardData) return null;
    const items = clipboardData.items || [];
    for (let i = 0; i < items.length; i++) {
      if (items[i] && items[i].type && items[i].type.startsWith("image/")) {
        return items[i].getAsFile();
      }
    }
    const files = clipboardData.files || [];
    for (let i = 0; i < files.length; i++) {
      if (files[i] && files[i].type && files[i].type.startsWith("image/")) {
        return files[i];
      }
    }
    return null;
  }

  function clearAll() {
    if (activeController) {
      activeController.abort();
      activeController = null;
    }
    clearOcrPanel();
    els.questionInput.value = "";
    currentOptionsMap = {};
    updateInputHint();
    resetTimerStatic();
    setBeats("", "", "");
    setAnswerCardState("IDLE", "—", 0, "—", [], {});
    els.pathBadge.textContent = "—";
    els.qTypeBadge.textContent = "—";
    els.zeroBBadge.classList.add("hidden");
    els.rerankTop1.textContent = "—";
    els.reasoningCard.classList.add("hidden");
    els.citeCount.textContent = "0 đoạn";
    els.evidenceList.innerHTML =
      '<div class="empty-evidence">Nhập đề bên trái rồi bấm <strong>Ctrl+Enter</strong> để chốt đáp án, hoặc <strong>Shift+Enter</strong> để tra nhanh đoạn giáo trình gốc.</div>';
    els.mRetrieval.textContent = "—";
    els.mLlm.textContent = "—";
    els.mTotal.textContent = "—";
    els.questionInput.focus();
  }

  async function pollHealth() {
    try {
      const resp = await fetch("/health", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const h = await resp.json();
      if (h.status === "ok" && h.models_loaded) {
        const isMock = String(h.llm_backend || "").toLowerCase() === "mock";
        ocrBackendEnabled = h.ocr_enabled !== false;
        const ocrSuffix = h.ocr_enabled ? " · OCR" : "";
        els.healthBadge.textContent = isMock
          ? `Chế độ kiểm thử (Mock)${ocrSuffix}`
          : `Sẵn sàng · Offline${ocrSuffix}`;
        els.healthBadge.className = isMock ? "health-badge badge-init" : "health-badge badge-ok";
      } else {
        els.healthBadge.textContent = "Đang khởi động mô hình...";
        els.healthBadge.className = "health-badge badge-init";
      }
    } catch (_err) {
      els.healthBadge.textContent = "Mất kết nối máy chủ";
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

  els.abbrHelpBtn.addEventListener("click", () => {
    els.abbrCheatSheet.classList.toggle("hidden");
  });

  els.sendBtn.addEventListener("click", () => submitQuestion({ stemOnly: false }));
  els.stemOnlyBtn.addEventListener("click", () => submitQuestion({ stemOnly: true }));
  els.clearBtn.addEventListener("click", clearAll);
  els.resetTimerBtn.addEventListener("click", resetTimerStatic);

  els.questionInput.addEventListener("input", updateInputHint);
  els.questionInput.addEventListener("keydown", (e) => {
    if (e.key === " ") {
      if (tryExpandAbbreviation(els.questionInput)) {
        e.preventDefault();
        updateInputHint();
        return;
      }
    }
    if (e.key === "Enter") {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        submitQuestion({ stemOnly: false });
      } else if (e.shiftKey) {
        e.preventDefault();
        submitQuestion({ stemOnly: true });
      }
    }
  });

  function normalizePastedQuestionText(raw) {
    let s = String(raw || "");
    if (!s) return s;
    const hasLatex = /\$|\\text\b|\\mu\b|\\approx\b|\\times\b|\\frac\b|\\tau\b|\\eta\b|\\Omega\b|\\[()\[\]]/.test(s);
    const hasGluedOpts = /(?:[?.;$)%0-9]|µs|Ω)\s*[A-F][\.\)]\s/.test(s) && /A[\.\)]\s/.test(s) && /B[\.\)]\s/.test(s);
    if (!hasLatex && !hasGluedOpts) return s;

    // 1. Tách các đáp án A./B./C./D. hoặc A)/B)/C)/D) bị dính liền thành từng dòng riêng TRƯỚC khi gỡ dấu $
    if (/A[\.\)]\s/.test(s) && /B[\.\)]\s/.test(s)) {
      s = s.replace(/([?.;$)%0-9])([A-F][\.\)]\s)/g, "$1\n$2");
      s = s.replace(/(?<![A-Za-zÀ-ỹ])(µs|μs|Ω|bit|byte|ms|us|ns|Hz|kHz|MHz|kbit\/s|Mbit\/s|dB|m|km)([A-F][\.\)]\s)/gi, "$1\n$2");
    }

    // 2. Dọn sạch ký hiệu LaTeX copy từ web/PDF thành chữ & ký hiệu toán chuẩn dễ đọc
    if (hasLatex) {
      for (let i = 0; i < 3; i++) {
        s = s.replace(/\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}/g, "$1");
        s = s.replace(/\\text\s*\(([^()]*)\)/g, "$1");
      }
      s = s.replace(/\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}/g, "($1)/($2)");
      s = s.replace(/\\mu\s*s\b/g, "µs");
      s = s.replace(/\\mu\s*m\b/g, "µm");
      s = s.replace(/\\mu\s*W\b/g, "µW");
      s = s.replace(/\\mu(?![A-Za-z])/g, "µ");
      s = s.replace(/\\approx(?![A-Za-z])/g, "≈");
      s = s.replace(/\\sim(?![A-Za-z])/g, "≈");
      s = s.replace(/\\times(?![A-Za-z])/g, "×");
      s = s.replace(/\\cdot(?![A-Za-z])/g, "·");
      s = s.replace(/\\pm(?![A-Za-z])/g, "±");
      s = s.replace(/\\leq?(?![A-Za-z])/g, "≤");
      s = s.replace(/\\geq?(?![A-Za-z])/g, "≥");
      s = s.replace(/\\neq(?![A-Za-z])/g, "≠");
      s = s.replace(/\\(?:to|rightarrow)(?![A-Za-z])/g, "→");
      s = s.replace(/\\Rightarrow(?![A-Za-z])/g, "⇒");
      s = s.replace(/\\tau(?![A-Za-z])/g, "τ");
      s = s.replace(/\\eta(?![A-Za-z])/g, "η");
      s = s.replace(/\\Omega(?![A-Za-z])/g, "Ω");
      s = s.replace(/\\(?:varepsilon|epsilon)(?![A-Za-z])/g, "ε");
      s = s.replace(/\\Delta(?![A-Za-z])/g, "Δ");
      s = s.replace(/\\alpha(?![A-Za-z])/g, "α");
      s = s.replace(/\\beta(?![A-Za-z])/g, "β");
      s = s.replace(/\\log_\{?\s*2\s*\}?/g, "log2");
      s = s.replace(/\\log_\{?\s*10\s*\}?/g, "log10");
      s = s.replace(/\\(?:q?quad|,|;|:|!)/g, " ");
      s = s.replace(/\\_/g, "_");
      s = s.replace(/\\%/g, "%");
      s = s.replace(/\^\{\s*([+-]?\d+(?:[.,]\d+)?|[A-Za-z])\s*\}/g, "^$1");
      s = s.replace(/_\{\s*([A-Za-z0-9.,_]+)\s*\}/g, "_$1");
      s = s.replace(/\$\$|\$|\\\(|\\\)|\\\[|\\\]/g, "");
      s = s.replace(/µ\s+s\b/g, "µs");
    }

    // 3. Gom khoảng trắng thừa trên từng dòng nhưng giữ nguyên xuống dòng
    s = s
      .split(/\r?\n/)
      .map((line) => line.replace(/[ \t]{2,}/g, " ").trim())
      .join("\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
    return s;
  }

  els.questionInput.addEventListener("paste", (e) => {
    const imgFile = extractImageFromClipboard(e.clipboardData);
    if (imgFile) {
      e.preventDefault();
      e.stopPropagation();
      handleImageBlob(imgFile, "ocr");
      return;
    }
    setTimeout(() => {
      const cleaned = normalizePastedQuestionText(els.questionInput.value);
      if (cleaned !== els.questionInput.value) {
        els.questionInput.value = cleaned;
      }
      updateInputHint();
      if (els.autoPasteToggle.checked && els.questionInput.value.trim().length >= 6) {
        submitQuestion({ stemOnly: false });
      }
    }, 30);
  });

  // Cho phép bấm Ctrl+V dán ảnh chụp Google Meet ở BẤT KỲ đâu trên trang (không cần click trước vào textarea)
  document.addEventListener("paste", (e) => {
    if (e.target === els.questionInput) return;
    const imgFile = extractImageFromClipboard(e.clipboardData);
    if (imgFile) {
      e.preventDefault();
      handleImageBlob(imgFile, "ocr");
    }
  });

  if (els.ocrPickBtn && els.ocrFileInput) {
    els.ocrPickBtn.addEventListener("click", () => els.ocrFileInput.click());
    els.ocrFileInput.addEventListener("change", () => {
      const f = els.ocrFileInput.files && els.ocrFileInput.files[0];
      if (f) handleImageBlob(f, "ocr");
    });
  }

  if (els.ocrRerunVlmBtn) {
    els.ocrRerunVlmBtn.addEventListener("click", () => {
      if (lastOcrImageDataUrl) runImageOcr(lastOcrImageDataUrl, "ocr", "vlm");
    });
  }
  if (els.ocrRerunTableBtn) {
    els.ocrRerunTableBtn.addEventListener("click", () => {
      if (lastOcrImageDataUrl) runImageOcr(lastOcrImageDataUrl, "table", "vlm");
    });
  }
  if (els.ocrRerunFormulaBtn) {
    els.ocrRerunFormulaBtn.addEventListener("click", () => {
      if (lastOcrImageDataUrl) runImageOcr(lastOcrImageDataUrl, "formula", "vlm");
    });
  }
  if (els.ocrCloseBtn) {
    els.ocrCloseBtn.addEventListener("click", clearOcrPanel);
  }
  if (els.ocrThumbBtn && els.ocrLightbox) {
    els.ocrThumbBtn.addEventListener("click", () => {
      if (lastOcrImageDataUrl) els.ocrLightbox.classList.remove("hidden");
    });
  }
  if (els.ocrLightbox && els.ocrLightboxClose) {
    els.ocrLightboxClose.addEventListener("click", () => els.ocrLightbox.classList.add("hidden"));
    els.ocrLightbox.addEventListener("click", (e) => {
      if (e.target === els.ocrLightbox) els.ocrLightbox.classList.add("hidden");
    });
  }

  const leftPaneEl = document.querySelector(".left-pane");
  if (leftPaneEl) {
    leftPaneEl.addEventListener("dragover", (e) => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
        e.preventDefault();
        leftPaneEl.classList.add("ocr-dragover");
      }
    });
    leftPaneEl.addEventListener("dragleave", () => leftPaneEl.classList.remove("ocr-dragover"));
    leftPaneEl.addEventListener("drop", (e) => {
      leftPaneEl.classList.remove("ocr-dragover");
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length > 0 && files[0].type.startsWith("image/")) {
        e.preventDefault();
        handleImageBlob(files[0], "ocr");
      }
    });
  }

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
      if (els.ocrLightbox && !els.ocrLightbox.classList.contains("hidden")) {
        els.ocrLightbox.classList.add("hidden");
      } else {
        clearAll();
      }
    }
  });

  /* BOOT */
  resetTimerStatic();
  pollHealth();
  setInterval(pollHealth, 5000);
})();
