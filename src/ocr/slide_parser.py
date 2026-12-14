r"""src/ocr/slide_parser.py — Bộ tách bố cục & chuẩn hóa LaTeX 0B cho đầu ra PaddleOCR-VL-1.8."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any

from src.generation.formulas_catalog import _normalize_decimal_spaces
from src.generation.router import route_question

_VI_VOWEL_CHARS = "aăâeêioôơuưyàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
_VI_DIAC_RE = re.compile(r"[àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵđĐăâêôơưĂÂÊÔƠƯ]")
_VI_VOWEL_GRP_RE = re.compile(rf"[{_VI_VOWEL_CHARS}]+")
_VI_SYLLABLES_CACHE: dict[str, int] | None = None


def _get_vi_syllables() -> dict[str, int]:
    global _VI_SYLLABLES_CACHE
    if _VI_SYLLABLES_CACHE is None:
        p = Path(__file__).resolve().parents[2] / "data" / "processed" / "vi_syllables.json"
        if p.exists():
            try:
                _VI_SYLLABLES_CACHE = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                _VI_SYLLABLES_CACHE = {}
        else:
            _VI_SYLLABLES_CACHE = {}
    return _VI_SYLLABLES_CACHE


def split_glued_vi_tokens(text: str) -> str:
    """Tách từ tiếng Việt bị Tesseract dán liền ('Chukỳbit' -> 'Chu kỳ bit', 'Viphạmvìcáckhối' -> 'Vi phạm vì các khối')."""
    if not text:
        return ""
    syls = _get_vi_syllables()
    if not syls:
        return text

    def _split_one(m: re.Match[str]) -> str:
        tok = m.group(0)
        low = tok.lower()
        if len(tok) < 4 or not _VI_DIAC_RE.search(tok):
            return tok
        if low in ("kilômét", "miligiây", "béla", "lipták"):
            return tok
        core = re.sub(r"^(?:qu|gi)(?=[" + _VI_VOWEL_CHARS + "])", "", low)
        if len(_VI_VOWEL_GRP_RE.findall(core)) < 2:
            return tok
        n = len(low)
        dp: list[tuple[float, list[tuple[int, int]]] | None] = [None] * (n + 1)
        dp[0] = (0.0, [])
        for i in range(n):
            cur = dp[i]
            if cur is None:
                continue
            sc, parts = cur
            for j in range(i + 2, min(n + 1, i + 8)):
                sub = low[i:j]
                freq = syls.get(sub)
                if freq:
                    nxt_sc = sc - 10.0 + math.log(freq + 1.0)
                    if dp[j] is None or nxt_sc > dp[j][0]:
                        dp[j] = (nxt_sc, parts + [(i, j)])
            # Hỗ trợ các âm tiết 1 chữ cái đứng đầu/cuối nếu nằm trong tập chuẩn (ý, ở, ô, à)
            if i + 1 <= n and low[i : i + 1] in syls:
                freq1 = syls[low[i : i + 1]]
                nxt_sc = sc - 10.0 + math.log(freq1 + 1.0)
                if dp[i + 1] is None or nxt_sc > dp[i + 1][0]:
                    dp[i + 1] = (nxt_sc, parts + [(i, i + 1)])
        best = dp[n]
        if best is None or len(best[1]) < 2:
            return tok
        return " ".join(tok[a:b] for a, b in best[1])

    return re.sub(r"[A-Za-zÀ-ỹ]{4,}", _split_one, text)

# Khớp nhãn phương án ở đầu dòng HOẶC đứng giữa dòng sau khoảng trắng (cho layout 2 cột: "A. ... B. ...")
_OPT_INLINE_RE = re.compile(
    r"(?:^|(?<=\s))(?:\(([A-F])\)|([A-F])[\.\)])(?=\s+\S)"
)

_HEADER_BANNER_RE = re.compile(
    r"^\s*(?:C[ÂẦ]U\s+HỎI\s+(?:TÍNH\s+TOÁN|LÝ\s+THUYẾT|TRẮC\s+NGHIỆM|ĐÚNG\s*/?\s*SAI)\b[^\n]*|ĐÚNG\s+HAY\s+SAI\s*\??)\s*$",
    re.IGNORECASE,
)

_QNUM_PREFIX_RE = re.compile(r"^\s*(?:Câu|Bài|Question)\s*\d+\s*[:\.\-]\s*", re.IGNORECASE)

_HIGHLIGHT_RE = re.compile(
    r"(?:"
    r"\b(?:[nmlvCpBERdTfη]|T_[A-Za-z0-9]+|v_[A-Za-z0-9]+|R_[A-Za-z0-9]+|V_[A-Za-z0-9]+|e_[A-Za-z0-9]+|d_min|n_min|t[13]\.5)\s*[=≈≤≥<>]\s*(?:[^\s;:\)\]]|,(?=\d))+(?:\s*(?:kbit/s|Mbit/s|bit/s|bps|kBd|MBd|Bd|Baud|kHz|MHz|Hz|µs|us|ms|s|km|m|mm|bit|byte|dB|%|m/s|V|mA|Ω))?"
    r"|(?<![A-Za-zÀ-ỹ0-9.,])-?\d+(?:[.,]\d+)?\s*(?:\*\s*10\^[\-\+]?\d+|×\s*10\^[\-\+]?\d+|e[\-\+]?\d+)"
    r"|\b10\^[\-\+]?\d+"
    r"|(?<![A-Za-zÀ-ỹ0-9.,])-?\d+(?:[.,]\d+)?\s*(?:kbit/s|Mbit/s|Gbit/s|bit/s|bps|kBd|MBd|Bd|kBaud|Baud|kHz|MHz|GHz|Hz|µs|us|ms|µm|km|m/s|dB/100m|dB/km|dB|%|bit|byte|octet|VDC|VAC|mW|µW|mA|µA|Ω|Ohm|UL|(?-i:[mWV]))(?![a-zA-ZÀ-ỹ0-9_])"
    r")",
    re.IGNORECASE,
)


def _html_tables_to_text(text: str) -> str:
    """Chuyển bảng HTML từ PaddleOCR-VL (<table><tr><td>...) sang dòng văn bản ngăn bằng |."""
    if "<table" not in text.lower() and "<tr" not in text.lower():
        return text

    def _conv_table(m: re.Match[str]) -> str:
        tbl_html = m.group(0)
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tbl_html, flags=re.IGNORECASE | re.DOTALL)
        out_rows: list[str] = []
        for row_html in rows:
            cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row_html, flags=re.IGNORECASE | re.DOTALL)
            clean_cells = [
                re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()
                for c in cells
            ]
            clean_cells = [c for c in clean_cells if c]
            if clean_cells:
                out_rows.append(" | ".join(clean_cells))
        return "\n" + "\n".join(out_rows) + "\n" if out_rows else ""

    s = re.sub(r"<table[^>]*>.*?</table>", _conv_table, text, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"</?(?:thead|tbody|tfoot|tr|td|th|div|span|p|br)\b[^>]*>", " ", s, flags=re.IGNORECASE)
    return html.unescape(s)


def _replace_latex_fracs(text: str) -> str:
    """Chuyển \\frac{a}{b} (kể cả lồng nhiều cấp) thành (a)/(b)."""
    pat = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    prev = None
    cur = text
    for _ in range(5):
        if cur == prev:
            break
        prev = cur
        cur = pat.sub(r"(\1)/(\2)", cur)
    return cur


def normalize_ocr_math_text(raw_text: str) -> str:
    """Chuẩn hóa văn bản + công thức LaTeX + bảng HTML từ PaddleOCR-VL-1.8 về dạng sạch cho RAG & 0B SymPy."""
    if not raw_text:
        return ""

    s = unicodedata.normalize("NFC", str(raw_text))
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _html_tables_to_text(s)
    s = re.sub(r"\s*[tT]?Lo[Tt]r[rniì]nh[_\s\.\-©®]*R[Aa]G[^\n]*", "", s)
    s = re.sub(r"\s*[A-Za-zÀ-ỹ0-9_©®\.\-]{0,16}A[Il1]4[Il1]ndustry[^\n]*", "", s)
    s = re.sub(r"\s*\b(?:Data|Sample|De|Bo)?[-_\s]*A[Il1]4[Il1][-_\s]*Hackathon(?:\.pdf)?\b[^\n]*", "", s, flags=re.IGNORECASE)

    # Gỡ đánh dấu đậm/nghiêng Markdown quanh nhãn phương án hoặc chữ (**A.** -> A., - A. -> A.)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"(?m)^\s*(?:[-*•●○◦▪▫–—]|o\.)\s*(?=(?:\([A-F]\)|[A-F][\.\)]))", "", s)

    # 0. Tách dứt điểm cụm bullet/ngăn cách LaTeX dính nhãn phương án (6400 m \circ\quadB. -> 6400 m\nB.)
    s = re.sub(r"(?:\\circ|\\bullet|\\cdot|[•○●])\s*\\q?quad\s*(?=[A-F][\.\)])", "\n", s)
    s = re.sub(r"\\q?quad\s*(?=[A-F][\.\)])", "\n", s)
    s = re.sub(r"(?:\\circ|\\bullet)\s*(?=[A-F][\.\)])", "\n", s)

    # 1. Gỡ dấu bọc LaTeX \( ... \), \[ ... \], $$ ... $$, $ ... $
    s = re.sub(r"\\\(\s*(.*?)\s*\\\)", r"\1", s, flags=re.DOTALL)
    s = re.sub(r"\\\[\s*(.*?)\s*\\\]", r"\1", s, flags=re.DOTALL)
    s = re.sub(r"\$\$\s*(.*?)\s*\$\$", r"\1", s, flags=re.DOTALL)
    s = re.sub(r"(?<!\\)\$\s*([^$\n]+?)\s*(?<!\\)\$", r"\1", s)

    # 2. Chuyển các lệnh bọc chữ & số mũ/chỉ số dưới TRƯỚC khi hạ phân số \frac{...}{...} (để \frac{m(1-p)^{n}}{n} không còn ngoặc nhọn lồng bên trong)
    for _ in range(3):
        s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname|rm|bf)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(
        r"\^\{\s*([^{}]+?)\s*\}",
        lambda m: f"^{m.group(1)}" if len(m.group(1)) <= 4 and " " not in m.group(1) else f"^({m.group(1)})",
        s,
    )
    s = re.sub(r"_\{\s*([^{}]+?)\s*\}", r"_\1", s)
    s = re.sub(r"\s*\{\}\s*([\^_])", r"\1", s)
    s = _replace_latex_fracs(s)
    s = re.sub(r"\\sqrt\s*\{\s*([^{}]+?)\s*\}", r"√(\1)", s)
    replacements = [
        (r"\\mu\s*s\b", "µs"),
        (r"\\mu\s*m\b", "µm"),
        (r"\\mu\s*W\b", "µW"),
        (r"\\mu\s*A\b", "µA"),
        (r"\\mu(?![a-zA-Z])", "µ"),
        (r"\\times(?=\s*[\d\-\+A-Za-z\(]|$)", "*"),
        (r"\\cdot(?=\s*[\d\-\+A-Za-z\(]|$)", "*"),
        (r"\\approx(?=\s*[\d\-\+±A-Za-zηµ]|$)", " ≈ "),
        (r"\\sim(?=\s*[\d\-\+±A-Za-zη]|$)", " ≈ "),
        (r"\\leq?(?=\s*[\d\-\+A-Za-z]|$)", " <= "),
        (r"\\geq?(?=\s*[\d\-\+A-Za-z]|$)", " >= "),
        (r"\\neq?(?=\s*[\d\-\+A-Za-z]|$)", " != "),
        (r"\\pm(?=\s*[\dA-Za-z]|$)", "±"),
        (r"\\eta(?![a-zA-Z])", "η"),
        (r"\\varepsilon(?![a-zA-Z])", "ε"),
        (r"\\epsilon(?![a-zA-Z])", "ε"),
        (r"\\Omega(?![a-zA-Z])", "Ω"),
        (r"\\omega(?![a-zA-Z])", "ω"),
        (r"\\lambda(?![a-zA-Z])", "λ"),
        (r"\\tau(?![a-zA-Z])", "τ"),
        (r"\\pi(?![a-zA-Z])", "pi"),
        (r"\\min\b", "min"),
        (r"\\max\b", "max"),
        (r"\\log_2\b", "log2"),
        (r"\\log_\{2\}", "log2"),
        (r"\\log\b", "log"),
        (r"\\%", "%"),
        (r"\\,", " "),
        (r"\\;", " "),
        (r"\\:", " "),
        (r"\\!", ""),
        (r"\\q?quad", " "),
        (r"\\circ", " "),
        (r"\\left\b", ""),
        (r"\\right\b", ""),
        (r"\\_", "_"),
        (r"(?:^|(?<=\s))∃\.(?=\s)", "\nB."),
        (r"\\ ", " "),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    s = re.sub(r"([=≈<>≤≥!]=?)\s+", r"\1 ", s)

    # 3. Quét lại số mũ/chỉ số dưới & phân số lần 2 phòng trường hợp sau khi gỡ lệnh LaTeX mới lộ ngoặc nhọn
    s = re.sub(
        r"\^\{\s*([^{}]+?)\s*\}",
        lambda m: f"^{m.group(1)}" if len(m.group(1)) <= 4 and " " not in m.group(1) else f"^({m.group(1)})",
        s,
    )
    s = re.sub(r"_\{\s*([^{}]+?)\s*\}", r"_\1", s)
    s = _replace_latex_fracs(s)

    # 4. Chuẩn hóa dấu nhân & dấu trừ Unicode
    s = s.replace("×", "*").replace("−", "-")
    s = re.sub(r"\b([1-9])\s*[xX]\s*(10\^[\-\+]?\d+)", r"\1*\2", s)
    s = re.sub(r"\b[Vv]_?[Pp]\s*([~=≈])", lambda m: f"v_p {'≈' if m.group(1) != '=' else '='}", s)
    s = re.sub(
        r"((?:v_?p|lan\s+truyền|tốc\s+độ)[^.\n]{0,40}\b[23])\s*[*xX]+\s*10\s*(m/s|mis)\b",
        r"\1*10^8 m/s",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\s*\*\s*", "*", s)
    s = re.sub(r"([a-zA-ZÀ-ỹ]{2,})\*([a-zA-ZÀ-ỹ]{2,})", r"\1 * \2", s)

    # Sửa an toàn chữ l thường bị OCR đọc thành I hoa KHI đi ngay sau cụm chỉ chiều dài + đơn vị m/km
    s = re.sub(
        r"((?:cáp|dây|đoạn|chiều\s+dài|khoảng\s+cách)\s+(?:dài\s+)?)\bI(\s*=\s*\d+(?:[.,]\d+)?\s*(?:k?m)\b)",
        r"\1l\2",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\bkblt/s\b", "kbit/s", s, flags=re.IGNORECASE)
    s = re.sub(r"\bMblt/s\b", "Mbit/s", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*(?:u|U|H|μ|µ|w|W|y|Y|z|Z)\s*[sS]{1,2}\b", r"\1 µs", s)
    s = re.sub(r"\b(\d{1,3})\s+(\d{3})(?=\s*(?:bit/s|bps|kbit/s|baud|hz)\b)", r"\1\2", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*(?:zs|ys|ws)(?=(?:xuống|lên|còn|và)\b)", r"\1 µs ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b1[lI]{2}(?:[g9]\s*(?:us|µs)?|\s+(?:us|µs))(?=\s|$|\))", "111 µs", s, flags=re.IGNORECASE)
    if re.search(r"ms|µs|bit|mbit/s|kbit/s|thời\s+gian|t_s|t_b", s, re.IGNORECASE):
        s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*/\s*s(?=\s*\(|\s|$|[,\.;\)])", r"\1 µs", s)
    s = re.sub(r"\b(?:theo|bằng|đơn\s+vị|tính)\s+(?:jus|pus)\b", lambda m: m.group(0).rsplit(" ", 1)[0] + " µs", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([Vv])i(?=\s+(?:tốc|đối|khi|số|vậy|thế|sao))", lambda m: ("Vì" if m.group(1) == "V" else "vì"), s)
    s = re.sub(r"\b([Vv])ì?(tốc|khi|đối)\b", lambda m: ("Vì " if m.group(1) == "V" else "vì ") + m.group(2), s)
    s = re.sub(r"\b([Vv])i(khi|tốc|vậy|thế|sao|nhiều|số|đối|nếu|cần|các)\b", r"Vì \2", s)
    s = re.sub(r"\b(AS-i|CAN|PROFIBUS(?:-DP|-PA|-FMS)?|MODBUS|INTERBUS|RS-\d+)(là|và|có|chỉ|cho|dùng|khi|nếu|tối)\b", r"\1 \2", s)
    s = re.sub(r"\bt6c\s+độ\b", "tốc độ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bchan\s+lẻ\b", "chẵn lẻ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bvan\s+là\b", "vẫn là", s, flags=re.IGNORECASE)
    s = re.sub(r"\bChuyén\b", "Chuyển", s)
    s = re.sub(r"\bTrén\b", "Trên", s)
    s = re.sub(r"\bVéi\b", "Với", s)
    s = re.sub(r"\bm6\s+hình\b", "mô hình", s, flags=re.IGNORECASE)
    s = re.sub(r"\bđường\s+truyén\b", "đường truyền", s, flags=re.IGNORECASE)
    s = re.sub(r"\bEEx\s+1([ab])(/i[ab])?\b", lambda m: f"EEx i{m.group(1)}{m.group(2) or ''}", s)
    s = re.sub(r"\bCAN\s*2\.@([AB])\b", r"CAN 2.0\1", s)
    s = re.sub(r"\b[Vv]21\b", "v2.1", s)
    s = re.sub(r"\bGi[đd][iỉ]\s+h[aạ]n\b", "Giới hạn", s)
    s = re.sub(r"\btu\s+phát\s+tự\s+do\b", "tự phát tự do", s, flags=re.IGNORECASE)
    s = re.sub(r"\bHỏituầ[ẩa]ntự\b|\bHỏi\s*tuầ[ẩa]n\s*tự\b", "Hỏi tuần tự", s)
    s = re.sub(r"\bCh[iỉ]ap\s+dụng\b", "Chỉ áp dụng", s)
    s = split_glued_vi_tokens(s)
    if re.search(r"chu\s+kỳ\s+bit|thời\s+gian\s+bit|lan\s+truyền|1\s*/\s*v|\bt_?b\b", s, re.IGNORECASE):
        s = re.sub(r"\b(?:7p|7z|7n|7g|7y|7I|7l|Tg|Tp|Ty|TI|Tl|T1|Tz)\b", "T_B", s)
        s = re.sub(r"\bChuk[yỳ]\s*bit\b", "Chu kỳ bit", s, flags=re.IGNORECASE)
        s = re.sub(r"\bbit\s*[øu](?=[,\.;:\s=])", "bit v", s)
        s = re.sub(r"\b7s\b", "T_S", s)
    if re.search(r"nyquist|dung\s+lượng\s+kênh", s, re.IGNORECASE):
        s = re.sub(r"\(\s*[CƠơc]{1,2}\s*=\s*2\s*[B7]\s*log[,\s_2]*(?:1?([MxX]))\s*\)", lambda m: f"(C = 2B log2 {'M' if m.group(1).upper()=='M' else m.group(1)})", s)
        s = re.sub(r"\blog[,\s_]+([2M])\b", r"log2 \1", s)
        s = re.sub(r"(số\s+mức\s+tín\s+hiệu)\s+(?:1[⁄/]?|IV|/V|\}[/\.]*)(?=\s*[\.\?!,;]|$)", r"\1 M", s, flags=re.IGNORECASE)
    if re.search(r"hiệu\s+suất|thông\s+lượng|kbit/s|mbit/s", s, re.IGNORECASE):
        s = re.sub(r"\(\s*(?:7{1,2}[\)\}]?|n|r\)|l)\s*,\s*(?:R(?:e[egftw]{1,3}|et[efr]?|ef+)|Fe)\s*\)", "(η, R_eff)", s)
        s = re.sub(r"(?<=\d%)([Vv][àa])\b", " và", s)
        s = re.sub(r"\bva(?=\s+(?:R_eff|η))", "và", s)
        s = re.sub(
            r"(?:(?<=^)|(?<=\s))([B-F])(?:72|7z|7J|r\))(?=\d{1,3}[.,]\d+\s*%)",
            r"\n\1. η ≈ ",
            s,
        )
        s = re.sub(
            r"(?m)^([A-F]\.\s*)(?:r\)[\)~>%cze\^]*|7[Jjlz\)]|n|X)\s*[~≈%&>=cze\^]{0,4}\s*(?=\d+(?:[.,]\d+)?\s*%)",
            r"\1η ≈ ",
            s,
        )
        s = re.sub(r"\b(?:Rete|Rese|Rett|Retr|Rew|Ree|Reg|Rege)\s*([~=≈&>+©])\s*", "R_eff ≈ ", s)
        s = re.sub(r"\b(?:Rete|Rese|Rett|Retr|Rew|Ree|Reg|Rege)(?=\s+\d+(?:[.,]\d+)?\s*(?:kbit/s|Mbit/s))", "R_eff ≈ ", s)
        s = re.sub(r"\b(?:Ben)(?=\s*[>~=≈&©]\s*\d)", "R_eff", s)
    s = re.sub(r"(?<=[\d%])\s+v\s+a\s+(?=[A-Za-zηµ])", " và ", s)
    s = re.sub(r"\bb\s+sung\s+thêm\b|(?<!bổ\s)\bsung\s+thêm\b", "bổ sung thêm", s, flags=re.IGNORECASE)
    s = re.sub(r"\bẢp\s+dụng\b", "Áp dụng", s)
    s = re.sub(r"\bx[aá]p\s+x[iì]\b", "xấp xỉ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bchiếu\s+dài\b", "chiều dài", s, flags=re.IGNORECASE)
    s = re.sub(r"\bnhư\.\s+(MBP|PROFIBUS|CAN|Modbus|INTERBUS|AS-i|Ethernet|RS-\d+)\b", r"như \1", s)
    s = re.sub(r"\b(STOP|RUN|IDLE|INIT)\.\s+(để|khi|vì|nên|rồi)\b", r"\1 \2", s)
    s = re.sub(r"\b([Tt])ang\s+(gấp|lên|thêm)\b", lambda m: ("Tăng " if m.group(1) == "T" else "tăng ") + m.group(2), s)
    s = re.sub(r"\b([Gg])iam\s+(\d+|gấp|xuống|đi|một|nhẹ|mạnh)\b", lambda m: ("Giảm " if m.group(1) == "G" else "giảm ") + m.group(2), s)
    s = re.sub(r"\bxu[6ó]ng\b", "xuống", s, flags=re.IGNORECASE)
    s = re.sub(r"(?m)(?<=[\.\?\!\)])\s+(?:o\.?|9\.?|0\.?)\s*$", "", s)

    # Sửa lỗi OCR chèn dấu cách sau dấu phẩy thập phân (vd "0, 04608 ms" -> "0,04608 ms", "4, 2 dB/100m" -> "4,2 dB/100m")
    s = _normalize_decimal_spaces(s)

    # Tách nhãn phương án B..F đứng ngay sau đơn vị cuối của phương án trước trên cùng dòng (vd "6400 m D. R_s=...")
    if re.search(r"(?:^|\n|\s)A[\.\)]\s*\S", s):
        s = re.sub(
            r"((?:\d|µs|us|ms|ns|s|µm|km|m|Hz|kHz|MHz|GHz|bit/s|kbit/s|Mbit/s|bps|kBd|MBd|Bd|Baud|bit|byte|dB|Ω|V|mA|mW|%))[ \t]+([B-F])\.[ \t]*(?=[A-Za-zÀ-ỹ0-9\-\+±≈η(\[])",
            r"\1\n\2. ",
            s,
        )

    # Dọn khoảng trắng thừa trên từng dòng nhưng giữ cấu trúc xuống dòng
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n")]
    out_lines: list[str] = []
    for ln in lines:
        if ln == "" and (not out_lines or out_lines[-1] == ""):
            continue
        out_lines.append(ln)
    return "\n".join(out_lines).strip()


# Chuỗi ký hiệu icon radio-button của Google Meet / Quiz UI bị OCR đọc nhầm trước nhãn A..F
# (vd: "© §=6C.", "—_D.", "o §6A.", "≈ 6D.", "o..D.", "() B.", "[ ] C.", "6C.")
_RADIO_ICON_SEQ = (
    r"(?:"
    r"(?:[©®°•○●◦§@♦■□◆●◊_=~≈]+|[\-—–−]+(?:[ \t]*[©®°•○●◦§@_=~≈])+|o\.+|\(\s*\)|\[\s*\])(?:[ \t]*[©®°•○●◦§@_\-—–−=~≈\d\.oO])*"
    r"|o(?=[ \t]+(?:[©®°•○●◦§=\-—–−~\d\(\[]|[A-F]\.))"
    r"|[0689](?=[A-F]\.)"
    r")"
)
_RADIO_INLINE_RE = re.compile(
    rf"(?:(?<=[\.\?\!\)])|(?<=\s))[ \t]*{_RADIO_ICON_SEQ}[ \t]*([A-F])\.[ \t]*(?=[A-ZÀ-Ỹa-z0-9\-\+±≈η(\[])"
)
_RADIO_LINE_START_RE = re.compile(
    rf"(?m)^[ \t]*(?:{_RADIO_ICON_SEQ}|[\-—–−]+|O(?=[ \t]+(?:[©®°•○●◦§=~\d\(\[]|[A-F]\.)))[ \t]*([A-F])\.[ \t]*(?=\S)"
)


def clean_radio_option_labels(text: str) -> str:
    """Tách sạch nhãn phương án A..F khỏi rác nút radio UI (© §=6C., —_D., o §6A., ≈ 6D., o. B.) để không dính/đè đáp án."""
    if not text:
        return ""
    s = re.sub(r"(?m)^[ \t]*(?:o\.?|[09]\.|[©®°•○●◦§]+)[ \t]*\n?", "", text)
    s = re.sub(r"(?m)^[ \t]*(?:\.{1,3}[ \t]*|[0689][ \t]+)(?=[A-F]\.)", "", s)
    s = re.sub(r"(?<=[\?\!\)])[ \t]+(?:\.{1,3}[ \t]*|[0689][ \t]+)(?=[A-F]\.)", "\n", s)
    s = _RADIO_INLINE_RE.sub(r"\n\1. ", s)
    s = re.sub(
        r"(?<=[\.\?\!\)])[ \t]+[\-—–−_]{1,4}[ \t]*([B-F])\.[ \t]*(?=[A-ZÀ-Ỹa-z0-9\-\+±≈η(\[])",
        r"\n\1. ",
        s,
    )
    s = re.sub(
        r"(?<=[\.\?\!\)])[ \t]+O[ \t]+([B-F])\.[ \t]*(?=[A-ZÀ-Ỹa-z0-9\-\+±≈η(\[])",
        r"\n\1. ",
        s,
    )
    s = re.sub(
        r"(?:(?<=[\.\?\!\)])|(?<=\s))\s*o\.\s*A([A-ZÀ-Ỹ]{2,}\b(?:\s+[^\n]+)?)(?=\s+B\.)",
        r"\nA. \1",
        s,
    )
    s = _RADIO_LINE_START_RE.sub(r"\1. ", s)
    s = re.sub(r"(?m)^([A-F])\.([^\s\d])", r"\1. \2", s)
    s = re.sub(r"(?m)^([A-F])\.(\d)", r"\1. \2", s)
    s = re.sub(r"(?:(?<=\))|(?<=[a-zà-ỹ0-9]\.))([B-F])\.[ \t]*(?=[A-ZÀ-Ỹa-z0-9\-\+±≈η(\[])", r"\n\1. ", s)
    s = re.sub(r"(?<=[\.\?\!\)])[ \t]+([B-F])\.[ \t]*([A-ZÀ-Ỹa-z0-9\-\+±≈η(\[])", r"\n\1. \2", s)
    s = re.sub(r"(?<=\s)([A-F])\.([A-ZÀ-Ỹ0-9\-\+])", r"\1. \2", s)

    if re.search(r"(?m)^\s*A[\.\)]", s) and re.search(r"(?m)^\s*B[\.\)]", s):
        s = re.sub(
            r"(?m)^\s*([a-f])\.[ \t]*(?=[\-\+−—–\dA-ZÀ-Ỹ])",
            lambda m: f"{m.group(1).upper()}. ",
            s,
        )
        s = re.sub(
            r"(?<=\s)([b-f])\.[ \t]*(?=[\-\+−—–]\s*\d)",
            lambda m: f"\n{m.group(1).upper()}. ",
            s,
        )
    return s


def _extract_options_from_text(clean_text: str) -> tuple[str, dict[str, str], list[str]]:
    """Tách thân câu hỏi và từ điển phương án A..F (hỗ trợ nhiều dòng, 2 cột và bullet/rác nhẹ)."""
    warnings: list[str] = []
    clean_text = clean_radio_option_labels(clean_text)

    matches = list(_OPT_INLINE_RE.finditer(clean_text))

    start_idx: int | None = None
    for i, m in enumerate(matches):
        lbl = (m.group(1) or m.group(2) or "").upper()
        if lbl == "A":
            later_labels = [(matches[j].group(1) or matches[j].group(2) or "").upper() for j in range(i + 1, len(matches))]
            if "B" in later_labels:
                start_idx = i
                break

    if start_idx is None:
        return clean_text.strip(), {}, warnings

    valid_matches: list[tuple[str, int, int]] = []
    seen: set[str] = set()
    dup_labels: list[str] = []
    for m in matches[start_idx:]:
        lbl = (m.group(1) or m.group(2) or "").upper()
        if valid_matches and ord(lbl) < ord(valid_matches[-1][0]):
            continue
        if lbl in seen:
            dup_labels.append(lbl)
            continue
        seen.add(lbl)
        valid_matches.append((lbl, m.start(), m.end()))

    if dup_labels:
        warnings.append(f"Phát hiện nhãn phương án lặp lại: {', '.join(sorted(set(dup_labels)))}.")

    if len(valid_matches) < 2:
        return clean_text.strip(), {}, warnings

    stem_raw = clean_text[: valid_matches[0][1]].strip()
    options: dict[str, str] = {}
    for idx, (lbl, _, end_pos) in enumerate(valid_matches):
        next_start = valid_matches[idx + 1][1] if idx + 1 < len(valid_matches) else len(clean_text)
        opt_body = clean_text[end_pos:next_start].strip()
        opt_body = re.sub(r"\s*\n+\s*", " ", opt_body).strip()
        options[lbl] = opt_body

    return stem_raw, options, warnings


def _clean_stem_headers(stem_raw: str) -> tuple[str, str]:
    lines = [ln.strip() for ln in stem_raw.split("\n") if ln.strip()]
    banner = ""
    if len(lines) >= 2 and _HEADER_BANNER_RE.match(lines[0]):
        banner = lines.pop(0)

    joined = "\n".join(lines).strip()
    joined = re.sub(
        r"^\s*C[ÂẦ]U\s+HỎI\s+(?:TÍNH\s+TOÁN|LÝ\s+THUYẾT|TRẮC\s+NGHIỆM|ĐÚNG\s*/?\s*SAI)(?:\s*[—–\-:]\s*(?:CHƯƠNG\s*\d+|MỤC\s*[\d\.]+))?\s*[:\-–—]?\s*",
        "",
        joined,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    joined = _QNUM_PREFIX_RE.sub("", joined, count=1).strip()

    non_empty = [ln for ln in joined.split("\n") if ln.strip()]
    looks_like_table = (
        any(" | " in ln for ln in non_empty)
        or (len(non_empty) >= 5 and sum(1 for ln in non_empty if len(ln) <= 28) >= 4)
    )
    if not looks_like_table:
        joined = re.sub(r"\s*\n+\s*", " ", joined).strip()

    return joined, banner


def extract_numeric_highlights(stem: str, options: dict[str, str]) -> list[str]:
    combined = _normalize_decimal_spaces(stem + "\n" + "\n".join(options.values()))
    seen: set[str] = set()
    items: list[str] = []
    for m in _HIGHLIGHT_RE.finditer(combined):
        tok = m.group(0).strip(" .,;:")
        if tok and tok not in seen:
            seen.add(tok)
            items.append(tok)
    return items[:24]


def parse_ocr_slide(raw_text: str) -> dict[str, Any]:
    """Phân tích đầu ra thô từ PaddleOCR-VL-1.8 thành cấu trúc đề thi chuẩn + Sanity Check."""
    normalized_text = normalize_ocr_math_text(raw_text)
    stem_raw, options, warnings = _extract_options_from_text(normalized_text)
    stem, slide_banner = _clean_stem_headers(stem_raw)

    if not options and re.search(r"đúng\s+hay\s+sai|đúng\s*/\s*sai", (slide_banner + " " + stem).lower()):
        options = {"A": "Đúng", "B": "Sai"}

    # Chuẩn hóa lỗi OCR số '1' đứng một mình trong phương án số bị đọc nhầm thành 'I', 'l', '|' (vd A. 2, B. I, C. 4, D. 6 -> B. 1)
    if options and len(options) >= 3:
        _num_opt_re = re.compile(r"^\s*\d+(?:[.,]\d+)?(?:\s*(?:bit|byte|lớp|m|km|ms|µs|us|dB|%|Ω|Hz|kHz|MHz))?\s*\.?\s*$", re.IGNORECASE)
        _one_glitch_re = re.compile(r"^\s*[Il\|](\s*(?:bit|byte|lớp|m|km|ms|µs|us|dB|%|Ω|Hz|kHz|MHz))?\s*\.?\s*$", re.IGNORECASE)
        num_count = sum(1 for v in options.values() if _num_opt_re.match(str(v)))
        if num_count >= 2:
            for k_opt, v_opt in list(options.items()):
                m_one = _one_glitch_re.match(str(v_opt))
                if m_one:
                    unit_suf = m_one.group(1) or ""
                    options[k_opt] = f"1{unit_suf}".strip()

    opt_keys = sorted(options.keys())
    if opt_keys:
        expected = [chr(ord("A") + i) for i in range(len(opt_keys))]
        if opt_keys != expected:
            warnings.append(f"Nhãn phương án không liên tục ({', '.join(opt_keys)} != {', '.join(expected)}).")
        empty_opts = [k for k, v in options.items() if not v.strip()]
        if empty_opts:
            warnings.append(f"Phương án rỗng sau khi tách: {', '.join(empty_opts)}.")

    full_check = stem + " " + " ".join(options.values())
    if full_check.count("(") != full_check.count(")"):
        warnings.append("Dấu ngoặc đơn '(' và ')' không cân xứng — cần liếc kiểm tra công thức.")
    if re.search(r"\\[a-zA-Z]{2,}", full_check):
        warnings.append("Còn sót ký hiệu LaTeX chưa chuẩn hóa — nên kiểm tra nhanh.")
    if len(stem) < 12:
        warnings.append("Thân câu hỏi quá ngắn (< 12 ký tự) — có thể ảnh cắt thiếu đề.")

    route_info = route_question(stem, options=options) if stem else {"question_type": "single_choice", "is_calculation": False, "is_negation": False}
    q_type = str(route_info.get("question_type", "single_choice"))
    is_calc = bool(route_info.get("is_calculation")) or (q_type == "calculation")

    highlights = extract_numeric_highlights(stem, options)

    has_valid_options = (
        (q_type == "true_false" and len(options) in (0, 2))
        or (len(options) >= 2 and len(warnings) == 0)
    )
    auto_solve_safe = (len(warnings) == 0) and has_valid_options
    needs_review = not auto_solve_safe
    review_reason = " ".join(warnings) if warnings else ""

    return {
        "raw_text": raw_text,
        "normalized_text": normalized_text,
        "slide_banner": slide_banner,
        "stem": stem,
        "options": options,
        "question_type": q_type,
        "is_calculation": is_calc,
        "is_negation": bool(route_info.get("is_negation", False)),
        "highlights": highlights,
        "warnings": warnings,
        "auto_solve_safe": auto_solve_safe,
        "needs_review": needs_review,
        "review_reason": review_reason,
    }
