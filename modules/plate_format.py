"""plate_format.py — Chuẩn hoá & sửa lỗi OCR biển số Việt Nam (reference implementation, đã test).

Cấu trúc biển VN sau khi bỏ dấu '-', '.', khoảng trắng:
    [2 số tỉnh][1 chữ series][1 chữ HOẶC 1 số (tuỳ chọn)][4 hoặc 5 số]
    VD: 51F12345 (ô tô mới) · 51F1234 (ô tô cũ) · 51LD12345 · 59X112345 (xe máy) · 59X11234
Chữ cái KHÔNG dùng trên biển dân sự VN: I, J, O, Q, R, W  → số 0 ở vị trí chữ được sửa thành 'D', không phải 'O'.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

VALID_LETTERS = set("ABCDEFGHKLMNPSTUVXYZ")

# Ký tự đọc nhầm → số (dùng ở vị trí BẮT BUỘC là số)
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "J": "1",
            "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}
# Ký tự đọc nhầm → chữ (dùng ở vị trí BẮT BUỘC là chữ)
TO_LETTER = {"0": "D", "O": "D", "Q": "D", "8": "B", "5": "S", "2": "Z", "6": "G",
             "4": "A", "7": "T", "1": "T", "I": "T", "W": "V", "R": "K", "J": "T"}

# Template: D = số, L = chữ, X = chữ hoặc số. Thứ tự = độ ưu tiên khi hoà điểm.
TEMPLATES = [
    "DDLDDDDD",    # 51F12345   ô tô mới
    "DDLDDDD",     # 51F1234    ô tô cũ
    "DDLDDDDDD",   # 59X112345  xe máy 5 số (series chữ+số)
    "DDLLDDDDD",   # 51LD12345  series 2 chữ
    "DDLLDDDD",    # 51LD1234
]

PLATE_RE = re.compile(r"^\d{2}[A-Z][A-Z0-9]?\d{4,5}$")


@dataclass
class PlateResult:
    text: str          # chuỗi chuẩn hoá, VD "51F12345"
    corrections: int   # số ký tự đã bị sửa
    valid: bool        # có khớp format biển VN không


def clean(raw: str) -> str:
    """Bỏ mọi ký tự không phải chữ/số, viết hoa. '51 F. 1-23.45' -> '51F12345'."""
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def _apply_template(s: str, tpl: str) -> tuple[str, int] | None:
    out, cost = [], 0
    for ch, t in zip(s, tpl):
        if t == "D":
            if ch.isdigit():
                out.append(ch)
            elif ch in TO_DIGIT:
                out.append(TO_DIGIT[ch]); cost += 1
            else:
                return None
        elif t == "L":
            if ch in VALID_LETTERS:
                out.append(ch)
            elif ch in TO_LETTER:
                out.append(TO_LETTER[ch]); cost += 1
            else:
                return None
    return "".join(out), cost


def normalize(raw: str | list[str]) -> PlateResult:
    """Nhận 1 chuỗi OCR hoặc list dòng (biển 2 dòng: [dòng trên, dòng dưới]).

    Thử mọi template cùng độ dài, chọn template cần ít lần sửa nhất.
    Nếu có thông tin 2 dòng thì dòng dưới bắt buộc toàn số (4-5 ký tự).
    """
    if isinstance(raw, list):
        lines = [clean(x) for x in raw if clean(x)]
        s = "".join(lines)
        bottom_len = len(lines[-1]) if len(lines) >= 2 else None
    else:
        s = clean(raw)
        bottom_len = None

    best: PlateResult | None = None
    for tpl in TEMPLATES:
        if len(tpl) != len(s):
            continue
        # Ràng buộc 2 dòng: phần đuôi số của template phải đúng bằng dòng dưới
        if bottom_len is not None and not tpl.endswith("D" * bottom_len):
            continue
        r = _apply_template(s, tpl)
        if r is None:
            continue
        text, cost = r
        if best is None or cost < best.corrections:
            best = PlateResult(text, cost, True)
    if best is None:
        return PlateResult(s, 0, bool(PLATE_RE.match(s)))
    best.valid = bool(PLATE_RE.match(best.text))
    return best


def merge_two_lines(boxes: list[tuple[str, float, float]], row_gap: float = 0.25) -> list[str]:
    """Ghép kết quả OCR biển vuông 2 dòng.

    boxes: list (text, y_center, x_left) từ OCR, y/x đã chuẩn hoá 0..1 theo kích thước crop biển.
    Gom các box có |Δy| < row_gap (mặc định 25% chiều cao biển) thành 1 dòng,
    sắp dòng theo y, trong dòng sắp theo x.
    """
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[1])
    rows: list[list[tuple[str, float, float]]] = [[boxes[0]]]
    for b in boxes[1:]:
        if abs(b[1] - rows[-1][-1][1]) < row_gap:
            rows[-1].append(b)
        else:
            rows.append([b])
    return ["".join(t for t, _, _ in sorted(r, key=lambda b: b[2])) for r in rows]
