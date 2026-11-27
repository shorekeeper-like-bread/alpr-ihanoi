"""matcher.py — Đối chiếu biển đọc được với watchlist + bầu chọn nhiều frame (reference implementation, đã test)."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from rapidfuzz import fuzz, process

# Cặp ký tự hay bị OCR nhầm trên ảnh mờ → thay thế giữa chúng chỉ tính nửa lỗi
CONFUSABLE = {frozenset(p) for p in [
    ("0", "D"), ("0", "O"), ("1", "7"), ("1", "T"), ("2", "Z"), ("5", "S"), ("6", "G"),
    ("8", "B"), ("4", "A"), ("3", "8"), ("6", "8"), ("0", "8"), ("5", "6"), ("M", "N"),
    ("U", "V"), ("K", "X"), ("H", "M"), ("E", "F"), ("C", "G"),
]}


def confusion_similarity(a: str, b: str) -> float:
    """Độ tương đồng 0..100 có xét ký tự dễ nhầm. Khác độ dài → dùng Levenshtein ratio thường."""
    if len(a) != len(b) or not a:
        return fuzz.ratio(a, b)
    cost = 0.0
    for x, y in zip(a, b):
        if x != y:
            cost += 0.5 if frozenset((x, y)) in CONFUSABLE else 1.0
    return 100.0 * (1 - cost / len(a))


@dataclass
class MatchResult:
    level: str          # "ALERT" | "SUSPECT" | "NONE"
    plate_read: str
    plate_watch: str | None
    score: float


class Watchlist:
    def __init__(self, plates: list[str], fuzzy_threshold: float = 85.0, top_k: int = 5):
        self.plates = sorted({p.strip().upper() for p in plates if p.strip()})
        self.exact = set(self.plates)
        self.threshold = fuzzy_threshold
        self.top_k = top_k

    @classmethod
    def from_file(cls, path: str, **kw) -> "Watchlist":
        with open(path, encoding="utf-8") as f:
            lines = [ln.split("#")[0] for ln in f]  # cho phép comment bằng '#'
        from modules.plate_format import clean
        return cls([clean(x) for x in lines], **kw)

    def match(self, plate: str) -> MatchResult:
        if plate in self.exact:
            return MatchResult("ALERT", plate, plate, 100.0)
        # Bước 1: rapidfuzz lọc nhanh top_k ứng viên (nhanh với watchlist hàng chục nghìn dòng)
        cands = process.extract(plate, self.plates, scorer=fuzz.ratio,
                                limit=self.top_k, score_cutoff=self.threshold - 15)
        # Bước 2: chấm lại bằng confusion-aware similarity
        best = None
        for cand, _, _ in cands:
            s = confusion_similarity(plate, cand)
            if best is None or s > best[1]:
                best = (cand, s)
        if best and best[1] >= self.threshold:
            return MatchResult("SUSPECT", plate, best[0], round(best[1], 1))
        return MatchResult("NONE", plate, None, round(best[1], 1) if best else 0.0)


def vote(reads: list[tuple[str, float]]) -> tuple[str, float] | None:
    """Bầu chọn theo từng ký tự từ nhiều lần đọc cùng 1 xe (track).

    reads: list (plate_text_đã_normalize, ocr_confidence 0..1).
    B1: chọn độ dài phổ biến nhất (theo tổng confidence). B2: mỗi vị trí chọn ký tự có tổng conf cao nhất.
    Trả về (text, mean_conf_of_winners) hoặc None.
    """
    reads = [(t, c) for t, c in reads if t]
    if not reads:
        return None
    len_w: dict[int, float] = defaultdict(float)
    for t, c in reads:
        len_w[len(t)] += c
    L = max(len_w, key=len_w.get)
    same = [(t, c) for t, c in reads if len(t) == L]
    out, confs = [], []
    for i in range(L):
        w: Counter = Counter()
        for t, c in same:
            w[t[i]] += c
        ch, sc = w.most_common(1)[0]
        out.append(ch)
        confs.append(sc / sum(w.values()))
    return "".join(out), round(sum(confs) / L, 3)
