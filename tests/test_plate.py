import pytest

from modules.plate_format import clean, normalize, merge_two_lines
from modules.watchdog import Watchlist, vote, confusion_similarity


# ---------- clean / normalize ----------
@pytest.mark.parametrize("raw,expected", [
    ("51 F. 1-23.45", "51F12345"),          # ví dụ trong prompt gốc
    ("51F-123.45", "51F12345"),
    ("30A-999.99", "30A99999"),
    ("51F-1234", "51F1234"),                # biển cũ 4 số
    ("59-X1 123.45", "59X112345"),          # xe máy
    ("29-B1 234.56", "29B123456"),
    ("51LD-123.45", "51LD12345"),           # series 2 chữ
    ("510-123.45", "51D12345"),             # '0' ở vị trí chữ -> 'D' (không phải 'O')
    ("51O12345", "51D12345"),               # 'O' không tồn tại trên biển VN -> 'D'
    ("5IF12345", "51F12345"),               # 'I' ở vị trí số -> '1'
    ("S1F12345", "51F12345"),               # 'S' ở vị trí số -> '5'
    ("51F1234S", "51F12345"),               # đuôi 'S' -> '5'
    ("51F12B45", "51F12845"),               # 'B' ở vị trí số -> '8'
    ("518-123.45", "51B12345"),             # '8' ở vị trí chữ -> 'B'
    ("59X1 12345", "59X112345"),
])
def test_normalize(raw, expected):
    r = normalize(raw)
    assert r.text == expected
    assert r.valid


def test_normalize_two_lines_motorbike():
    # Biển vuông 2 dòng: dòng trên "59-X1", dòng dưới "123.45"
    r = normalize(["59-X1", "123.45"])
    assert r.text == "59X112345" and r.valid


def test_normalize_two_lines_disambiguates():
    # "59XI" dòng trên: 'I' ở vị trí 4 phải thành '1' (vì dòng dưới đã đủ 5 số)
    r = normalize(["59-XI", "123.45"])
    assert r.text == "59X112345"


def test_invalid_garbage():
    assert not normalize("HELLO").valid
    assert not normalize("12").valid
    assert not normalize("").valid


def test_clean():
    assert clean(" 51f.123-45 ") == "51F12345"


def test_merge_two_lines():
    boxes = [("123.45", 0.75, 0.10), ("59-X1", 0.25, 0.20)]
    assert merge_two_lines(boxes) == ["59-X1", "123.45"]
    # 1 dòng bị OCR tách làm 2 box -> vẫn ghép đúng theo x
    boxes = [("23.45", 0.50, 0.55), ("51F-1", 0.52, 0.05)]
    assert merge_two_lines(boxes) == ["51F-123.45"]


# ---------- matcher ----------
WL = Watchlist(["51F12345", "30A99999", "59X112345"], fuzzy_threshold=85)


def test_exact_alert():
    m = WL.match("51F12345")
    assert m.level == "ALERT" and m.plate_watch == "51F12345"


def test_fuzzy_one_char_suspect():
    m = WL.match("51F12346")        # sai 1 ký tự
    assert m.level == "SUSPECT" and m.plate_watch == "51F12345"


def test_fuzzy_confusable_scores_higher():
    assert confusion_similarity("51F12345", "51F12845") > confusion_similarity("51F12345", "51F12945")


def test_two_errors_confusable_vs_not():
    # 2 lỗi đều là cặp dễ nhầm (3<->8, 5<->6) -> 87.5 -> SUSPECT
    assert WL.match("51F12846").level == "SUSPECT"
    # 2 lỗi không dễ nhầm -> 75 -> NONE (tránh báo nhầm)
    assert WL.match("51F19945").level == "NONE"


def test_unrelated_none():
    assert WL.match("43C55555").level == "NONE"


def test_watchlist_from_file(tmp_path):
    p = tmp_path / "wl.txt"
    p.write_text("51F-123.45  # xe anh A\n\n30a99999\n", encoding="utf-8")
    wl = Watchlist.from_file(str(p))
    assert wl.plates == ["30A99999", "51F12345"]


# ---------- voting ----------
def test_vote_fixes_single_frame_errors():
    reads = [("51F12345", 0.9), ("51F12B45", 0.4), ("51F12345", 0.7), ("61F12345", 0.3)]
    text, conf = vote(reads)
    assert text == "51F12345" and 0 < conf <= 1


def test_vote_length_majority():
    reads = [("51F1234", 0.3), ("51F12345", 0.8), ("51F12345", 0.6)]
    assert vote(reads)[0] == "51F12345"


def test_vote_empty():
    assert vote([]) is None
