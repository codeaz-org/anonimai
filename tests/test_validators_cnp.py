"""CNP validator tests - checksum edge cases are the critical surface."""

from __future__ import annotations

from helpers import cnp_control_digit, make_cnp

from app.pipeline.detect import find_cnps, validate_cnp


def test_known_valid_cnps():
    # Generated with the official weights; verified independently.
    assert make_cnp(1, "85", "03", "12", "40", "001") == "1850312400012"
    assert validate_cnp("1850312400012")
    assert validate_cnp("2900721120421")
    assert validate_cnp("6010915225071")


def test_checksum_remainder_ten_maps_to_control_digit_one():
    # Find a first-12 whose weighted sum % 11 == 10 -> control digit must be 1.
    weights = [2, 7, 9, 1, 4, 6, 3, 5, 8, 2, 7, 9]
    target = None
    for nnn in range(0, 1000):
        f12 = f"185031240{nnn:03d}"
        if sum(int(d) * w for d, w in zip(f12, weights, strict=True)) % 11 == 10:
            target = f12
            break
    assert target is not None, "no remainder-10 case found in range"
    assert cnp_control_digit(target) == 1
    assert validate_cnp(target + "1")
    # Any other control digit must fail
    wrong = target + ("2" if cnp_control_digit(target) != 2 else "3")
    assert not validate_cnp(wrong)


def test_wrong_control_digit_rejected():
    base = make_cnp(2, "90", "07", "21", "12", "042")  # ...421
    bad_last = str((int(base[-1]) + 1) % 10)
    assert not validate_cnp(base[:12] + bad_last)


def test_invalid_century_sex_digit():
    for s in ("0", "9"):
        digits = s + make_cnp(1, "85", "03", "12", "40", "001")[1:]
        assert not validate_cnp(digits)


def test_invalid_calendar_date_rejected():
    # 31 February is never valid regardless of checksum
    f12 = "1" + "85" + "02" + "31" + "40" + "001"
    assert not validate_cnp(f12 + str(cnp_control_digit(f12)))
    # month 13
    f13 = "1" + "85" + "13" + "01" + "40" + "001"
    assert not validate_cnp(f13 + str(cnp_control_digit(f13)))


def test_invalid_county_code():
    for county in ("00", "47", "53", "99"):
        f12 = "1" + "85" + "03" + "12" + county + "001"
        assert not validate_cnp(f12 + str(cnp_control_digit(f12)))
    # 51 and 52 (Calarasi/Giurgiu) are valid
    for county in ("51", "52"):
        f12 = "1" + "85" + "03" + "12" + county + "001"
        assert validate_cnp(f12 + str(cnp_control_digit(f12)))


def test_detects_plain_and_prose_variants():
    cnp = make_cnp(1, "88", "11", "05", "08", "117")
    text = f"CNP {cnp} emis de BSPC."
    hits = find_cnps(text)
    assert len(hits) == 1 and hits[0].text == cnp

    dotted = ".".join([cnp[0:3], cnp[3:6], cnp[6:9], cnp[9:12], cnp[12]])
    hits = find_cnps(f"codul {dotted} apartine")
    assert len(hits) == 1 and hits[0].text == dotted

    spaced = " ".join([cnp[i : i + 3] for i in range(0, 12, 3)] + [cnp[12]])
    hits = find_cnps(f"codul {spaced} apartine")
    assert len(hits) == 1 and hits[0].text == spaced


def test_does_not_flag_phones_or_dates_as_cnp():
    text = "telefon 0722 314 556, data 03.03.1985, suma 25000 lei"
    assert find_cnps(text) == []


def test_no_match_inside_longer_alphanumeric_token():
    cnp = make_cnp(1, "88", "11", "05", "08", "117")
    assert find_cnps(f"REF{cnp}X") == []
