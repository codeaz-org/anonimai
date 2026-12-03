"""Test helpers: CNP/IBAN generators with correct checksums."""

from __future__ import annotations

CNP_WEIGHTS = [2, 7, 9, 1, 4, 6, 3, 5, 8, 2, 7, 9]


def cnp_control_digit(first12: str) -> int:
    r = sum(int(d) * w for d, w in zip(first12, CNP_WEIGHTS, strict=True)) % 11
    return 1 if r == 10 else r


def make_cnp(s: int, yy: str, mm: str, dd: str, jj: str, nnn: str) -> str:
    """Build a checksum-valid CNP, e.g. make_cnp(1, '85', '03', '12', '40', '001')."""
    first12 = f"{s}{yy}{mm}{dd}{jj}{nnn}"
    assert len(first12) == 12
    return first12 + str(cnp_control_digit(first12))


def make_iban(bank: str = "AAAA", account: str = "1B31007593840000") -> str:
    """Build a mod-97-valid RO IBAN by brute-forcing the check digits."""
    bban = bank + account
    for check in range(100):
        candidate = f"RO{check:02d}{bban}"
        rearranged = candidate[4:] + candidate[:4]
        num = "".join(str(int(c, 36)) for c in rearranged)
        if int(num) % 97 == 1:
            return candidate
    raise AssertionError("no valid IBAN found")
