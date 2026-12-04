"""Name pools for the generator: many surnames, some held out for the test set.

    python -m ml.synth.names --ronec data/synthetic/ronec.jsonl   # rebuilds surnames.txt

Faker's Romanian list has only 44 surnames, so a model trained on it can
memorise them. We add:
  * surnames.txt: surnames from RONEC (MIT) person mentions, only those seen at
    most twice (often-mentioned names are public figures; a fake medical
    document must not carry a real public figure's name);
  * invented surnames: a first-name root + a Romanian surname ending
    (Radu -> Radulescu, Stan -> Stanache), unlimited and never real on purpose.
One name in five (by a stable hash) is HELD OUT: used only by the `test` split,
so the final benchmark measures names the model has never seen.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import unicodedata
import zlib
from functools import lru_cache
from pathlib import Path

from faker.providers.person.ro_RO import Provider as RO

HERE = Path(__file__).parent
SURNAMES = HERE / "surnames.txt"
ENDINGS = ["escu", "eanu", "ache", "oiu", "aru", "uț", "ică", "ilă", "uc", "an", "ași", "eș"]
_WORD = re.compile(r"^[A-ZĂÂÎȘȚ][a-zăâîșț]{2,}$")


def held_out(name: str) -> bool:
    """Stable 1-in-5 split: True -> test split only."""
    return zlib.crc32(name.lower().encode()) % 5 == 0


def _pool(names, split: str) -> list[str]:
    keep = [n for n in names if held_out(n) == (split == "test")]
    return sorted(set(keep))


@lru_cache
def pools(split: str) -> dict[str, list[str]]:
    return {"M": _pool(RO.first_names_male, split), "F": _pool(RO.first_names_female, split),
            "common": _pool(RO.last_names, split),  # Popescu, Ionescu...
            "ronec": _pool(SURNAMES.read_text(encoding="utf-8").split(), split)}


def surname(rng, split: str, double: float = 0.1) -> str:
    if rng.random() < double:  # double-barrelled: Pop-Ardelean
        return f"{surname(rng, split, 0)}-{surname(rng, split, 0)}"
    p, r = pools(split), rng.random()
    if r < 0.33:
        return rng.choice(p["common"])
    if r < 0.66:
        return rng.choice(p["ronec"])
    return invented_surname(rng, split)


def invented_surname(rng, split: str) -> str:
    """'Radulescu', 'Ilieșache'... from a first-name root of the same split."""
    first = rng.choice(pools(split)["M"] + pools(split)["F"])
    root = re.sub(r"[aeiouăâî]+$", "", first.split("-")[0]) or first
    return root + rng.choice(ENDINGS)


def build(ronec: Path) -> list[str]:
    first = {n.lower() for n in RO.first_names_male + RO.first_names_female}
    first |= {f[:-1] + e for f in first if f.endswith("a") for e in ("ei", "ăi", "i")}  # Adelei
    count, lower = collections.Counter(), set()
    for line in ronec.open(encoding="utf-8"):
        d = json.loads(line)
        lower |= {w for w in re.findall(r"\w+", d["text"]) if w.islower()}  # ordinary words
        for s in d["spans"]:
            if s["label"].startswith("PERSON"):
                for tok in d["text"][s["start"]:s["end"]].replace("-", " ").split():
                    tok = unicodedata.normalize("NFC", tok.strip(".,;:()"))
                    if _WORD.match(tok) and tok.lower() not in first:
                        count[tok] += 1
    return sorted(n for n, c in count.items()  # -ul/-ule: a noun with its article
                  if c <= 2 and n.lower() not in lower and not n.endswith(("ul", "ule")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ronec", type=Path, default=Path("data/synthetic/ronec.jsonl"))
    a = ap.parse_args()
    names = build(a.ronec)
    SURNAMES.write_text("\n".join(names) + "\n", encoding="utf-8")
    print(f"{len(names)} surnames -> {SURNAMES}")


if __name__ == "__main__":
    import random

    r = random.Random(0)
    assert all(not held_out(n) for n in pools("train")["ronec"])
    assert all(held_out(n) for n in pools("test")["ronec"])
    assert max(surname(r, "train").count("-") for _ in range(2000)) == 1
    main()
