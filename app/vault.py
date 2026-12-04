"""Encrypted token -> original value mapping (reversible pseudonymization).

Values are encrypted with AES-256-GCM before they reach the database
(``EntityRecord.value_encrypted``). The associated data binds each ciphertext
to its mapping id and token, so a row copied to another mapping will not
decrypt. The key comes from ANONIMAI_VAULT_KEY and never touches the DB.

    python -m app.vault   # print a new random key
"""

from __future__ import annotations

import base64
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.core.config import get_settings


class VaultUnavailable(RuntimeError):
    pass


def _aes() -> AESGCM:
    raw = get_settings().vault_key
    if not raw:
        raise VaultUnavailable("ANONIMAI_VAULT_KEY is not set")
    try:
        key = base64.b64decode(raw, validate=True)
    except ValueError:  # binascii.Error
        key = b""
    if len(key) != 32:
        raise VaultUnavailable("ANONIMAI_VAULT_KEY must be base64 of 32 bytes")
    return AESGCM(key)


def encrypt(value: str, mapping_id: str, token: str) -> bytes:
    nonce = os.urandom(12)
    return nonce + _aes().encrypt(nonce, value.encode(), f"{mapping_id}:{token}".encode())


def decrypt(blob: bytes, mapping_id: str, token: str) -> str:
    return _aes().decrypt(blob[:12], blob[12:], f"{mapping_id}:{token}".encode()).decode()


if __name__ == "__main__":
    print(base64.b64encode(os.urandom(32)).decode())
