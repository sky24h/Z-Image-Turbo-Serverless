"""Fernet symmetric encryption for prompt and image data in transit.

ENCRYPTION_KEY env var is REQUIRED. Set it in .env or as an environment variable.

Generate a key:
    uv run python crypto_util.py
"""

import os

from config import load_dotenv

load_dotenv()


def _get_cipher():
    key = os.environ.get("ENCRYPTION_KEY")
    if not key:
        raise RuntimeError("ENCRYPTION_KEY is not set. Generate one with: uv run python crypto_util.py")
    from cryptography.fernet import Fernet

    return Fernet(key.encode())


def encrypt_text(text: str) -> str:
    """Encrypt a string. Returns Fernet token (str)."""
    return _get_cipher().encrypt(text.encode()).decode()


def decrypt_text(token: str) -> str:
    """Decrypt a Fernet token to string."""
    return _get_cipher().decrypt(token.encode()).decode()


def encrypt_bytes(data: bytes) -> str:
    """Encrypt bytes. Returns Fernet token (str)."""
    return _get_cipher().encrypt(data).decode()


def try_decrypt_text(token: str) -> str:
    """Decrypt if Fernet token; fall back to plaintext only when ALLOW_PLAINTEXT=1."""
    from cryptography.fernet import InvalidToken

    try:
        return decrypt_text(token)
    except InvalidToken:
        if os.environ.get("ALLOW_PLAINTEXT") == "1":
            return token
        raise ValueError("prompt is not a valid encrypted token; encrypt it with the shared ENCRYPTION_KEY") from None


def decrypt_bytes(token: str) -> bytes:
    """Decrypt a Fernet token to bytes."""
    return _get_cipher().decrypt(token.encode())


if __name__ == "__main__":
    from cryptography.fernet import Fernet

    print(Fernet.generate_key().decode())
