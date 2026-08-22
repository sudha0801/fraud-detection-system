"""Unit tests for data-acquisition utilities that do not require network access."""

from hashlib import md5, sha256
from pathlib import Path

from fraud_detection.data.acquire import file_checksum


def test_file_checksum_supports_md5_and_sha256() -> None:
    """Checksums are calculated from bytes, not a platform-specific text representation."""
    data_file = Path(__file__)
    payload = data_file.read_bytes()

    assert file_checksum(data_file, "md5") == md5(payload).hexdigest()
    assert file_checksum(data_file) == sha256(payload).hexdigest()
