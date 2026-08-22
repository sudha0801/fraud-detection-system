"""Download the approved ULB credit-card fraud dataset without altering it."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from fraud_detection.paths import RAW_DATA_DIRECTORY

OPENML_DATASET_ID = 1597
SOURCE_URL = "https://www.openml.org/data/v1/download/1673544/creditcard.arff"
RAW_FILENAME = "creditcard_1597.arff"
EXPECTED_MD5 = "178bcf9bb1f31a3dfe12d0e577884add"
CHUNK_SIZE_BYTES = 1024 * 1024


class DataIntegrityError(RuntimeError):
    """Raised when downloaded data does not match the published checksum."""


def file_checksum(path: Path, algorithm: str = "sha256") -> str:
    """Return a lower-case checksum for a local file."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(CHUNK_SIZE_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(destination_directory: Path, *, force: bool = False) -> Path:
    """Download the approved raw data and validate its published OpenML MD5.

    Existing valid files are reused. ``force=True`` is deliberately required to
    replace an existing local raw file.
    """
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination = destination_directory / RAW_FILENAME

    if destination.exists():
        existing_md5 = file_checksum(destination, "md5")
        if existing_md5 == EXPECTED_MD5:
            return destination
        if not force:
            message = (
                f"{destination} exists but its MD5 is {existing_md5}, not the expected "
                f"{EXPECTED_MD5}. Inspect it or rerun with --force to replace it."
            )
            raise DataIntegrityError(message)

    temporary_file = destination.with_suffix(f"{destination.suffix}.part")
    request = Request(SOURCE_URL, headers={"User-Agent": "fraud-detection-system/0.1"})

    try:
        with urlopen(request, timeout=120) as response, temporary_file.open("wb") as file:
            while chunk := response.read(CHUNK_SIZE_BYTES):
                file.write(chunk)
    except URLError as error:
        temporary_file.unlink(missing_ok=True)
        raise RuntimeError(f"Unable to download OpenML dataset {OPENML_DATASET_ID}.") from error

    actual_md5 = file_checksum(temporary_file, "md5")
    if actual_md5 != EXPECTED_MD5:
        temporary_file.unlink(missing_ok=True)
        raise DataIntegrityError(
            "Downloaded data failed checksum validation: "
            f"expected {EXPECTED_MD5}, received {actual_md5}."
        )

    temporary_file.replace(destination)
    return destination


def main() -> None:
    """Run raw-data acquisition from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing local raw file after downloading and validating a new copy.",
    )
    arguments = parser.parse_args()

    data_path = download_dataset(RAW_DATA_DIRECTORY, force=arguments.force)
    print(f"Raw dataset ready: {data_path}")
    print(f"MD5: {file_checksum(data_path, 'md5')}")
    print(f"SHA-256: {file_checksum(data_path)}")


if __name__ == "__main__":
    main()
