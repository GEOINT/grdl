# -*- coding: utf-8 -*-
"""
Catalog Blob Store - Content-addressed artifact storage interface and layout.

Defines the canonical on-disk catalog layout constants, the abstract
``ArtifactBlobStore`` interface, and the stdlib-only ``FileSystemBlobStore``
implementation shared between ``grdl-catalog`` (server) and ``grdl-runtime``
(direct filesystem client).

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO

CATALOG_LAYOUT_VERSION = 1
BLOBS_DIRNAME = "blobs"
WAL_DIRNAME = "wal"
DEFAULT_INDEX_FILENAME = "catalog.yaml"
DEFAULT_DB_FILENAME = "catalog.db"

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CHUNK_SIZE = 65536


def _validate_sha256(sha256_hash: str) -> str:
    """Validate and normalize a 64-character hex SHA-256 digest."""
    if not isinstance(sha256_hash, str) or not _SHA256_RE.match(sha256_hash):
        raise ValueError(
            f"Invalid SHA-256 digest {sha256_hash!r}: expected 64 hex characters."
        )
    return sha256_hash.lower()


class ArtifactBlobStore(ABC):
    """Abstract interface for content-addressed artifact blob storage."""

    @abstractmethod
    def put(self, stream: BinaryIO) -> str:
        """Store a binary stream and return its lowercase SHA-256 hex digest."""
        ...

    @abstractmethod
    def get(self, sha256_hash: str) -> Path | None:
        """Return the local filesystem ``Path`` for a blob, or ``None``."""
        ...

    @abstractmethod
    def open(self, sha256_hash: str) -> BinaryIO:
        """Open an existing blob in binary read mode (``'rb'``)."""
        ...

    @abstractmethod
    def exists(self, sha256_hash: str) -> bool:
        """Return ``True`` if a blob with the given digest exists."""
        ...

    @abstractmethod
    def delete(self, sha256_hash: str) -> bool:
        """Remove a blob from storage and return ``True`` if deleted."""
        ...

    @abstractmethod
    def verify(self, sha256_hash: str) -> bool:
        """Verify that a stored blob exists and matches its SHA-256 digest."""
        ...


class FileSystemBlobStore(ArtifactBlobStore):
    """Content-addressed filesystem store using 2-level SHA-256 fan-out.

    Blobs are stored at ``<root>/blobs/<digest[0:2]>/<digest[2:4]>/<digest>``.
    Writes buffer to a unique temporary file and finalize via ``os.replace``
    for atomic, thread-safe publication across platforms including Windows.

    Parameters
    ----------
    root_dir : str or Path
        Catalog root directory containing ``blobs/``.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.blobs_root = self.root / BLOBS_DIRNAME
        self.blobs_root.mkdir(parents=True, exist_ok=True)

    def _blob_path(self, digest: str) -> Path:
        return self.blobs_root / digest[0:2] / digest[2:4] / digest

    def put(self, stream: BinaryIO) -> str:
        """Stream bytes into a temp file, hash them, and atomically commit."""
        sha256 = hashlib.sha256()
        self.blobs_root.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=self.blobs_root, prefix=".upload_", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                while chunk := stream.read(_CHUNK_SIZE):
                    sha256.update(chunk)
                    tmp_file.write(chunk)

            digest = sha256.hexdigest().lower()
            final_path = self._blob_path(digest)
            final_path.parent.mkdir(parents=True, exist_ok=True)

            if final_path.exists():
                tmp_path.unlink(missing_ok=True)
            else:
                os.replace(tmp_path, final_path)
            return digest
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def get(self, sha256_hash: str) -> Path | None:
        """Return the ``Path`` for a stored blob, or ``None`` if absent."""
        digest = _validate_sha256(sha256_hash)
        path = self._blob_path(digest)
        return path if path.is_file() else None

    def open(self, sha256_hash: str) -> BinaryIO:
        """Open a stored blob in binary read mode."""
        digest = _validate_sha256(sha256_hash)
        path = self._blob_path(digest)
        if not path.is_file():
            raise FileNotFoundError(f"Blob not found for SHA-256 {digest}")
        return path.open("rb")

    def exists(self, sha256_hash: str) -> bool:
        """Check whether a blob with the given digest exists."""
        digest = _validate_sha256(sha256_hash)
        return self._blob_path(digest).is_file()

    def delete(self, sha256_hash: str) -> bool:
        """Delete a blob by digest if it exists."""
        digest = _validate_sha256(sha256_hash)
        path = self._blob_path(digest)
        if path.is_file():
            path.unlink()
            return True
        return False

    def verify(self, sha256_hash: str) -> bool:
        """Re-hash the stored blob and verify it matches ``sha256_hash``."""
        digest = _validate_sha256(sha256_hash)
        path = self._blob_path(digest)
        if not path.is_file():
            return False
        hasher = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(_CHUNK_SIZE):
                hasher.update(chunk)
        return hasher.hexdigest().lower() == digest

