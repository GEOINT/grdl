# -*- coding: utf-8 -*-
"""
GRDL Catalog Contracts - Core models, protocols, and storage interfaces.

Provides the dependency-free catalog contracts shared across ``grdl``,
``grdl-runtime``, and ``grdl-catalog``.

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.
"""

from grdl.catalog.base import ArtifactCatalogBase
from grdl.catalog.models import Artifact, Catalogable, CatalogArtifact, UpdateResult
from grdl.catalog.store import (
    BLOBS_DIRNAME,
    CATALOG_LAYOUT_VERSION,
    DEFAULT_DB_FILENAME,
    DEFAULT_INDEX_FILENAME,
    WAL_DIRNAME,
    ArtifactBlobStore,
    FileSystemBlobStore,
)

__all__ = [
    "Artifact",
    "CatalogArtifact",
    "UpdateResult",
    "Catalogable",
    "ArtifactCatalogBase",
    "ArtifactBlobStore",
    "FileSystemBlobStore",
    "CATALOG_LAYOUT_VERSION",
    "BLOBS_DIRNAME",
    "WAL_DIRNAME",
    "DEFAULT_INDEX_FILENAME",
    "DEFAULT_DB_FILENAME",
]

