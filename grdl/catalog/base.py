# -*- coding: utf-8 -*-
"""
Catalog Base - Abstract interface for artifact catalog storage backends.

Defines the ``ArtifactCatalogBase`` ABC that all catalog index backends
(SQLite, YAML, federated, remote HTTP, or mounted filesystem) satisfy.

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from grdl.catalog.models import Artifact, Catalogable


class ArtifactCatalogBase(ABC):
    """Abstract interface for artifact catalog storage backends.

    Defines the contract for storing, retrieving, searching, and
    managing GRDL processor, GRDK workflow, and federated artifact metadata.
    """

    @abstractmethod
    def add_artifact(self, artifact: Artifact) -> int:
        """Add or replace an artifact in the catalog and return its ID."""
        ...

    @abstractmethod
    def remove_artifact(self, name: str, version: str) -> bool:
        """Remove an artifact by name and version."""
        ...

    @abstractmethod
    def get_artifact(self, name: str, version: str) -> Artifact | None:
        """Retrieve a specific artifact by name and version."""
        ...

    @abstractmethod
    def list_artifacts(
        self,
        artifact_type: str | None = None,
    ) -> list[Artifact]:
        """List all artifacts, optionally filtered by ``artifact_type``."""
        ...

    @abstractmethod
    def search(self, query: str) -> list[Artifact]:
        """Search artifacts by text query."""
        ...

    @abstractmethod
    def search_by_tags(self, tags: dict[str, str]) -> list[Artifact]:
        """Search artifacts by tag key-value pairs (AND logic)."""
        ...

    @abstractmethod
    def update_remote_version(
        self,
        artifact_id: int,
        source: str,
        latest_version: str,
    ) -> None:
        """Record the latest remote version for an artifact."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Release any resources held by the catalog backend."""
        ...

    # --- Default implementations ---

    def add_catalogable(self, item: Catalogable) -> int:
        """Convert a ``Catalogable`` object to an ``Artifact`` and store it."""
        return self.add_artifact(item.to_catalog_artifact())

    def get_alternatives(
        self,
        name: str,
        version: str,
    ) -> list[dict[str, Any]]:
        """Return alternative processor entries for the given artifact."""
        return []

    def set_alternatives(
        self,
        name: str,
        version: str,
        alternatives: list[dict[str, Any]],
    ) -> None:
        """Set alternative processor entries for the given artifact."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support set_alternatives"
        )

    def get_param_schema(
        self,
        name: str,
        version: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the JSON Schema for a processor's tunable parameters."""
        if version is not None:
            artifact = self.get_artifact(name, version)
            if artifact is not None:
                return artifact.param_schema
            return None

        for artifact in self.list_artifacts(artifact_type="grdl_processor"):
            if artifact.name == name:
                return artifact.param_schema
        return None

    def __enter__(self) -> ArtifactCatalogBase:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

