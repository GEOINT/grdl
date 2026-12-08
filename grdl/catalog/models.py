# -*- coding: utf-8 -*-
"""
Catalog Models - Canonical data models and protocols for GRDL artifacts.

Defines the lightweight, dependency-free ``Artifact`` (aliased as
``CatalogArtifact``), ``UpdateResult``, and ``Catalogable`` protocol
shared across ``grdl``, ``grdl-runtime``, and ``grdl-catalog``.

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


class Artifact:
    """Canonical metadata model for a catalogable GRDL or GRDK artifact.

    Parameters
    ----------
    name : str
        Artifact name.
    version : str
        Semantic version string.
    artifact_type : str
        Open, non-empty artifact type identifier (e.g., ``'grdl_processor'``
        or ``'grdk_workflow'``).
    description : str, optional
        Human-readable description.
    author : str, optional
        Author name.
    license : str, optional
        License identifier.
    pypi_package : str, optional
        PyPI package name.
    conda_package : str, optional
        Conda package name.
    conda_channel : str, optional
        Conda channel (e.g., ``'conda-forge'``).
    processor_class : str, optional
        Fully-qualified Python class path (``grdl_processor``).
    processor_version : str, optional
        ``@processor_version`` value (``grdl_processor``).
    processor_type : str, optional
        Processor category (e.g., ``'transform'``, ``'detector'``,
        ``'decomposition'``, ``'coregistration'``, ``'image_formation'``).
    yaml_definition : str, optional
        Full YAML workflow definition (``grdk_workflow``).
    python_dsl : str, optional
        Full Python DSL source (``grdk_workflow``).
    tags : dict[str, list[str]], optional
        Tag key-value pairs.
    id : int, optional
        Backend-assigned row ID.
    requires_global_pass : bool, optional
        Whether the processor requires a global pass over the full image.
    alternatives : list[dict[str, Any]], optional
        Alternative processor entries with ``processor_name``, ``priority``,
        and ``compatibility_notes`` keys.
    param_schema : dict[str, Any], optional
        JSON Schema (draft 2020-12) describing tunable parameters.
    input_type : str, optional
        Expected input data type.
    output_type : str, optional
        Produced output data type.
    output_ports : dict[str, str], optional
        Named output ports mapping port name to data type.
    kwarg_inputs : dict[str, str], optional
        Named keyword-argument inputs mapping kwarg name to data type.
    sha256_hash : str, optional
        Lowercase hex SHA-256 digest of the packaged artifact blob.
    dependencies : list[str], optional
        Package or artifact dependency specifiers.
    published_at : str, optional
        ISO-8601 UTC timestamp when the artifact version was published.
    source_catalog : str, optional
        Identifier or URI of the upstream catalog that supplied this entry.
    payload : dict[str, Any], optional
        Extensible type-specific metadata payload.
    """

    def __init__(
        self,
        name: str,
        version: str,
        artifact_type: str,
        description: str = "",
        author: str = "",
        license: str = "MIT",
        pypi_package: str | None = None,
        conda_package: str | None = None,
        conda_channel: str | None = None,
        processor_class: str | None = None,
        processor_version: str | None = None,
        processor_type: str | None = None,
        yaml_definition: str | None = None,
        python_dsl: str | None = None,
        tags: dict[str, list[str]] | None = None,
        id: int | None = None,
        requires_global_pass: bool = False,
        alternatives: list[dict[str, Any]] | None = None,
        param_schema: dict[str, Any] | None = None,
        input_type: str | None = None,
        output_type: str | None = None,
        output_ports: dict[str, str] | None = None,
        kwarg_inputs: dict[str, str] | None = None,
        sha256_hash: str | None = None,
        dependencies: list[str] | None = None,
        published_at: str | None = None,
        source_catalog: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(artifact_type, str) or not artifact_type.strip():
            raise ValueError(
                f"artifact_type must be a non-empty string, got {artifact_type!r}"
            )
        self.id = id
        self.name = name
        self.version = version
        self.artifact_type = artifact_type
        self.description = description
        self.author = author
        self.license = license
        self.pypi_package = pypi_package
        self.conda_package = conda_package
        self.conda_channel = conda_channel
        self.processor_class = processor_class
        self.processor_version = processor_version
        self.processor_type = processor_type
        self.yaml_definition = yaml_definition
        self.python_dsl = python_dsl
        self.tags: dict[str, list[str]] = tags or {}
        self.requires_global_pass = requires_global_pass
        self.alternatives: list[dict[str, Any]] = alternatives or []
        self.param_schema: dict[str, Any] | None = param_schema
        self.input_type = input_type
        self.output_type = output_type
        self.output_ports = output_ports
        self.kwarg_inputs = kwarg_inputs
        self.sha256_hash = sha256_hash
        self.dependencies: list[str] = dependencies or []
        self.published_at = published_at
        self.source_catalog = source_catalog
        self.payload: dict[str, Any] = payload or {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize this artifact to a plain JSON/YAML-compatible dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "artifact_type": self.artifact_type,
            "description": self.description,
            "author": self.author,
            "license": self.license,
            "pypi_package": self.pypi_package,
            "conda_package": self.conda_package,
            "conda_channel": self.conda_channel,
            "processor_class": self.processor_class,
            "processor_version": self.processor_version,
            "processor_type": self.processor_type,
            "yaml_definition": self.yaml_definition,
            "python_dsl": self.python_dsl,
            "tags": {k: list(v) for k, v in self.tags.items()},
            "requires_global_pass": self.requires_global_pass,
            "alternatives": [dict(a) for a in self.alternatives],
            "param_schema": dict(self.param_schema) if self.param_schema is not None else None,
            "input_type": self.input_type,
            "output_type": self.output_type,
            "output_ports": dict(self.output_ports) if self.output_ports is not None else None,
            "kwarg_inputs": dict(self.kwarg_inputs) if self.kwarg_inputs is not None else None,
            "sha256_hash": self.sha256_hash,
            "dependencies": list(self.dependencies),
            "published_at": self.published_at,
            "source_catalog": self.source_catalog,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Artifact:
        """Reconstruct an ``Artifact`` from a dictionary representation."""
        return cls(
            name=data["name"],
            version=data["version"],
            artifact_type=data["artifact_type"],
            description=data.get("description", ""),
            author=data.get("author", ""),
            license=data.get("license", "MIT"),
            pypi_package=data.get("pypi_package"),
            conda_package=data.get("conda_package"),
            conda_channel=data.get("conda_channel"),
            processor_class=data.get("processor_class"),
            processor_version=data.get("processor_version"),
            processor_type=data.get("processor_type"),
            yaml_definition=data.get("yaml_definition"),
            python_dsl=data.get("python_dsl"),
            tags=data.get("tags"),
            id=data.get("id"),
            requires_global_pass=bool(data.get("requires_global_pass", False)),
            alternatives=data.get("alternatives"),
            param_schema=data.get("param_schema"),
            input_type=data.get("input_type"),
            output_type=data.get("output_type"),
            output_ports=data.get("output_ports"),
            kwarg_inputs=data.get("kwarg_inputs"),
            sha256_hash=data.get("sha256_hash"),
            dependencies=data.get("dependencies"),
            published_at=data.get("published_at"),
            source_catalog=data.get("source_catalog"),
            payload=data.get("payload"),
        )

    def __repr__(self) -> str:
        return (
            f"Artifact(name={self.name!r}, version={self.version!r}, "
            f"type={self.artifact_type!r})"
        )


CatalogArtifact = Artifact


class UpdateResult:
    """Result of checking a single artifact for updates.

    Parameters
    ----------
    artifact : Artifact
        The artifact that was checked.
    source : str
        Update source (e.g., ``'pypi'`` or ``'conda'``).
    current_version : str
        Currently installed version.
    latest_version : str, optional
        Latest available version, or ``None`` if check failed.
    update_available : bool, optional
        Whether a newer version is available.
    error : str, optional
        Error message if the check failed.
    """

    def __init__(
        self,
        artifact: Artifact,
        source: str,
        current_version: str,
        latest_version: str | None = None,
        update_available: bool = False,
        error: str | None = None,
    ) -> None:
        self.artifact = artifact
        self.source = source
        self.current_version = current_version
        self.latest_version = latest_version
        self.update_available = update_available
        self.error = error

    def __repr__(self) -> str:
        if self.update_available:
            return (
                f"UpdateResult({self.artifact.name!r}: "
                f"{self.current_version} \u2192 {self.latest_version})"
            )
        return f"UpdateResult({self.artifact.name!r}: up to date)"


@runtime_checkable
class Catalogable(Protocol):
    """Protocol for objects that can export themselves as a catalog ``Artifact``."""

    def to_catalog_artifact(self) -> Artifact:
        """Return a canonical ``Artifact`` metadata representation."""
        ...

