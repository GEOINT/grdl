# GRDL Artifact Catalog Contract & Filesystem Layout

This document defines the canonical contracts and on-disk storage layout shared across the GRDL ecosystem:

1. **`grdl` (`grdl.catalog`)** — Dependency-free contracts, data models, protocols, and filesystem blob store interface.
2. **`grdl-catalog`** — Server-side implementation (FastAPI REST + WebSocket push sync, PKI auth, WAL, sneakernet bundles, and upstream curation/merging across multiple catalogs).
3. **`grdl-runtime`** — Client-side implementation (transparent HTTP or direct mounted-filesystem access, local SQLite cache/store, and `Workflow` serialization via `Catalogable`).

---

## 1. Core Contracts (`grdl.catalog`)

### `Artifact` (alias `CatalogArtifact`)
Defined in `grdl.catalog.models.Artifact`. Represents a catalogable component, workflow, or external artifact with an open, non-empty `artifact_type: str` (e.g., `"grdl_processor"`, `"grdk_workflow"`).

Key field groups:
- **Identity & Packaging:** `id`, `name`, `version`, `artifact_type`, `description`, `author`, `license`, `pypi_package`, `conda_package`, `conda_channel`.
- **Processor Metadata:** `processor_class`, `processor_version`, `processor_type`, `requires_global_pass`, `alternatives`, `param_schema` (JSON Schema draft 2020-12), `input_type`, `output_type`, `output_ports`, `kwarg_inputs`.
- **Workflow Metadata:** `yaml_definition`, `python_dsl`.
- **Curation & Distribution:** `tags` (`dict[str, list[str]]`), `sha256_hash` (64-char lowercase hex), `dependencies` (`list[str]`), `published_at` (ISO-8601 UTC string), `source_catalog` (upstream identifier/URI), `payload` (`dict[str, Any]` for extensible type-specific data).

Round-trip serialization is provided by `Artifact.to_dict()` and `Artifact.from_dict(data)`.

### `Catalogable` Protocol
Defined in `grdl.catalog.models.Catalogable` (`@runtime_checkable`):

```python
class Catalogable(Protocol):
    def to_catalog_artifact(self) -> Artifact: ...
```

Types outside `grdl` (such as `grdl-runtime`'s `Workflow` / `WorkflowDefinition`) implement `to_catalog_artifact()` without requiring `grdl` to import orchestration or execution modules.

### `ArtifactCatalogBase`
Defined in `grdl.catalog.base.ArtifactCatalogBase`. Abstract interface for all index backends (`YamlArtifactCatalog`, `SqliteArtifactCatalog`, `FederatedArtifactCatalog`, remote HTTP clients, and mounted filesystem clients):
- `add_artifact(artifact: Artifact) -> int`
- `add_catalogable(item: Catalogable) -> int` (default helper delegating to `add_artifact(item.to_catalog_artifact())`)
- `remove_artifact(name: str, version: str) -> bool`
- `get_artifact(name: str, version: str) -> Artifact | None`
- `list_artifacts(artifact_type: str | None = None) -> list[Artifact]`
- `search(query: str) -> list[Artifact]`
- `search_by_tags(tags: dict[str, str]) -> list[Artifact]`
- `update_remote_version(artifact_id: int, source: str, latest_version: str) -> None`
- `get_alternatives` / `set_alternatives` / `get_param_schema`
- `close()` and context manager (`__enter__` / `__exit__`)

### `ArtifactBlobStore` & `FileSystemBlobStore`
Defined in `grdl.catalog.store`. Content-addressed binary storage contract:
- `put(stream: BinaryIO) -> str` (returns lowercase 64-char SHA-256 hex digest)
- `get(sha256_hash: str) -> Path | None`
- `open(sha256_hash: str) -> BinaryIO`
- `exists(sha256_hash: str) -> bool`
- `delete(sha256_hash: str) -> bool`
- `verify(sha256_hash: str) -> bool`

`FileSystemBlobStore` validates every digest against `^[0-9a-fA-F]{64}$` (preventing path traversal), writes atomically via a temp file + `os.replace`, and uses only the Python standard library.

---

## 2. Canonical On-Disk Catalog Layout (`CATALOG_LAYOUT_VERSION = 1`)

When a catalog is stored on a local disk, NFS/SMB share, or sneakernet mount, `grdl-catalog` (writer/server) and `grdl-runtime` (direct filesystem reader) share the following directory layout under `<catalog_root>`:

```text
<catalog_root>/
├── catalog.yaml            # YAML index (DEFAULT_INDEX_FILENAME) or
├── catalog.db              # SQLite index (DEFAULT_DB_FILENAME)
├── blobs/                  # Content-addressed artifacts (BLOBS_DIRNAME)
│   └── <sha256[0:2]>/
│       └── <sha256[2:4]>/
│           └── <sha256>    # Immutable artifact payload (e.g., wheel/archive)
└── wal/                    # Optional date-partitioned WAL (WAL_DIRNAME)
    └── YYYY-MM-DD.jsonl    # Append-only mutation log for sync/mirroring
```

Because this layout and `FileSystemBlobStore` live in `grdl.catalog`, `grdl-runtime` can read indexes and verify/open artifact blobs directly from a mounted `<catalog_root>` without importing `grdl-catalog` or running an HTTP server.

