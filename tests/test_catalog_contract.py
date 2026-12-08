# -*- coding: utf-8 -*-
"""Tests for the canonical ``grdl.catalog`` contracts and ``catalog_builder``."""

from __future__ import annotations

import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from grdl.catalog import (
    BLOBS_DIRNAME,
    CATALOG_LAYOUT_VERSION,
    DEFAULT_DB_FILENAME,
    DEFAULT_INDEX_FILENAME,
    WAL_DIRNAME,
    Artifact,
    ArtifactBlobStore,
    ArtifactCatalogBase,
    Catalogable,
    CatalogArtifact,
    FileSystemBlobStore,
    UpdateResult,
)
from grdl.discovery.catalog_builder import build_catalog_artifacts


class _InMemoryCatalog(ArtifactCatalogBase):
    """Minimal concrete ``ArtifactCatalogBase`` for contract testing."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], Artifact] = {}
        self._next_id = 1
        self.closed = False

    def add_artifact(self, artifact: Artifact) -> int:
        if artifact.id is None:
            artifact.id = self._next_id
            self._next_id += 1
        self._items[(artifact.name, artifact.version)] = artifact
        return artifact.id

    def remove_artifact(self, name: str, version: str) -> bool:
        return self._items.pop((name, version), None) is not None

    def get_artifact(self, name: str, version: str) -> Artifact | None:
        return self._items.get((name, version))

    def list_artifacts(self, artifact_type: str | None = None) -> list[Artifact]:
        items = list(self._items.values())
        if artifact_type is not None:
            items = [a for a in items if a.artifact_type == artifact_type]
        return items

    def search(self, query: str) -> list[Artifact]:
        q = query.lower()
        return [
            a
            for a in self._items.values()
            if q in a.name.lower() or q in a.description.lower()
        ]

    def search_by_tags(self, tags: dict[str, str]) -> list[Artifact]:
        return [
            a
            for a in self._items.values()
            if all(v in a.tags.get(k, []) for k, v in tags.items())
        ]

    def update_remote_version(
        self,
        artifact_id: int,
        source: str,
        latest_version: str,
    ) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _DummyWorkflow:
    """Minimal object satisfying the ``Catalogable`` protocol."""

    def to_catalog_artifact(self) -> Artifact:
        return Artifact(
            name="sar_change_workflow",
            version="1.0.0",
            artifact_type="grdk_workflow",
            description="Sample workflow",
            yaml_definition="steps: []\n",
            tags={"modality": ["SAR"]},
        )


class TestArtifactModel:
    """Contract tests for ``Artifact`` and ``Catalogable``."""

    def test_artifact_types_and_alias(self) -> None:
        assert CatalogArtifact is Artifact
        proc = Artifact(
            name="MyDetector",
            version="0.1.0",
            artifact_type="grdl_processor",
            processor_class="pkg.MyDetector",
            processor_type="detector",
        )
        wf = Artifact(
            name="MyWorkflow",
            version="1.0.0",
            artifact_type="grdk_workflow",
            yaml_definition="steps: []",
        )
        custom = Artifact(
            name="CalibrationLut",
            version="2.0.0",
            artifact_type="calibration_lut",
            payload={"sensor": "NISAR"},
        )
        assert proc.artifact_type == "grdl_processor"
        assert wf.artifact_type == "grdk_workflow"
        assert custom.artifact_type == "calibration_lut"
        assert custom.payload == {"sensor": "NISAR"}

    @pytest.mark.parametrize("bad_type", ["", "   ", None])
    def test_empty_artifact_type_raises(self, bad_type: object) -> None:
        with pytest.raises(ValueError, match="artifact_type"):
            Artifact(name="Bad", version="1.0.0", artifact_type=bad_type)  # type: ignore[arg-type]

    def test_round_trip_dict_including_distribution_fields(self) -> None:
        digest = "a" * 64
        original = Artifact(
            id=42,
            name="CoherentChange",
            version="1.2.3",
            artifact_type="grdl_processor",
            description="Detects coherent changes",
            author="geoint.org",
            license="MIT",
            pypi_package="org-sar-detect",
            conda_package="org-sar-detect",
            conda_channel="conda-forge",
            processor_class="org_sar_detect.CoherentChange",
            processor_version="1.2.3",
            processor_type="detector",
            tags={"modality": ["SAR"], "category": ["detection"]},
            requires_global_pass=True,
            alternatives=[{"processor_name": "Fallback", "priority": 1, "compatibility_notes": "CPU"}],
            param_schema={"type": "object", "properties": {"threshold": {"type": "number"}}},
            input_type="raster",
            output_type="detection_set",
            output_ports={"mask": "raster"},
            kwarg_inputs={"reference": "raster"},
            sha256_hash=digest,
            dependencies=["grdl>=0.8.1", "numpy>=2.0.0"],
            published_at="2026-12-08T10:00:00Z",
            source_catalog="https://catalog.example.mil/api/v1",
            payload={"custom_key": [1, 2, 3]},
        )

        serialized = original.to_dict()
        restored = Artifact.from_dict(serialized)

        assert restored.to_dict() == serialized
        assert restored.sha256_hash == digest
        assert restored.dependencies == ["grdl>=0.8.1", "numpy>=2.0.0"]
        assert restored.published_at == "2026-12-08T10:00:00Z"
        assert restored.source_catalog == "https://catalog.example.mil/api/v1"
        assert restored.payload == {"custom_key": [1, 2, 3]}

    def test_update_result_repr(self) -> None:
        art = Artifact(name="p", version="1.0.0", artifact_type="grdl_processor")
        up_to_date = UpdateResult(art, "pypi", "1.0.0")
        avail = UpdateResult(art, "pypi", "1.0.0", latest_version="1.1.0", update_available=True)
        assert "up to date" in repr(up_to_date)
        assert "1.1.0" in repr(avail)

    def test_catalogable_protocol_and_add_catalogable(self) -> None:
        wf = _DummyWorkflow()
        assert isinstance(wf, Catalogable)

        with _InMemoryCatalog() as cat:
            art_id = cat.add_catalogable(wf)
            assert art_id == 1
            stored = cat.get_artifact("sar_change_workflow", "1.0.0")
            assert stored is not None
            assert stored.artifact_type == "grdk_workflow"
            assert stored.yaml_definition == "steps: []\n"
        assert cat.closed is True


class TestFileSystemBlobStore:
    """Contract tests for ``ArtifactBlobStore`` and ``FileSystemBlobStore``."""

    def test_layout_constants(self) -> None:
        assert CATALOG_LAYOUT_VERSION == 1
        assert BLOBS_DIRNAME == "blobs"
        assert WAL_DIRNAME == "wal"
        assert DEFAULT_INDEX_FILENAME == "catalog.yaml"
        assert DEFAULT_DB_FILENAME == "catalog.db"

    def test_put_get_open_verify_delete_and_idempotency(self, tmp_path: Path) -> None:
        store = FileSystemBlobStore(tmp_path)
        assert isinstance(store, ArtifactBlobStore)

        payload = b"wheel-binary-contents-" * 500
        expected = hashlib.sha256(payload).hexdigest()

        digest1 = store.put(io.BytesIO(payload))
        digest2 = store.put(io.BytesIO(payload))
        assert digest1 == expected
        assert digest2 == expected

        expected_path = tmp_path / "blobs" / expected[0:2] / expected[2:4] / expected
        blob_path = store.get(expected.upper())
        assert blob_path == expected_path
        assert store.exists(expected)
        assert store.verify(expected)

        with store.open(expected) as f:
            assert f.read() == payload

        # Detect corruption via verify()
        expected_path.write_bytes(b"corrupted")
        assert store.verify(expected) is False

        assert store.delete(expected) is True
        assert store.delete(expected) is False
        assert store.get(expected) is None
        assert store.verify(expected) is False

        with pytest.raises(FileNotFoundError):
            store.open(expected)

    @pytest.mark.parametrize(
        "bad_digest",
        [
            "",
            "abc",
            "../" + "a" * 61,
            "z" * 64,
            "a" * 63,
            "a" * 65,
        ],
    )
    def test_invalid_hash_or_traversal_rejected(self, tmp_path: Path, bad_digest: str) -> None:
        store = FileSystemBlobStore(tmp_path)
        for fn in (store.get, store.open, store.exists, store.delete, store.verify):
            with pytest.raises(ValueError, match="SHA-256"):
                fn(bad_digest)

    def test_concurrent_puts(self, tmp_path: Path) -> None:
        store = FileSystemBlobStore(tmp_path)
        payloads = [f"artifact-{i % 4}".encode() * 100 for i in range(16)]
        expected = [hashlib.sha256(p).hexdigest() for p in payloads]

        with ThreadPoolExecutor(max_workers=8) as pool:
            digests = list(pool.map(lambda p: store.put(io.BytesIO(p)), payloads))

        assert digests == expected
        for d in set(digests):
            assert store.verify(d) is True


class TestCatalogBuilderIntegration:
    """Verify ``catalog_builder.build_catalog_artifacts`` produces valid ``Artifact``s."""

    def test_build_catalog_artifacts_for_grdl(self) -> None:
        artifacts = build_catalog_artifacts("grdl")
        assert len(artifacts) > 0
        assert all(isinstance(a, Artifact) for a in artifacts)
        assert all(a.artifact_type == "grdl_processor" for a in artifacts)
        assert all(a.processor_class for a in artifacts)

