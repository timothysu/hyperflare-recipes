# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TrellisMX overlay checkpoint layout and manifest validation.

A TrellisMX release overlays per-layer, per-rank routed-expert sidecars on a
carrier directory. The release root holds the manifest, sidecars, and encoder
transform while the safetensors index, tokenizer, chat template, and generation
configuration live under ``carrier/``.

``TRELLISMX_OVERLAY`` plugs this layout into core Ignition's generic
``CheckpointOverlay`` contract without importing PyTorch, Transformers, or
Heliopause.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ignition.declaration import CheckpointOverlay
from ignition.preparation.checkpoint import (
    checkpoint_assets_root,
    read_overlay_manifest,
)

MANIFEST_NAME = "trellismx-manifest.json"
MANIFEST_SCHEMA = "trellismx.hf-overlay-release.v1"
PER_EXPERT_MANIFEST_SCHEMA = "trellismx-p8-per-expert-release.v2"
PER_EXPERT_FIRST_LAYER = 3
PER_EXPERT_LAST_LAYER = 44
PER_EXPERT_WORLD_SIZE = 4
SUPPORTED_WORLD_SIZES = (1, 2, 4)
PER_EXPERT_SCALE_STORAGES = ("plain", "csf")
CARRIER_DIRECTORY = "carrier"
SIDECAR_DIRECTORY = "sidecars"
# The encoder transform the sidecars pin, which preparation reads beside them.
TRANSFORM_PATH = "design/transform.json"


def sidecar_path(layer: int, rank: int, world_size: int) -> str:
    """Return the release-relative path of one layer and tensor-parallel rank's sidecar."""
    return f"{SIDECAR_DIRECTORY}/p8-layer-{layer:03d}-tp{world_size}-rank-{rank}.safetensors"


def expected_per_expert_sidecars() -> frozenset[str]:
    """Return the 168 release-relative sidecar paths required by a v2 per-expert release."""
    return frozenset(
        sidecar_path(layer, rank, PER_EXPERT_WORLD_SIZE)
        for layer in range(PER_EXPERT_FIRST_LAYER, PER_EXPERT_LAST_LAYER + 1)
        for rank in range(PER_EXPERT_WORLD_SIZE)
    )


def require_trellismx_mtp_support(has_mtp_layer: bool, source: object) -> None:
    """Reject MTP speculation for a TrellisMX release that carries no layer-45 sidecar."""
    if not has_mtp_layer:
        raise ValueError(
            f"{source} ships no MTP layer 45 sidecar; prepare with --speculative-method dflash2 or --no-mtp"
        )


def parse_trellismx_allocation(manifest: Mapping[str, object]) -> dict[int, int]:
    """Return each allocated layer index and the tensor-parallel size it is sliced for."""
    allocation = manifest.get("allocation")
    if not isinstance(allocation, dict) or not allocation:
        raise ValueError("TrellisMX manifest allocation must be a nonempty object of layer indices")
    layers = {}
    for key, world_size in allocation.items():
        try:
            layer = int(key)
        except (TypeError, ValueError) as error:
            raise ValueError(f"allocation keys must be layer indices, got {key!r}") from error
        if key != str(layer) or layer < 0:
            raise ValueError(f"allocation key {key!r} is not the canonical layer index {str(layer)!r}")
        if type(world_size) is not int or world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"TrellisMX manifest allocation entry {key!r}: {world_size!r} is invalid;"
                f" supported world sizes: {SUPPORTED_WORLD_SIZES}"
            )
        layers[layer] = world_size
    return layers


def validate_manifest_files_inventory(
    manifest: Mapping[str, object],
    expected_paths: set[str] | frozenset[str],
    *,
    expected_label: str = "list each expected sidecar once",
) -> int:
    """Validate that ``manifest['files']`` lists each path in ``expected_paths`` once with positive byte size.

    Returns the summed byte count across all listed entries.
    """
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("TrellisMX manifest lists no files")
    listed_paths = []
    total_bytes = 0
    for entry in files:
        path = entry.get("path") if isinstance(entry, dict) else None
        size = entry.get("bytes") if isinstance(entry, dict) else None
        if (
            not isinstance(path, str)
            or not path
            or Path(path).is_absolute()
            or ".." in Path(path).parts
            or type(size) is not int
            or size <= 0
        ):
            raise ValueError(f"TrellisMX manifest file entry {entry!r} is invalid")
        listed_paths.append(path)
        total_bytes += size
    expected = set(expected_paths)
    if len(listed_paths) != len(set(listed_paths)) or set(listed_paths) != expected:
        missing = sorted(expected - set(listed_paths))
        unexpected = sorted(set(listed_paths) - expected)
        repeated = sorted({path for path in listed_paths if listed_paths.count(path) > 1})
        raise ValueError(
            f"TrellisMX manifest files must {expected_label}:"
            f" missing {len(missing)}, unexpected {len(unexpected)}, repeated {len(repeated)}"
        )
    return total_bytes


def validate_trellismx_manifest(manifest: Mapping[str, object]) -> None:
    """Validate that ``manifest['files']`` matches the canonical per-layer, per-rank sidecar inventory.

    The canonical inventory contains exactly one rank-named sidecar for every
    layer and rank declared in ``manifest['allocation']``. Omitted, duplicated,
    respelled, or extra entries raise ``ValueError`` so an incomplete or altered
    download cannot appear complete.
    """
    inventory = {
        sidecar_path(layer, rank, world_size)
        for layer, world_size in parse_trellismx_allocation(manifest).items()
        for rank in range(world_size)
    }
    validate_manifest_files_inventory(
        manifest,
        inventory,
        expected_label="be one sidecar per allocated layer and rank",
    )


def validate_per_expert_trellismx_manifest(manifest: Mapping[str, object]) -> None:
    """Validate a ``trellismx-p8-per-expert-release.v2`` manifest."""
    if manifest.get("schema") != PER_EXPERT_MANIFEST_SCHEMA:
        raise ValueError(f"unexpected per-expert TrellisMX schema: {manifest.get('schema')!r}")
    counts = manifest.get("counts")
    if not isinstance(counts, dict) or not counts:
        raise ValueError("per-expert TrellisMX manifest must declare rate counts")
    for rate, count in counts.items():
        if rate not in ("k2", "p25", "k3", "k4") or type(count) is not int or count < 0:
            raise ValueError(f"invalid per-expert TrellisMX count {rate!r}: {count!r}")
    if sum(counts.values()) <= 0:
        raise ValueError(f"per-expert TrellisMX manifest counts must sum to a positive integer, got {counts!r}")
    assign = manifest.get("assignment_sha256")
    if not isinstance(assign, str) or len(assign) != 64 or any(c not in "0123456789abcdef" for c in assign):
        raise ValueError("per-expert TrellisMX manifest must declare a 64-hex assignment_sha256")
    scale_storage = manifest.get("scale_storage")
    if scale_storage not in PER_EXPERT_SCALE_STORAGES:
        raise ValueError(
            f"per-expert TrellisMX scale_storage must be one of {PER_EXPERT_SCALE_STORAGES}, got {scale_storage!r}"
        )
    total_bytes = manifest.get("total_sidecar_bytes")
    if type(total_bytes) is not int or total_bytes <= 0:
        raise ValueError(f"per-expert TrellisMX total_sidecar_bytes must be positive int, got {total_bytes!r}")


TRELLISMX_OVERLAY = CheckpointOverlay(
    manifest=MANIFEST_NAME,
    schema=MANIFEST_SCHEMA,
    assets_subdir=CARRIER_DIRECTORY,
    required_files=(TRANSFORM_PATH,),
)

TRELLISMX_PER_EXPERT_OVERLAY = CheckpointOverlay(
    manifest=MANIFEST_NAME,
    schema=PER_EXPERT_MANIFEST_SCHEMA,
    assets_subdir="",
    required_files=(),
)


def trellismx_assets_root(root: str | Path) -> Path:
    """Return the directory holding ``root``'s safetensors index and frontend assets.

    Returns ``root / carrier`` for v1 overlay releases and ``root`` for both
    v2 per-expert releases (root-level BF16 carrier) and plain checkpoints.
    """
    resolved = Path(root).expanduser()
    v1_manifest = read_overlay_manifest(resolved, TRELLISMX_OVERLAY)
    if v1_manifest is not None:
        return checkpoint_assets_root(resolved, TRELLISMX_OVERLAY, manifest=v1_manifest)
    return resolved


def trellismx_files_present(root: str | Path, *, manifest: dict | None = None) -> bool:
    """Report whether all 168 v2 per-expert sidecar files exist with positive sizes summing to total_sidecar_bytes.

    When ``manifest`` is provided, use that already-validated manifest instead of re-reading it from disk.
    """
    if manifest is None:
        per_expert = read_overlay_manifest(root, TRELLISMX_PER_EXPERT_OVERLAY)
        if per_expert is None:
            return False
        validate_per_expert_trellismx_manifest(per_expert)
    else:
        per_expert = manifest
    sidecars_dir = Path(root).expanduser() / SIDECAR_DIRECTORY
    if not sidecars_dir.is_dir():
        return False
    expected = expected_per_expert_sidecars()
    present = {
        f"{SIDECAR_DIRECTORY}/{entry.name}": entry.stat().st_size
        for entry in sidecars_dir.iterdir()
        if entry.is_file() and entry.name.endswith(".safetensors")
    }
    return (
        set(present) == expected
        and all(size > 0 for size in present.values())
        and sum(present.values()) == int(per_expert["total_sidecar_bytes"])
    )


__all__ = [
    "CARRIER_DIRECTORY", "MANIFEST_NAME", "MANIFEST_SCHEMA",
    "PER_EXPERT_FIRST_LAYER", "PER_EXPERT_LAST_LAYER", "PER_EXPERT_MANIFEST_SCHEMA",
    "PER_EXPERT_SCALE_STORAGES", "PER_EXPERT_WORLD_SIZE", "SIDECAR_DIRECTORY",
    "SUPPORTED_WORLD_SIZES", "TRANSFORM_PATH", "TRELLISMX_OVERLAY",
    "TRELLISMX_PER_EXPERT_OVERLAY", "expected_per_expert_sidecars",
    "parse_trellismx_allocation", "require_trellismx_mtp_support", "sidecar_path",
    "trellismx_assets_root", "trellismx_files_present",
    "validate_manifest_files_inventory",
    "validate_per_expert_trellismx_manifest", "validate_trellismx_manifest",
]
