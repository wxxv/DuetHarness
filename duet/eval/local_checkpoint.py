"""Resolve a locally exported checkpoint into the files evaluation needs.

The official loop talks to Tinker. The directories under `checkpoints/` are the
offline copy of that: a frozen harness, a LoRA adapter, and (sometimes) a merged
HF tree. This module is the only place that knows those layouts, so a serve
script and a local eval cannot drift onto different adapters.

A path may be any of: a `C*_r*` directory, a run root with `BEST`, an SFT dump
with `merged/` / `tinker_adapter/`, or a raw HF weight directory. Recorded
absolute paths that contain `/checkpoints/` are rewritten onto this repo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from duet.config import POLICY_MODEL, REPO_ROOT

CHECKPOINTS_ROOT = REPO_ROOT / "checkpoints"


class CheckpointError(ValueError):
    """The path does not name a usable local policy–harness pair."""


@dataclass(frozen=True)
class LocalBundle:
    """What a local eval or a vLLM launch actually opens."""

    checkpoint_dir: Path
    tag: str
    n: int | None
    run: str
    harness_source: str
    recorded_fingerprint: str | None
    base_model: str
    policy_adapter: Path | None
    editor_adapter: Path | None
    merged_model: Path | None
    meta: dict[str, Any]
    export: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_dir": str(self.checkpoint_dir),
            "tag": self.tag,
            "n": self.n,
            "run": self.run,
            "harness_source": self.harness_source,
            "recorded_fingerprint": self.recorded_fingerprint,
            "base_model": self.base_model,
            "policy_adapter": None if self.policy_adapter is None else str(self.policy_adapter),
            "editor_adapter": None if self.editor_adapter is None else str(self.editor_adapter),
            "merged_model": None if self.merged_model is None else str(self.merged_model),
        }

    def weights_dir(self) -> Path:
        """The HF directory a server should load as the base (or merged) model.

        LoRA is applied on top of this when `policy_adapter` is set and
        `merged_model` is not. A HuggingFace id is not a directory; the serve
        script refuses that rather than downloading a second copy of the base.
        """
        if self.merged_model is not None:
            return self.merged_model
        path = Path(self.base_model)
        if path.is_dir() and (path / "config.json").exists():
            return path
        raise CheckpointError(
            f"{self.base_model} is not a local HF directory. Pass --base-model "
            f"checkpoints/Qwen3.5-9B (or merge the adapter first)."
        )


def relocate(raw: str | Path | None) -> Path | None:
    """Map an exported path onto this tree, or None if it named a sentinel."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in {"h0", "empty"}:
        return None
    path = Path(text)
    if path.exists():
        return path.resolve()
    marker = "/checkpoints/"
    if marker in text:
        candidate = CHECKPOINTS_ROOT / text.split(marker, 1)[1]
        if candidate.exists():
            return candidate.resolve()
    return path


def resolve_checkpoint_dir(raw: str | Path) -> Path:
    """Turn a user-supplied name into the directory that holds `meta.json` or weights."""
    text = str(raw).strip()
    candidates = [Path(text), REPO_ROOT / text, CHECKPOINTS_ROOT / text]
    path = next((item for item in candidates if item.exists()), None)
    if path is None:
        raise CheckpointError(
            f"{raw!r} is not a checkpoint. Tried {', '.join(str(item) for item in candidates)}"
        )
    path = path.resolve()
    if path.is_file():
        path = path.parent
    if (path / "meta.json").exists():
        return path
    best = path / "BEST"
    if best.exists():
        return best.resolve()
    return path


def resolve_local_checkpoint(
    raw: str | Path,
    *,
    base_model: str | None = None,
    harness: str | None = None,
) -> LocalBundle:
    """Read one local checkpoint. Overrides win over whatever the export recorded."""
    directory = resolve_checkpoint_dir(raw)
    if (directory / "meta.json").exists():
        bundle = _from_meta(directory)
    elif (directory / "export.json").exists():
        bundle = _from_export_root(directory)
    elif _looks_like_hf(directory):
        bundle = _from_hf_dir(directory)
    else:
        raise CheckpointError(
            f"{directory} has no meta.json, export.json, or HF config.json"
        )
    if base_model:
        relocated = relocate(base_model)
        bundle = _replace(bundle, base_model=str(relocated or base_model))
    if harness:
        bundle = _replace(bundle, harness_source=harness, recorded_fingerprint=None)
    return bundle


def default_base_model() -> str:
    local = CHECKPOINTS_ROOT / "Qwen3.5-9B"
    if _looks_like_hf(local):
        return str(local)
    return POLICY_MODEL.base_model


def _from_meta(directory: Path) -> LocalBundle:
    meta = json.loads((directory / "meta.json").read_text())
    export = _load_export(directory.parent)
    policy = meta.get("policy") or {}
    editor = meta.get("editor") or {}
    harness_file = directory / "harness.json"
    harness_source = (
        str(harness_file)
        if harness_file.exists()
        else _harness_source(meta.get("harness_local"), meta.get("harness_path"))
    )
    return LocalBundle(
        checkpoint_dir=directory,
        tag=str(meta.get("tag") or directory.name),
        n=_as_int(meta.get("n")),
        run=directory.parent.name,
        harness_source=harness_source,
        recorded_fingerprint=meta.get("harness_fingerprint"),
        base_model=_base_from_export(export),
        policy_adapter=_adapter_from(directory, policy, names=("peft_adapter", "tinker_adapter")),
        editor_adapter=_adapter_from(
            directory, editor, names=("editor_peft_adapter", "editor_tinker_adapter")
        ),
        merged_model=_existing_dir(directory / "merged"),
        meta=meta,
        export=export,
    )


def _from_export_root(directory: Path) -> LocalBundle:
    export = json.loads((directory / "export.json").read_text())
    if "checkpoints" in export:
        raise CheckpointError(
            f"{directory} is a run export; pass {directory / 'BEST'} (or a C*_r* directory)"
        )
    adapter = _first_existing(
        relocate(export.get("adapter_dir")),
        directory / "peft_adapter",
        directory / "tinker_adapter",
    )
    merged = _first_existing(relocate(export.get("merged_dir")), directory / "merged")
    return LocalBundle(
        checkpoint_dir=directory,
        tag=directory.name,
        n=None,
        run=directory.name,
        harness_source="h0",
        recorded_fingerprint=None,
        base_model=_base_from_export(export),
        policy_adapter=adapter,
        editor_adapter=None,
        merged_model=merged,
        meta={},
        export=export,
    )


def _from_hf_dir(directory: Path) -> LocalBundle:
    return LocalBundle(
        checkpoint_dir=directory,
        tag=directory.name,
        n=None,
        run=directory.name,
        harness_source="h0",
        recorded_fingerprint=None,
        base_model=str(directory),
        policy_adapter=None,
        editor_adapter=None,
        merged_model=directory if (directory / "model.safetensors.index.json").exists() else None,
        meta={},
        export=None,
    )


def _harness_source(local: Any, recorded: Any) -> str:
    relocated = relocate(local) or relocate(recorded)
    if relocated is not None and relocated.exists():
        return str(relocated)
    if recorded in {"h0", "empty"}:
        return str(recorded)
    if recorded in (None, ""):
        return "h0"
    raise CheckpointError(f"harness {recorded!r} is recorded but missing on disk")


def _adapter_from(directory: Path, side: dict[str, Any], *, names: tuple[str, ...]) -> Path | None:
    for name in names:
        found = _existing_dir(directory / name)
        if found is not None:
            return found
    cache = relocate((side or {}).get("cache"))
    if cache is None:
        return None
    for name in ("peft_adapter", "tinker_adapter"):
        found = _existing_dir(cache / name)
        if found is not None:
            return found
    return None


def _base_from_export(export: dict[str, Any] | None) -> str:
    if export:
        relocated = relocate(export.get("base_model"))
        if relocated is not None and relocated.exists():
            return str(relocated)
        recorded = export.get("base_model")
        if recorded:
            return str(recorded)
    return default_base_model()


def _load_export(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "export.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _looks_like_hf(directory: Path) -> bool:
    return directory.is_dir() and (directory / "config.json").exists()


def _existing_dir(path: Path | None) -> Path | None:
    if path is None:
        return None
    if path.exists():
        return path.resolve()
    return None


def _first_existing(*paths: Path | None) -> Path | None:
    for path in paths:
        found = _existing_dir(path)
        if found is not None:
            return found
    return None


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _replace(bundle: LocalBundle, **changes: Any) -> LocalBundle:
    payload = {field: getattr(bundle, field) for field in bundle.__dataclass_fields__}
    payload.update(changes)
    return LocalBundle(**payload)
