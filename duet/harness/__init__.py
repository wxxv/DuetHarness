"""The editable agent harness: hook lifecycle, sandbox, patch algebra."""

from duet.harness.hooks import (
    HOOK_NAMES,
    HOOK_ON_AFTER_FEEDBACK,
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_BEFORE_COMMIT,
    HOOK_ON_BEFORE_DECISION,
    HOOK_ON_EPISODE_START,
)
from duet.harness.patch import Patch, PatchError, apply_patch, validate_patch
from duet.harness.runtime import HarnessRuntime
from duet.harness.spec import HarnessSpec, HookEntry

__all__ = [
    "HOOK_NAMES",
    "HOOK_ON_AFTER_FEEDBACK",
    "HOOK_ON_BEFORE_ACTION",
    "HOOK_ON_BEFORE_COMMIT",
    "HOOK_ON_BEFORE_DECISION",
    "HOOK_ON_EPISODE_START",
    "HarnessRuntime",
    "HarnessSpec",
    "HookEntry",
    "Patch",
    "PatchError",
    "apply_patch",
    "validate_patch",
]
