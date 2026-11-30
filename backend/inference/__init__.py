"""Resident model runtime adapters.

The registry (``backend.model_registry``) owns model *metadata* and lifecycle
state in SQLite. This package owns the engine handle that actually holds the
weights: loading, unloading, and the VRAM admission check that runs before a
load is attempted.

Nothing here fabricates a loaded model. A missing dependency, GPU or source is
reported as a typed failure, and ``ready`` is only written after an adapter
returned a real handle. Token generation arrives in P0-d.
"""
