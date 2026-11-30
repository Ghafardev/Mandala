"""``llama.cpp`` engine adapter for single-file GGUF models.

Unlike the transformers adapter, this one explicitly supports CPU inference:
choosing the engine is the user's opt-in to a CPU load when no GPU is present.
GPU offload is used only when the installed llama.cpp build reports support.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from .base import LoadedModel, LoadTarget, ModelRuntime, RuntimeLoadError


class LlamaCppEngine(ModelRuntime):
    engine = "llama_cpp"

    def unavailable_reason(self) -> str | None:
        if find_spec("llama_cpp") is None:
            return (
                "The llama-cpp-python package is not installed; GGUF loads are "
                "unavailable."
            )
        return None

    def load(self, target: LoadTarget) -> LoadedModel:
        self._require_available()

        path = Path(target.source_ref)
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise RuntimeLoadError(f"llama.cpp requires an existing .gguf file: {path}")

        import llama_cpp

        supports_gpu = bool(
            getattr(llama_cpp, "llama_supports_gpu_offload", lambda: False)()
        )
        n_gpu_layers = -1 if supports_gpu else 0

        try:
            model = llama_cpp.Llama(
                model_path=str(path),
                n_ctx=target.context_length or 4096,
                n_gpu_layers=n_gpu_layers,
                verbose=False,
            )
        except Exception as error:
            raise RuntimeLoadError(
                f"llama.cpp could not load {target.display_name}: {error}"
            ) from error

        return LoadedModel(
            target=target,
            adapter=self.engine,
            device="gpu" if supports_gpu else "cpu",
            handle=model,
        )

    def unload(self, loaded: LoadedModel) -> None:
        handle = loaded.handle
        loaded.handle = None
        del handle
