"""``llama.cpp`` engine adapter for single-file GGUF models.

Unlike the transformers adapter, this one explicitly supports CPU inference:
choosing the engine is the user's opt-in to a CPU load when no GPU is present.
GPU offload is used only when the installed llama.cpp build reports support.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from importlib.util import find_spec
from pathlib import Path

from .base import (
    DEFAULT_CONTEXT_LENGTH,
    ChatTurn,
    GenerationRequest,
    LoadedModel,
    LoadTarget,
    ModelRuntime,
    RuntimeGenerationError,
    RuntimeLoadError,
)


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

    def context_length(self, loaded: LoadedModel) -> int:
        """The context this llama.cpp instance was created with."""
        if loaded.target.context_length:
            return loaded.target.context_length
        n_ctx = getattr(loaded.handle, "n_ctx", None)
        if isinstance(n_ctx, int) and n_ctx > 0:
            return n_ctx
        return DEFAULT_CONTEXT_LENGTH

    def render_chat(
        self, loaded: LoadedModel, messages: Sequence[ChatTurn]
    ) -> str:
        """Apply the GGUF's embedded chat template through llama.cpp.

        The template string ships inside the GGUF metadata; when the installed
        llama.cpp build cannot apply it, the plain transcript is used instead of
        failing the turn.
        """
        payload = [
            {"role": turn.role, "content": turn.content} for turn in messages
        ]
        try:
            from llama_cpp import llama_chat_apply_template

            template = getattr(loaded.handle, "chat_template", None)
            if not template:
                metadata = getattr(loaded.handle, "metadata", None) or {}
                template = metadata.get("tokenizer.chat_template")
            rendered = llama_chat_apply_template(template, payload, add_ass=True)
            if isinstance(rendered, bytes):
                rendered = rendered.decode("utf-8", errors="ignore")
            if rendered:
                return rendered
        except Exception:
            pass
        return super().render_chat(loaded, messages)

    def generate_stream(
        self,
        loaded: LoadedModel,
        request: GenerationRequest,
        stop: threading.Event | None = None,
    ) -> Iterator[str]:
        model = loaded.handle
        if model is None:
            raise RuntimeGenerationError(
                "The model handle is no longer resident; load the model again."
            )

        stream = model.create_completion(
            prompt=request.prompt,
            max_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stream=True,
        )
        for chunk in stream:
            if stop is not None and stop.is_set():
                break
            text = (chunk.get("choices") or [{}])[0].get("text") or ""
            if text:
                yield text

    def unload(self, loaded: LoadedModel) -> None:
        handle = loaded.handle
        loaded.handle = None
        del handle
