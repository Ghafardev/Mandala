"""``transformers`` engine adapter (GPU-only, remote code hard-disabled)."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from .base import (
    LoadedModel,
    LoadTarget,
    ModelRuntime,
    RuntimeAdmissionError,
    RuntimeLoadError,
)


class TransformersEngine(ModelRuntime):
    engine = "transformers"

    def unavailable_reason(self) -> str | None:
        if find_spec("torch") is None:
            return "PyTorch is not installed; transformers loads are unavailable."
        if find_spec("transformers") is None:
            return (
                "The transformers inference package is not installed; install the "
                "inference dependencies from requirements.txt."
            )
        return None

    def load(self, target: LoadTarget) -> LoadedModel:
        self._require_available()

        if target.source_ref.lower().endswith(".gguf"):
            raise RuntimeLoadError(
                "GGUF files load with engine llama_cpp; re-register the model with that engine."
            )
        if target.source_kind == "local_path" and not Path(target.source_ref).is_dir():
            raise RuntimeLoadError(f"Model directory does not exist: {target.source_ref}")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeAdmissionError(
                "No CUDA or ROCm GPU is available to PyTorch."
            )

        dtype = getattr(torch, target.dtype, None)
        if dtype is None:
            raise RuntimeLoadError(f"Unsupported dtype: {target.dtype}")

        model_kwargs: dict[str, object] = {
            "torch_dtype": dtype,
            "device_map": "auto",
            "trust_remote_code": False,
            "low_cpu_mem_usage": True,
        }
        if target.quantization in {"int8", "int4"}:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=target.quantization == "int8",
                load_in_4bit=target.quantization == "int4",
            )

        try:
            model = AutoModelForCausalLM.from_pretrained(target.source_ref, **model_kwargs)
            tokenizer = AutoTokenizer.from_pretrained(
                target.source_ref, trust_remote_code=False
            )
        except Exception as error:
            raise RuntimeLoadError(
                f"transformers could not load {target.display_name}: {error}"
            ) from error

        device = str(next(model.parameters()).device)
        vram_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
            if parameter.device.type == "cuda"
        )
        return LoadedModel(
            target=target,
            adapter=self.engine,
            device=device,
            handle=(model, tokenizer),
            vram_bytes=vram_bytes or None,
        )

    def unload(self, loaded: LoadedModel) -> None:
        handle = loaded.handle
        loaded.handle = None
        del handle

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - best-effort allocator cleanup
            # The handle is already released; a failing cache purge must not
            # turn a successful unload into a reported failure.
            pass
