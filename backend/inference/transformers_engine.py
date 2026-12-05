"""``transformers`` engine adapter (GPU-only, remote code hard-disabled)."""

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
    RuntimeAdmissionError,
    RuntimeGenerationError,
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

    def generate_stream(
        self,
        loaded: LoadedModel,
        request: GenerationRequest,
        stop: threading.Event | None = None,
    ) -> Iterator[str]:
        """Stream one reply with ``TextIteratorStreamer`` on a worker thread."""
        handle = loaded.handle
        if not isinstance(handle, tuple) or len(handle) != 2:
            raise RuntimeGenerationError(
                "The model handle is no longer resident; load the model again."
            )
        model, tokenizer = handle

        from transformers import (
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        encoded = tokenizer(request.prompt, return_tensors="pt")
        device = getattr(model, "device", None)
        if device is not None:
            encoded = {key: value.to(device) for key, value in encoded.items()}

        class StopRequested(StoppingCriteria):
            """Let a disconnected client end the loop at the next step."""

            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return stop is not None and stop.is_set()

        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        kwargs: dict[str, object] = {
            **encoded,
            "streamer": streamer,
            "max_new_tokens": request.max_new_tokens,
            "stopping_criteria": StoppingCriteriaList([StopRequested()]),
        }
        if request.temperature > 0:
            kwargs.update(
                do_sample=True,
                temperature=request.temperature,
                top_p=request.top_p,
            )
        else:
            kwargs["do_sample"] = False

        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is not None:
            kwargs["pad_token_id"] = pad_token_id
        elif tokenizer.eos_token_id is not None:
            kwargs["pad_token_id"] = tokenizer.eos_token_id

        failure: list[BaseException] = []

        def run() -> None:
            try:
                model.generate(**kwargs)
            except BaseException as error:  # reported to the consumer below
                failure.append(error)
            finally:
                streamer.end()

        worker = threading.Thread(
            target=run, name="mandala-generate", daemon=True
        )
        worker.start()
        try:
            for delta in streamer:
                if delta:
                    yield delta
        finally:
            # A closed consumer stops the loop through ``stop``; do not wait on
            # a generate() that may still be finishing its current step.
            worker.join(timeout=5)

        if failure:
            raise RuntimeGenerationError(
                f"transformers generation failed: {failure[0]}"
            ) from failure[0]

    def context_length(self, loaded: LoadedModel) -> int:
        """The registered window, else the model config's positional limit."""
        if loaded.target.context_length:
            return loaded.target.context_length
        handle = loaded.handle
        if isinstance(handle, tuple) and len(handle) == 2:
            config = getattr(handle[0], "config", None)
            for attribute in (
                "max_position_embeddings",
                "n_positions",
                "max_sequence_length",
            ):
                value = getattr(config, attribute, None)
                if isinstance(value, int) and 0 < value < 10_000_000:
                    return value
        return DEFAULT_CONTEXT_LENGTH

    def render_chat(
        self, loaded: LoadedModel, messages: Sequence[ChatTurn]
    ) -> str:
        """Apply the tokenizer's chat template, the way the model was trained.

        A tokenizer without a template raises; falling back to the plain
        transcript keeps such a checkpoint usable instead of failing the turn.
        """
        handle = loaded.handle
        if isinstance(handle, tuple) and len(handle) == 2:
            tokenizer = handle[1]
            try:
                return tokenizer.apply_chat_template(
                    [
                        {"role": turn.role, "content": turn.content}
                        for turn in messages
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                # No template, or a template this transformers version cannot
                # render; the base transcript is the honest fallback.
                pass
        return super().render_chat(loaded, messages)

    def count_tokens(self, loaded: LoadedModel, text: str) -> int | None:
        handle = loaded.handle
        if not isinstance(handle, tuple) or len(handle) != 2:
            return None
        try:
            return len(handle[1].encode(text, add_special_tokens=False))
        except Exception:  # pragma: no cover - a tokenizer that cannot encode
            return None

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
