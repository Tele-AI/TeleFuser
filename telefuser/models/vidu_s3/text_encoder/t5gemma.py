# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class _EncoderOnlyModel(T5GemmaEncoderModel):
    _keys_to_ignore_on_load_unexpected = [r"^(model\.)?(decoder|lm_head)\."]


class _PipelineEncoder(torch.nn.Module):
    def __init__(self, encoder: torch.nn.Module, devices: tuple[torch.device, ...]) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = encoder.config
        self._stage_inputs: dict[tuple[torch.Tensor, torch.device], torch.Tensor] = {}
        count, extra = divmod(len(encoder.layers), len(devices))

        def place_stage(index: int) -> None:
            device = devices[index]
            first = index * count + min(index, extra)
            end = first + count + (index < extra)
            with torch.cuda.device(device):
                if index == 0:
                    encoder.embed_tokens.to(device)
                    encoder.rotary_emb.to(device)
                if index == len(devices) - 1:
                    encoder.norm.to(device)
                for layer_index in range(first, end):
                    layer = encoder.layers[layer_index]
                    layer.to(device)
                    layer.register_forward_pre_hook(self._stage_hook(device, self._stage_inputs))

        with ThreadPoolExecutor(max_workers=len(devices)) as loader:
            list(loader.map(place_stage, range(len(devices))))

    @staticmethod
    def _stage_hook(device: torch.device, stage_inputs):
        def move_aux(value):
            if isinstance(value, torch.Tensor):
                key = (value, device)
                if key not in stage_inputs:
                    stage_inputs[key] = value.to(device)
                return stage_inputs[key]
            if isinstance(value, tuple):
                return tuple(move_aux(item) for item in value)
            return value

        def move_inputs(_layer, args):
            hidden, *aux = args
            return hidden.to(device), *(move_aux(value) for value in aux)

        return move_inputs

    def forward(self, **kwargs):
        try:
            return self.encoder(**kwargs)
        finally:
            self._stage_inputs.clear()


class T5GemmaTextEncoder:
    """Encode text with the encoder half of a T5Gemma checkpoint.

    Args:
        path: Local directory or Hugging Face repo id.
        device: A CUDA device, or four CUDA indices to select the PP4 stages explicitly.
        dtype: ``"bf16"``, ``"fp16"``, ``"fp32"`` or a ``torch.dtype``.
        max_length: Maximum number of text tokens.
        attn_implementation: Transformers attention backend, e.g. ``"sdpa"``.
        subfolder: Component sub-directory in a multi-component model repo.
        compile: Wrap the encoder with ``torch.compile``.
        tensor_parallel: Use the T5Gemma TP plan in the active CUDA process group.
        pipeline_parallel: Split the encoder into four contiguous CUDA stages.
    """

    # Model placement uses threads that do not inherit the caller's inference mode.
    @torch.inference_mode(False)
    def __init__(
        self,
        path: str,
        device: str | int | list[int] = "cuda",
        dtype: str | torch.dtype = "bf16",
        max_length: int = 4096,
        attn_implementation: str = "sdpa",
        subfolder: str | None = None,
        revision: str | None = None,
        compile: bool = False,
        tensor_parallel: bool = False,
        pipeline_parallel: bool = False,
    ) -> None:
        if tensor_parallel and pipeline_parallel:
            raise ValueError("Choose one T5Gemma parallel mode")
        pipeline_devices = ()
        if pipeline_parallel:
            if isinstance(device, (list, tuple)):
                device_indices = device
            else:
                anchor = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
                if anchor.type != "cuda":
                    raise ValueError("T5Gemma PP4 requires CUDA devices")
                first = anchor.index or 0
                device_indices = range(first, first + 4)
            visible = torch.cuda.device_count()
            if (
                len(device_indices) != 4
                or any(type(index) is not int or not 0 <= index < visible for index in device_indices)
                or len(set(device_indices)) != 4
            ):
                raise ValueError("T5Gemma PP4 requires four distinct visible CUDA devices")
            pipeline_devices = tuple(torch.device("cuda", index) for index in device_indices)
            self.device = pipeline_devices[0]
        else:
            if isinstance(device, (list, tuple)):
                device = device[0]
            self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        self.dtype = _DTYPES[dtype.lower()] if isinstance(dtype, str) else dtype
        self.max_length = max_length

        load_kwargs = {key: value for key, value in {"subfolder": subfolder, "revision": revision}.items() if value}
        self.tokenizer = AutoTokenizer.from_pretrained(path, **load_kwargs)
        self.tokenizer.padding_side = "right"

        config = AutoConfig.from_pretrained(path, **load_kwargs)
        model_cls = T5GemmaEncoderModel
        if config.is_encoder_decoder or tensor_parallel or pipeline_parallel:
            config.is_encoder_decoder = False
            model_cls = _EncoderOnlyModel
        if tensor_parallel:
            load_kwargs["tp_plan"] = "auto"
        model = model_cls.from_pretrained(
            path,
            config=config,
            dtype=self.dtype,
            attn_implementation=attn_implementation,
            **load_kwargs,
        )
        self.encoder = model.encoder.eval().requires_grad_(False)
        del model
        if pipeline_devices:
            self.encoder = _PipelineEncoder(self.encoder, pipeline_devices)
        elif not tensor_parallel:
            self.encoder.to(self.device)
        if compile:
            self.encoder = torch.compile(self.encoder)

    @torch.inference_mode()
    def encode(
        self,
        text: str | list[str],
        max_length: int | None = None,
        return_attention_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return ``last_hidden_state`` of shape ``(batch, seq_len, hidden_size)``."""
        single = isinstance(text, str)
        batch = self.tokenizer(
            [text] if single else list(text),
            truncation=True,
            max_length=max_length or self.max_length,
            padding=not single,
            return_tensors="pt",
        )
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if return_attention_mask:
            return hidden, attention_mask
        return hidden

    def __call__(self, text: str | list[str], **kwargs) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.encode(text, **kwargs)

    @property
    def hidden_size(self) -> int:
        return self.encoder.config.hidden_size

    def release(self) -> None:
        self.encoder = None
        self.tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @classmethod
    def from_config(cls, config: dict) -> T5GemmaTextEncoder:
        """Build from a YAML/JSON config block: ``{path: ..., dtype: ...}``."""
        config = dict(config)
        return cls(config.pop("path"), **config)
