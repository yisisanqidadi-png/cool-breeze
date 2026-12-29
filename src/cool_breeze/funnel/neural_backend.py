"""2B-Lite optional neural L1 embedding backend with 3-tier zero-iGPU fallback.

Architecture (strictly zero Arc 130T iGPU VRAM contention):
  Tier 1: OpenVINO Intel AI Boost NPU (`device_name="NPU"` only — never `"GPU"` / `"AUTO"`)
  Tier 2: ONNX Runtime CPU INT8 (`providers=["CPUExecutionProvider"]` only)
  Tier 3: Zero-dependency deterministic `BilingualLexicalBackend` fallback

When the optional `[neural]` dependencies (`openvino`, `onnxruntime`, `tokenizers`, `numpy`)
or local `BAAI/bge-small-zh-v1.5` model weights are absent, initialization degrades cleanly
to Tier 3 and exposes exact diagnostic telemetry via `.info`.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

from cool_breeze.funnel.l1_scorer import (
    BilingualLexicalBackend,
    EmbeddingBackend,
    _clamp01,
    _extract_semantic_text,
)

NeuralTier = Literal["openvino_npu", "onnx_cpu", "lexical_fallback"]


def _default_model_search_dirs() -> tuple[Path, ...]:
    dirs: list[Path] = []
    env_dir = os.environ.get("COOL_BREEZE_MODEL_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.append(Path("models/bge-small-zh-v1.5"))
    return tuple(dirs)


DEFAULT_MODEL_SEARCH_DIRS: tuple[Path, ...] = (Path("models/bge-small-zh-v1.5"),)


class NeuralEmbeddingConfig(BaseModel):
    """Configuration for `NeuralEmbeddingBackend` (2B-Lite optional neural L1)."""

    model_config = ConfigDict(extra="ignore")

    model_name: str = "BAAI/bge-small-zh-v1.5"
    model_dir: Path | None = None
    preferred_tiers: tuple[NeuralTier, ...] = (
        "openvino_npu",
        "onnx_cpu",
        "lexical_fallback",
    )
    max_length: int = Field(default=128, ge=16, le=512)
    pooling: Literal["cls", "mean"] = "cls"
    cache_size: int = Field(default=1024, ge=16)
    cosine_floor: float = Field(default=0.35, ge=0.0, lt=1.0)


class NeuralBackendInfo(BaseModel):
    """Transparent runtime status of the 3-tier neural L1 backend."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    active_tier: NeuralTier
    active_device: str
    is_neural_active: bool
    zero_igpu_contention: bool = True
    model_path: str | None = None
    tokenizer_path: str | None = None
    fallback_reason: str | None = None
    probe_details: dict[str, Any] = Field(default_factory=dict)


class NeuralBackendStats(BaseModel):
    """Operational latency and cache counters for `NeuralEmbeddingBackend`."""

    similarity_calls: int = 0
    encode_calls: int = 0
    cache_hits: int = 0
    total_encode_ms: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def avg_encode_ms(self) -> float:
        if self.encode_calls <= 0:
            return 0.0
        return round(self.total_encode_ms / self.encode_calls, 4)


def _discover_model_artifacts(model_dir: str | Path | None) -> dict[str, Path | None]:
    """Locate tokenizer, OpenVINO IR `.xml`, and ONNX `.onnx` weights inside `model_dir`."""
    candidates: list[Path] = []
    if model_dir is not None:
        candidates.append(Path(model_dir))
    else:
        candidates.extend(_default_model_search_dirs())

    chosen_dir: Path | None = None
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            chosen_dir = cand
            break

    if chosen_dir is None:
        return {
            "model_dir": None,
            "tokenizer": None,
            "openvino_ir": None,
            "npu_onnx_model": None,
            "onnx_model": None,
        }

    tokenizer = chosen_dir / "tokenizer.json"
    tokenizer_path = tokenizer if tokenizer.is_file() else None

    ov_candidates = [
        chosen_dir / "openvino_model_int8.xml",
        chosen_dir / "openvino_model.xml",
        chosen_dir / "model_int8.xml",
        chosen_dir / "model.xml",
    ]
    openvino_ir: Path | None = None
    for xml_p in ov_candidates:
        if xml_p.is_file() and xml_p.with_suffix(".bin").is_file():
            openvino_ir = xml_p
            break
    if openvino_ir is None:
        for xml_p in sorted(chosen_dir.glob("*.xml")):
            if xml_p.with_suffix(".bin").is_file():
                openvino_ir = xml_p
                break

    onnx_cpu_candidates = [
        chosen_dir / "model_int8.onnx",
        chosen_dir / "model_quantized.onnx",
        chosen_dir / "onnx" / "model_quantized.onnx",
        chosen_dir / "onnx" / "model_int8.onnx",
        chosen_dir / "model.onnx",
        chosen_dir / "onnx" / "model.onnx",
    ]
    onnx_model: Path | None = None
    for onnx_p in onnx_cpu_candidates:
        if onnx_p.is_file():
            onnx_model = onnx_p
            break
    if onnx_model is None:
        for onnx_p in sorted(chosen_dir.glob("*.onnx")):
            onnx_model = onnx_p
            break

    # Intel AI Boost NPU compiles FP32/FP16 ONNX natively (~4.6ms, exact cosine match);
    # keep dynamic-QDQ uint8 quantized ONNX (`model_quantized.onnx` / `model_int8.onnx`)
    # strictly CPU-only so NPU never silently collapses cosine separation (~0.93).
    npu_onnx_candidates = [
        chosen_dir / "model.onnx",
        chosen_dir / "onnx" / "model.onnx",
        chosen_dir / "model_fp16.onnx",
        chosen_dir / "onnx" / "model_fp16.onnx",
    ]
    npu_onnx_model: Path | None = None
    for onnx_p in npu_onnx_candidates:
        if onnx_p.is_file():
            npu_onnx_model = onnx_p
            break
    if npu_onnx_model is None:
        for onnx_p in sorted(chosen_dir.glob("*.onnx")):
            low_name = onnx_p.name.lower()
            if "quant" not in low_name and "int8" not in low_name:
                npu_onnx_model = onnx_p
                break

    return {
        "model_dir": chosen_dir,
        "tokenizer": tokenizer_path,
        "openvino_ir": openvino_ir,
        "npu_onnx_model": npu_onnx_model,
        "onnx_model": onnx_model,
    }


def probe_npu_capabilities(model_dir: str | Path | None = None) -> dict[str, Any]:
    """Probe local OpenVINO NPU, ONNX Runtime CPU, and model weights safely without side effects."""
    packages = {
        pkg: importlib.util.find_spec(pkg) is not None
        for pkg in ("openvino", "onnxruntime", "tokenizers", "numpy")
    }

    openvino_devices: list[str] = []
    openvino_error: str | None = None
    if packages["openvino"]:
        try:
            ov = importlib.import_module("openvino")
            core = ov.Core()
            openvino_devices = [str(dev) for dev in core.available_devices]
        except Exception as exc:  # pragma: no cover - hardware/driver specific
            openvino_error = f"{type(exc).__name__}: {exc}"

    onnx_providers: list[str] = []
    onnx_error: str | None = None
    if packages["onnxruntime"]:
        try:
            ort = importlib.import_module("onnxruntime")
            onnx_providers = [str(p) for p in ort.get_available_providers()]
        except Exception as exc:  # pragma: no cover - runtime specific
            onnx_error = f"{type(exc).__name__}: {exc}"

    artifacts = _discover_model_artifacts(model_dir)
    has_npu = any(dev.upper().startswith("NPU") for dev in openvino_devices)
    has_cpu_ep = "CPUExecutionProvider" in onnx_providers
    has_ov_model = artifacts["openvino_ir"] is not None or artifacts["npu_onnx_model"] is not None
    has_onnx_model = artifacts["onnx_model"] is not None
    has_tokenizer = artifacts["tokenizer"] is not None

    if (
        packages["openvino"]
        and packages["tokenizers"]
        and packages["numpy"]
        and has_npu
        and has_ov_model
        and has_tokenizer
    ):
        recommended_tier: NeuralTier = "openvino_npu"
    elif (
        packages["onnxruntime"]
        and packages["tokenizers"]
        and packages["numpy"]
        and has_cpu_ep
        and has_onnx_model
        and has_tokenizer
    ):
        recommended_tier = "onnx_cpu"
    else:
        recommended_tier = "lexical_fallback"

    return {
        "packages": packages,
        "openvino_devices": openvino_devices,
        "openvino_error": openvino_error,
        "has_intel_npu": has_npu,
        "onnx_providers": onnx_providers,
        "onnx_error": onnx_error,
        "has_onnx_cpu_ep": has_cpu_ep,
        "artifacts": {k: (str(v) if v is not None else None) for k, v in artifacts.items()},
        "recommended_tier": recommended_tier,
        "zero_igpu_contention": True,
    }


def _l2_normalize(vec: list[float]) -> list[float]:
    if not vec or any(not math.isfinite(v) for v in vec):
        return []
    norm = math.sqrt(sum(v * v for v in vec))
    if not math.isfinite(norm) or norm <= 1e-12:
        return []
    return [v / norm for v in vec]


def _pool_token_embeddings(
    hidden: Any,
    attention_mask: list[int],
    *,
    pooling: Literal["cls", "mean"] = "cls",
) -> list[float]:
    """Pool `(1, seq_len, dim)` or `(seq_len, dim)` or `(1, dim)` tensor output to 1D L2 vector."""
    # Numpy fast-path: avoids materializing full `(1, 128, 512)` tensors into Python floats.
    if hasattr(hidden, "ndim") and hasattr(hidden, "shape"):
        try:
            arr = hidden
            if arr.ndim == 3:
                if pooling == "cls":
                    return _l2_normalize([float(x) for x in arr[0, 0].tolist()])
                seq_arr = arr[0]
                seq_len = int(seq_arr.shape[0])
                weights = [
                    float(attention_mask[i]) if i < len(attention_mask) else 1.0
                    for i in range(seq_len)
                ]
                w_sum = sum(w for w in weights if w > 0.0)
                if w_sum <= 0.0:
                    return _l2_normalize([float(x) for x in seq_arr[0].tolist()])
                np = importlib.import_module("numpy")
                w_vec = np.asarray(weights, dtype=np.float32)[:, None]
                pooled = (seq_arr.astype(np.float32) * w_vec).sum(axis=0) / float(w_sum)
                return _l2_normalize([float(x) for x in pooled.tolist()])
            if arr.ndim == 2:
                if int(arr.shape[0]) == 1:
                    return _l2_normalize([float(x) for x in arr[0].tolist()])
                if pooling == "cls":
                    return _l2_normalize([float(x) for x in arr[0].tolist()])
            if arr.ndim == 1:
                return _l2_normalize([float(x) for x in arr.tolist()])
        except Exception:
            pass

    rows = hidden.tolist() if hasattr(hidden, "tolist") else hidden
    if not isinstance(rows, list) or not rows:
        return []
    # Unwrap batch dimension `(1, ...)`
    if isinstance(rows[0], list):
        first = rows[0]
        if first and isinstance(first[0], list):
            # Shape `(1, seq_len, dim)` -> `(seq_len, dim)`
            seq = first
        elif len(rows) == 1 and first and isinstance(first[0], (int, float)):
            # Already pooled `(1, dim)`
            return _l2_normalize([float(x) for x in first])
        else:
            # Shape `(seq_len, dim)`
            seq = rows
    else:
        return _l2_normalize([float(x) for x in rows])

    if not seq:
        return []
    if pooling == "cls":
        return _l2_normalize([float(x) for x in seq[0]])

    dim = len(seq[0])
    acc = [0.0] * dim
    weight_sum = 0.0
    for idx, token_vec in enumerate(seq):
        w = float(attention_mask[idx]) if idx < len(attention_mask) else 1.0
        if w <= 0.0:
            continue
        weight_sum += w
        for j in range(dim):
            acc[j] += float(token_vec[j]) * w
    if weight_sum <= 0.0:
        return _l2_normalize([float(x) for x in seq[0]])
    return _l2_normalize([v / weight_sum for v in acc])


# Injectable runner signature for clean deterministic testing without heavyweight weights:
# `(input_ids, attention_mask, token_type_ids) -> hidden_states`
InferenceRunner = Callable[[list[int], list[int], list[int]], Any]
TokenizerEncodeFn = Callable[[str, int], tuple[list[int], list[int], list[int]]]


class NeuralEmbeddingBackend:
    """2B-Lite optional neural `EmbeddingBackend` with automatic 3-tier fallback.

    Tries tiers in `config.preferred_tiers`:
      1. `openvino_npu`: compiles exclusively on `"NPU"` (never `"GPU"` / `"AUTO"`).
      2. `onnx_cpu`: runs exclusively on `["CPUExecutionProvider"]` (zero iGPU VRAM).
      3. `lexical_fallback`: falls back cleanly to `BilingualLexicalBackend`.
    """

    def __init__(
        self,
        config: NeuralEmbeddingConfig | None = None,
        *,
        _openvino_loader: Callable[[Path, Path, int], tuple[TokenizerEncodeFn, InferenceRunner]]
        | None = None,
        _onnx_loader: Callable[[Path, Path, int], tuple[TokenizerEncodeFn, InferenceRunner]]
        | None = None,
        _probe_override: dict[str, Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._config = config or NeuralEmbeddingConfig()
        self._fallback = BilingualLexicalBackend()
        self._stats = NeuralBackendStats()
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._tokenize_fn: TokenizerEncodeFn | None = None
        self._infer_fn: InferenceRunner | None = None
        self._info = self._initialize_tiers(
            openvino_loader=_openvino_loader,
            onnx_loader=_onnx_loader,
            probe_override=_probe_override,
        )

    @property
    def config(self) -> NeuralEmbeddingConfig:
        return self._config

    @property
    def info(self) -> NeuralBackendInfo:
        with self._lock:
            return self._info

    @property
    def stats(self) -> NeuralBackendStats:
        with self._lock:
            return self._stats.model_copy()

    @property
    def name(self) -> str:
        tier = self.info.active_tier
        if tier == "openvino_npu":
            return f"neural_openvino_npu:{self._config.model_name}"
        if tier == "onnx_cpu":
            return f"neural_onnx_cpu:{self._config.model_name}"
        return f"neural_fallback({self._fallback.name})"

    def _build_default_tokenizer(
        self,
        tokenizer_path: Path,
        max_length: int,
        *,
        fixed_length: int | None = None,
    ) -> TokenizerEncodeFn:
        tok_mod = importlib.import_module("tokenizers")
        tok = tok_mod.Tokenizer.from_file(str(tokenizer_path))
        eff_limit = fixed_length if fixed_length is not None else max_length
        if hasattr(tok, "enable_truncation"):
            tok.enable_truncation(max_length=eff_limit)
            if fixed_length is not None:
                tok.enable_padding(length=fixed_length)
            encoder = tok
        elif hasattr(tok, "compile"):
            # HuggingFace tokenizers >= 1.0 builder API (`Tokenizer.compile() -> CompiledTokenizer`)
            encoder = tok.compile()
        else:
            encoder = tok

        def _encode(text: str, limit: int) -> tuple[list[int], list[int], list[int]]:
            enc = encoder.encode(text)
            cap = fixed_length if fixed_length is not None else limit
            raw_ids = list(enc.ids)
            raw_mask = list(enc.attention_mask)
            raw_types = list(enc.type_ids) if enc.type_ids else [0] * len(raw_ids)
            if len(raw_ids) > cap and cap >= 2:
                # Preserve trailing [SEP] token when manually truncating under tokenizers >= 1.0.
                ids = [*raw_ids[: cap - 1], raw_ids[-1]]
                mask = [*raw_mask[: cap - 1], raw_mask[-1]]
                type_ids = [*raw_types[: cap - 1], raw_types[-1]]
            else:
                ids = raw_ids[:cap]
                mask = raw_mask[:cap]
                type_ids = raw_types[:cap]
            if fixed_length is not None and len(ids) < fixed_length:
                pad_n = fixed_length - len(ids)
                ids.extend([0] * pad_n)
                mask.extend([0] * pad_n)
                type_ids.extend([0] * pad_n)
            return ids, mask, type_ids

        return _encode

    def _load_real_openvino_npu(
        self,
        model_path: Path,
        tokenizer_path: Path,
        max_length: int,
    ) -> tuple[TokenizerEncodeFn, InferenceRunner]:
        ov = importlib.import_module("openvino")
        np = importlib.import_module("numpy")
        core = ov.Core()
        devices = [str(d) for d in core.available_devices]
        npu_device = next((d for d in devices if d.upper().startswith("NPU")), None)
        if npu_device is None:
            raise RuntimeError(f"Intel NPU device unavailable (found devices: {devices})")

        model = core.read_model(str(model_path))
        # Intel NPU requires static shapes; reshape dynamic axes to [1, max_length].
        static_seq_len = max_length
        reshape_map: dict[str, list[int]] = {}
        needs_reshape = False
        for inp in model.inputs:
            pshape = inp.get_partial_shape()
            if pshape.is_dynamic:
                needs_reshape = True
                reshape_map[inp.any_name] = [1, max_length]
            elif len(pshape) >= 2 and pshape[1].is_static:
                static_seq_len = int(pshape[1].get_length())
        if needs_reshape and reshape_map:
            model.reshape(reshape_map)

        # Strict zero-iGPU enforcement: compile ONLY for NPU, never GPU or AUTO.
        compiled = core.compile_model(model, device_name=npu_device)
        input_dtypes = {
            inp.any_name: (np.int32 if "i32" in str(inp.element_type).lower() else np.int64)
            for inp in compiled.inputs
        }
        encode_fn = self._build_default_tokenizer(
            tokenizer_path, max_length, fixed_length=static_seq_len
        )

        def _infer(ids: list[int], mask: list[int], type_ids: list[int]) -> Any:
            feed: dict[str, Any] = {
                "input_ids": np.asarray([ids], dtype=input_dtypes.get("input_ids", np.int64)),
                "attention_mask": np.asarray(
                    [mask], dtype=input_dtypes.get("attention_mask", np.int64)
                ),
            }
            if "token_type_ids" in input_dtypes:
                feed["token_type_ids"] = np.asarray(
                    [type_ids], dtype=input_dtypes["token_type_ids"]
                )
            outputs = compiled(feed)
            return outputs[compiled.output(0)]

        return encode_fn, _infer

    def _load_real_onnx_cpu(
        self,
        model_path: Path,
        tokenizer_path: Path,
        max_length: int,
    ) -> tuple[TokenizerEncodeFn, InferenceRunner]:
        ort = importlib.import_module("onnxruntime")
        np = importlib.import_module("numpy")
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        # Strict zero-iGPU enforcement: CPUExecutionProvider only!
        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        input_names = {inp.name for inp in session.get_inputs()}
        encode_fn = self._build_default_tokenizer(tokenizer_path, max_length)

        def _infer(ids: list[int], mask: list[int], type_ids: list[int]) -> Any:
            feed: dict[str, Any] = {
                "input_ids": np.asarray([ids], dtype=np.int64),
                "attention_mask": np.asarray([mask], dtype=np.int64),
            }
            if "token_type_ids" in input_names:
                feed["token_type_ids"] = np.asarray([type_ids], dtype=np.int64)
            outputs = session.run(None, feed)
            return outputs[0]

        return encode_fn, _infer

    def _initialize_tiers(
        self,
        *,
        openvino_loader: Callable[[Path, Path, int], tuple[TokenizerEncodeFn, InferenceRunner]]
        | None,
        onnx_loader: Callable[[Path, Path, int], tuple[TokenizerEncodeFn, InferenceRunner]]
        | None,
        probe_override: dict[str, Any] | None,
    ) -> NeuralBackendInfo:
        probe = (
            dict(probe_override)
            if probe_override is not None
            else probe_npu_capabilities(self._config.model_dir)
        )
        artifacts = probe.get("artifacts", {})
        tok_raw = artifacts.get("tokenizer")
        ov_raw = artifacts.get("openvino_ir") or artifacts.get("npu_onnx_model")
        onnx_raw = artifacts.get("onnx_model")
        pkgs = probe.get("packages", {})
        reasons: list[str] = []

        for tier in self._config.preferred_tiers:
            if tier == "openvino_npu":
                if openvino_loader is None:
                    missing = [p for p in ("openvino", "tokenizers", "numpy") if not pkgs.get(p)]
                    if missing:
                        reasons.append(f"openvino_npu: missing packages {','.join(missing)}")
                        continue
                    if not probe.get("has_intel_npu", False):
                        reasons.append("openvino_npu: Intel NPU device not available")
                        continue
                if not ov_raw or not tok_raw:
                    reasons.append("openvino_npu: local OpenVINO/ONNX weights or tokenizer.json not found")
                    continue
                try:
                    loader = openvino_loader or self._load_real_openvino_npu
                    self._tokenize_fn, self._infer_fn = loader(
                        Path(ov_raw), Path(tok_raw), self._config.max_length
                    )
                    return NeuralBackendInfo(
                        model_name=self._config.model_name,
                        active_tier="openvino_npu",
                        active_device="NPU",
                        is_neural_active=True,
                        zero_igpu_contention=True,
                        model_path=str(ov_raw),
                        tokenizer_path=str(tok_raw),
                        fallback_reason=None,
                        probe_details=probe,
                    )
                except Exception as exc:
                    reasons.append(f"openvino_npu: {type(exc).__name__}: {exc}")

            elif tier == "onnx_cpu":
                if onnx_loader is None:
                    missing = [p for p in ("onnxruntime", "tokenizers", "numpy") if not pkgs.get(p)]
                    if missing:
                        reasons.append(f"onnx_cpu: missing packages {','.join(missing)}")
                        continue
                    if not probe.get("has_onnx_cpu_ep", False):
                        reasons.append("onnx_cpu: CPUExecutionProvider not available")
                        continue
                if not onnx_raw or not tok_raw:
                    reasons.append("onnx_cpu: local ONNX weights or tokenizer.json not found")
                    continue
                try:
                    loader = onnx_loader or self._load_real_onnx_cpu
                    self._tokenize_fn, self._infer_fn = loader(
                        Path(onnx_raw), Path(tok_raw), self._config.max_length
                    )
                    return NeuralBackendInfo(
                        model_name=self._config.model_name,
                        active_tier="onnx_cpu",
                        active_device="CPU",
                        is_neural_active=True,
                        zero_igpu_contention=True,
                        model_path=str(onnx_raw),
                        tokenizer_path=str(tok_raw),
                        fallback_reason="; ".join(reasons) if reasons else None,
                        probe_details=probe,
                    )
                except Exception as exc:
                    reasons.append(f"onnx_cpu: {type(exc).__name__}: {exc}")

            elif tier == "lexical_fallback":
                break

        return NeuralBackendInfo(
            model_name=self._config.model_name,
            active_tier="lexical_fallback",
            active_device="cpu_lexical",
            is_neural_active=False,
            zero_igpu_contention=True,
            model_path=None,
            tokenizer_path=None,
            fallback_reason="; ".join(reasons) if reasons else "lexical_fallback selected",
            probe_details=probe,
        )

    def embed(self, text: str) -> list[float] | None:
        """Encode `text` to an L2-normalized dense vector, or `None` in lexical fallback mode."""
        with self._lock:
            # Callers may mutate their vector without affecting the shared cache.
            vec = self._embed_locked(text)
            return vec.copy() if vec is not None else None

    def _embed_locked(self, text: str) -> list[float] | None:
        if not self._info.is_neural_active or self._tokenize_fn is None or self._infer_fn is None:
            return None
        cleaned = _extract_semantic_text(text)
        if not cleaned:
            return None
        cached = self._cache.get(cleaned)
        if cached is not None:
            self._cache.move_to_end(cleaned)
            self._stats.cache_hits += 1
            return cached

        t0 = time.perf_counter()
        try:
            ids, mask, type_ids = self._tokenize_fn(cleaned, self._config.max_length)
            hidden = self._infer_fn(ids, mask, type_ids)
            vec = _pool_token_embeddings(hidden, mask, pooling=self._config.pooling)
        except Exception as exc:
            # Degrade gracefully to Tier 3 lexical fallback instead of crashing the event funnel.
            self._info = self._info.model_copy(
                update={
                    "active_tier": "lexical_fallback",
                    "active_device": "cpu_lexical",
                    "is_neural_active": False,
                    "fallback_reason": f"runtime inference fallback: {type(exc).__name__}: {exc}",
                }
            )
            return None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._stats.encode_calls += 1
        self._stats.total_encode_ms += elapsed_ms
        if not vec:
            return None

        self._cache[cleaned] = vec
        while len(self._cache) > self._config.cache_size:
            self._cache.popitem(last=False)
        return vec

    def similarity(self, text_a: str, text_b: str) -> float:
        """Return calibrated cosine similarity in `[0.0, 1.0]`, falling back cleanly on Tier 3."""
        with self._lock:
            self._stats.similarity_calls += 1
            if not text_a or not text_b:
                return 0.0
            if not self._info.is_neural_active:
                return self._fallback.similarity(text_a, text_b)

            vec_a = self._embed_locked(text_a)
            vec_b = self._embed_locked(text_b)
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return self._fallback.similarity(text_a, text_b)

        raw_cos = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
        floor = self._config.cosine_floor
        if floor <= 0.0:
            return _clamp01(raw_cos)
        return _clamp01((raw_cos - floor) / (1.0 - floor))


def build_l1_embedding_backend(
    mode: Literal["lexical", "neural", "auto"] = "lexical",
    *,
    neural_config: NeuralEmbeddingConfig | None = None,
) -> EmbeddingBackend:
    """Factory returning either default zero-dep lexical backend or 3-tier neural backend."""
    if mode == "lexical":
        return BilingualLexicalBackend()
    return NeuralEmbeddingBackend(config=neural_config)


__all__ = [
    "DEFAULT_MODEL_SEARCH_DIRS",
    "InferenceRunner",
    "NeuralBackendInfo",
    "NeuralBackendStats",
    "NeuralEmbeddingBackend",
    "NeuralEmbeddingConfig",
    "NeuralTier",
    "TokenizerEncodeFn",
    "build_l1_embedding_backend",
    "probe_npu_capabilities",
]
