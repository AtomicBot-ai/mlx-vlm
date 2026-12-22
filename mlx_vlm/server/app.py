import asyncio
import gc
import json
import logging
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from threading import Event, Lock, RLock
from types import SimpleNamespace
from typing import Annotated, List, Literal, Optional, Tuple

import mlx.core as mx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import CacheNotFound, RepositoryNotFoundError
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse, Response

from .. import apc as _apc
from ..generate.edit_image import load_image_edit_model
from ..generate.image import is_image_generation_model, load_image_generation_model
from ..generate.image_defaults import ImageSamplingDefaults, resolve_image_defaults
from ..generate.three_d import load_3d_model
from ..load_progress import LoadingProgress, ModelLoadCancelled
from ..reranker import RerankerKind, reranker_kind
from ..structured import build_json_schema_logits_processor
from ..tools import _infer_tool_parser_from_processor
from ..version import __version__
from ..vision_cache import VisionFeatureCache
from . import request_normalization as _request_normalization
from .anthropic import register_routes as register_anthropic_routes
from .audio import register_routes as register_audio_routes
from .continuation import ACTIVE as ACTIVE_CONTINUATION
from .continuation import ContinuationMiddleware, checkpoint_cleanup
from .decisions import register_routes as register_decision_routes
from .embeddings import register_routes as register_embeddings_routes
from .generation import (
    GenerationArguments,
    PromptTooLongError,
    ResponseGenerator,
    ServerMetricsStore,
    _build_metrics_envelope,
    _get_draft_block_size_from_env,
    get_configured_context_limit,
    get_kv_group_size,
    get_kv_quant_scheme,
    get_kv_split_schemes,
    get_quantized_kv_bits,
    get_quantized_kv_split_bits,
    get_quantized_kv_start,
    get_top_logprobs_k,
    get_trust_remote_code,
    load_local_drafter,
)
from .meshes import register_routes as register_mesh_routes
from .model_discovery import MODEL_PATHS_ENV, discover_models, model_reasoning_efforts
from .openai import register_routes as register_openai_routes
from .realtime import register_routes as register_realtime_routes
from .reranking import ensure_chat_template as ensure_reranker_chat_template
from .reranking import register_routes as register_reranking_routes
from .responses_state import _split_thinking as _split_thinking_text
from .runtime import ModelCacheRegistry, runtime
from .schemas import ChatLogprobContent, ModelsResponse, TopLogprob

DEFAULT_SERVER_HOST = "0.0.0.0"
DEFAULT_SERVER_PORT = 8080
SERVER_API_KEY_ENV = "MLX_VLM_SERVER_API_KEY"

logger = logging.getLogger("mlx_vlm.server")

_as_plain_dict = _request_normalization._as_plain_dict


def _server_api_key() -> Optional[str]:
    key = os.environ.get(SERVER_API_KEY_ENV)
    return key if key else None


def _require_management_api_key(request: HTTPConnection) -> None:
    api_key = _server_api_key()
    if api_key is None:
        return

    expected = f"Bearer {api_key}"
    supplied = request.headers.get("Authorization", "")
    if not secrets.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _require_preload_finished(status_code=503):
    if runtime.preload_in_progress:
        raise HTTPException(
            status_code,
            {"code": "model_loading", "message": "Startup preloading is in progress"},
            headers={"Retry-After": "1"},
        )


async def _require_inference_ready(request: HTTPConnection):
    if request.scope["type"] == "websocket" or request.method not in {"GET", "HEAD"}:
        _require_preload_finished()


def _cache_group_for_cache(cache: dict) -> str:
    model_kind = cache.get("model_kind")
    if model_kind == "audio_tts":
        return "tts"
    if model_kind == "audio_stt":
        return "stt"
    return model_kind or "text_generation"


def _model_info(
    model_id: str, created: int, *, loaded: bool = False, reasoning_efforts=None
) -> dict:
    model_id = str(model_id)
    return {
        "id": model_id,
        "object": "model",
        "created": created,
        "loaded": loaded,
        "reasoning_efforts": reasoning_efforts,
    }


def _served_model_entries() -> list[dict]:
    created = int(time.time())
    models = {}
    for _, cache in _model_cache_registry().items():
        model_id = cache.get("model_path")
        if not model_id:
            continue
        models[model_id] = _model_info(
            model_id,
            created,
            loaded=True,
            reasoning_efforts=model_reasoning_efforts(
                Path(model_id).expanduser(), cache.get("processor")
            ),
        )
    return list(models.values())


def _model_cache_registry() -> ModelCacheRegistry:
    cache = runtime.model_cache
    if isinstance(cache, ModelCacheRegistry):
        return cache

    registry = ModelCacheRegistry()
    if isinstance(cache, dict) and cache:
        registry.set(_cache_group_for_cache(cache), cache)
    runtime.model_cache = registry
    return registry


def _server_runtime_snapshot() -> dict:
    registry = _model_cache_registry()
    default_cache = registry.for_kind("text_generation")
    processor = default_cache.get("processor")
    config = default_cache.get("config")
    text_config = getattr(config, "text_config", None)
    native_context_size = getattr(text_config, "max_position_embeddings", None)
    configured_context_limit = get_configured_context_limit()
    effective_context_limit = (
        min(native_context_size, configured_context_limit)
        if native_context_size is not None and configured_context_limit is not None
        else configured_context_limit or native_context_size
    )
    queue_depth = 0
    if runtime.response_generator is not None and hasattr(
        runtime.response_generator, "requests"
    ):
        try:
            queue_depth = runtime.response_generator.requests.qsize()
        except Exception:
            queue_depth = 0
    audio_queue_depth = 0
    if runtime.audio_queue is not None and hasattr(runtime.audio_queue, "qsize"):
        try:
            audio_queue_depth = runtime.audio_queue.qsize()
        except Exception:
            audio_queue_depth = 0
    return {
        "loaded_model": default_cache.get("model_path", None),
        "model_ready": (
            default_cache.get("model_path") is not None
            and runtime.response_generator is not None
            and not runtime.preload_in_progress
        ),
        "loaded_adapter": default_cache.get("adapter_path", None),
        "loaded_models": {
            group: {
                "model": cache.get("model_path"),
                "adapter": cache.get("adapter_path"),
                "model_kind": cache.get("model_kind"),
            }
            for group, cache in registry.items()
        },
        "model_kind": default_cache.get("model_kind", "text_generation"),
        "loaded_context_size": native_context_size,
        "configured_context_limit": configured_context_limit,
        "effective_context_limit": effective_context_limit,
        "loaded_tool_parser": (
            _infer_tool_parser_from_processor(processor) if processor else None
        ),
        "continuous_batching_enabled": runtime.response_generator is not None,
        "request_queue_depth": queue_depth,
        "audio_queue_depth": audio_queue_depth,
        "preload_failures": dict(runtime.preload_failures),
        "preload_in_progress": runtime.preload_in_progress,
        "model_load_progress": runtime.model_load_progress,
        "apc": (
            {"enabled": False}
            if runtime.apc_manager is None
            else {"enabled": True, **runtime.apc_manager.stats_snapshot()}
        ),
    }


def _build_gen_args(
    request, processor=None, tenant_id: Optional[str] = None
) -> GenerationArguments:
    """Build GenerationArguments from a compatible API request."""
    return _request_normalization._build_gen_args(
        request,
        processor=processor,
        tenant_id=tenant_id,
        structured_logits_processor_builder=_build_structured_logits_processors,
    )


def _read_tenant_id(http_request) -> Optional[str]:
    """Pull a per-tenant APC salt from the request headers.

    Honoured headers (in order): ``X-APC-Tenant``, ``X-Tenant-Id``. Falls back to
    ``APC_DEFAULT_TENANT`` so a single-tenant deployment shares one cache without
    every client sending a header.
    """
    default = os.environ.get("APC_DEFAULT_TENANT") or None
    if http_request is None or not hasattr(http_request, "headers"):
        return default
    h = http_request.headers
    return h.get("x-apc-tenant") or h.get("x-tenant-id") or default


async def _preflight_stream_context_budget(
    *,
    endpoint: str,
    model: str,
    prompt: str,
    images: Optional[List] = None,
    audio: Optional[List] = None,
    videos: Optional[List] = None,
    args: GenerationArguments,
):
    """Reject over-budget streaming requests before the HTTP stream starts."""
    continuation = ACTIVE_CONTINUATION.get()
    if continuation is not None and continuation.resuming:
        # The original prompt already passed the context budget check. The GPU
        # scheduler checks concurrency and memory again when restoring its row.
        try:
            continuation.record.session.check()
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return
    if runtime.response_generator is None:
        return
    try:
        validate_kwargs = {"images": images, "audio": audio, "args": args}
        if videos is not None:
            validate_kwargs["videos"] = videos
        await asyncio.to_thread(
            runtime.response_generator.validate_context_budget,
            prompt,
            **validate_kwargs,
        )
    except PromptTooLongError as e:
        runtime.metrics.record_failure(
            endpoint=endpoint,
            model=model,
            stream=True,
            error=str(e),
        )
        mx.clear_cache()
        gc.collect()
        raise HTTPException(status_code=400, detail=str(e))


def _build_structured_logits_processors(request, processor):
    return _request_normalization._build_structured_logits_processors(
        request,
        processor,
        logits_processor_factory=_server_package_attr(
            "build_json_schema_logits_processor",
            build_json_schema_logits_processor,
        ),
    )


def _extract_response_format_schema(request):
    """Retain the package-level compatibility alias for schema extraction."""
    return _request_normalization._extract_response_format_schema(request)


def _count_thinking_tag_tokens(
    text: str,
    thinking_start_token: Optional[str] = None,
    thinking_end_token: Optional[str] = None,
) -> int:
    """Count tokens consumed by thinking tags (excluded from completion_tokens)."""
    count = 0
    if (
        thinking_start_token
        and thinking_end_token
        and thinking_start_token in text
        and thinking_end_token in text
    ):
        return 2
    # <|channel>thought (2 tokens) + <channel|> (1 token) + EOS (1 token)
    if "<|channel>thought" in text and "<channel|>" in text:
        count = 4
    elif "<think>" in text and "</think>" in text:
        count = 2  # <think> and </think> are 1 token each typically
    return count


def _split_thinking(
    text: str,
    thinking_start_token: Optional[str] = None,
    thinking_end_token: Optional[str] = None,
    starts_in_thinking: bool = False,
    processor=None,
    *,
    prompt: str = "",
) -> Tuple[Optional[str], str]:
    """Split thinking tags from content. Returns (reasoning, content)."""
    return _split_thinking_text(
        text,
        thinking_start_token,
        thinking_end_token,
        starts_in_thinking,
        processor=processor,
        prompt=prompt,
    )


def _decode_token(tokenizer, token_id: int) -> Tuple[str, Optional[List[int]]]:
    """Decode a single token id to its string + UTF-8 bytes."""
    try:
        text = tokenizer.decode([int(token_id)])
    except Exception:
        text = ""
    try:
        token_bytes = list(text.encode("utf-8"))
    except Exception:
        token_bytes = None
    return text, token_bytes


def _make_logprob_content(
    tokenizer,
    token_id: int,
    logprob: float,
    top_logprobs: Optional[List[Tuple[int, float]]] = None,
    top_k: int = 0,
) -> "ChatLogprobContent":
    """Build an OpenAI-style logprob entry for a single token."""
    token_text, token_bytes = _decode_token(tokenizer, token_id)
    top_list: List[TopLogprob] = []
    if top_k > 0 and top_logprobs:
        for tid, lp in top_logprobs[:top_k]:
            t_text, t_bytes = _decode_token(tokenizer, tid)
            top_list.append(TopLogprob(token=t_text, logprob=float(lp), bytes=t_bytes))
    return ChatLogprobContent(
        token=token_text,
        logprob=float(logprob),
        bytes=token_bytes,
        top_logprobs=top_list,
    )


# Shared mutable server runtime state.
runtime.metrics = ServerMetricsStore()


def _server_package_attr(name, fallback=None):
    package = sys.modules.get(__package__)
    if package is not None and hasattr(package, name):
        return getattr(package, name)
    if fallback is not None:
        return fallback
    return globals()[name]


def __getattr__(name):
    legacy_runtime_attrs = {
        "model_cache": "model_cache",
        "response_generator": "response_generator",
        "apc_manager": "apc_manager",
        "server_metrics": "metrics",
    }
    if name in legacy_runtime_attrs:
        return getattr(runtime, legacy_runtime_attrs[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _reject_native_chat_model_for_audio(model_path: str) -> None:
    """Reject chat/multimodal checkpoints pointed at the ``/v1/audio/*`` endpoints.

    ``mlx_audio``'s loader autodetects an audio category partly from repo-name tokens
    (its tts/stt models are named after backbones like ``qwen3``/``llama``/``glm``), so a
    chat/omni model such as Qwen3-Omni is misrouted into a flat audio config and dies with
    an opaque ``TypeError`` that surfaces as a 500. Gate on the config ``model_type`` instead:
    if it resolves to one of mlx-vlm's own model families and ``mlx_audio`` does not recognize
    the type as a genuine audio model, raise ``ValueError`` so the caller maps it to a 400.
    """
    from mlx_audio.utils import get_model_category

    from ..utils import get_model_and_args, get_model_path, load_config

    config = load_config(get_model_path(model_path, allow_patterns=["*.json"]))

    raw_type = (config.get("model_type") or "").lower()
    if raw_type and get_model_category(raw_type, [raw_type]):
        return

    try:
        _, model_type = get_model_and_args(config)
    except Exception:
        return

    raise ValueError(
        f"{model_path!r} is a chat/multimodal model that mlx-vlm serves natively "
        f"(model_type={model_type!r}); the /v1/audio/* endpoints only support dedicated "
        "speech-to-text/text-to-speech checkpoints. To use audio with this model, send "
        "POST /v1/chat/completions with an 'input_audio' content part."
    )


def load_audio_model(model_path: str):
    from mlx_audio.utils import load_model

    _reject_native_chat_model_for_audio(model_path)
    return load_model(model_path)


@asynccontextmanager
async def lifespan(app):
    from .distributed_launch import managed_workers

    async with managed_workers(runtime.distributed_coordinator):
        async with _application_lifespan(app):

            try:
                yield
            finally:
                if runtime.cluster_manager is not None:
                    await runtime.cluster_manager.close()


@asynccontextmanager
async def _application_lifespan(app):
    model_path = os.environ.pop("MLX_VLM_PRELOAD_MODEL", None)
    adapter_path = os.environ.pop("MLX_VLM_PRELOAD_ADAPTER", None)
    preload_models = (
        (model_path, adapter_path, "text_generation", "language model"),
        (
            os.environ.pop("MLX_VLM_PRELOAD_MESH_MODEL", None),
            None,
            "mesh_generation",
            "3D generation model",
        ),
        (
            os.environ.pop("MLX_VLM_PRELOAD_IMAGE_MODEL", None),
            None,
            "image_generation",
            "image generation model",
        ),
        (
            os.environ.pop("MLX_VLM_PRELOAD_TTS_MODEL", None),
            None,
            "audio_tts",
            "text-to-speech model",
        ),
        (
            os.environ.pop("MLX_VLM_PRELOAD_STT_MODEL", None),
            None,
            "audio_stt",
            "speech-to-text model",
        ),
        (
            os.environ.pop("MLX_VLM_PRELOAD_EMBEDDING_MODEL", None),
            None,
            "embedding",
            "embedding model",
        ),
        (
            os.environ.pop("MLX_VLM_PRELOAD_RERANKER_MODEL", None),
            None,
            "reranker",
            "reranker model",
        ),
        (
            os.environ.pop("MLX_VLM_PRELOAD_DECISION_MODEL", None),
            None,
            "decision",
            "decision model",
        ),
    )
    runtime.preload_failures.clear()
    runtime.preload_in_progress = any(item[0] for item in preload_models)
    if model_path:
        # Seed a snapshot before yielding startup, even if the loader is not scheduled yet.
        progress = LoadingProgress(model_path)
        progress("starting", adapter_path=adapter_path)
        runtime.model_load_progress = progress.snapshot
    stopping = Event()
    preload_task = asyncio.create_task(_preload_models(preload_models, stopping))
    try:
        async with checkpoint_cleanup():
            yield
    finally:
        stopping.set()
        try:
            # The loading observer aborts at the next safe boundary. Join its
            # cleanup before clearing caches, even if shutdown itself is cancelled.
            try:
                await asyncio.shield(preload_task)
            except asyncio.CancelledError:
                await preload_task
                raise
        finally:
            await asyncio.to_thread(unload_model_sync)


async def _preload_models(models, stopping):
    try:
        for model_path, adapter_path, model_kind, label in models:
            if stopping.is_set():
                break
            if not model_path:
                continue
            logger.info("Pre-loading %s: %s", label, model_path)
            try:
                # Distributed collectives must keep rank decisions synchronized;
                # their lifecycle is owned by the distributed coordinator.
                cancel_kwargs = (
                    {"cancel_event": stopping}
                    if model_kind == "text_generation"
                    and runtime.distributed_worker is None
                    else {}
                )
                await asyncio.to_thread(
                    get_cached_model,
                    model_path,
                    adapter_path,
                    model_kind=model_kind,
                    **cancel_kwargs,
                )
            except ModelLoadCancelled:
                logger.info("Startup preload cancelled: %s", model_path)
                break
            except Exception as e:
                reason = getattr(e, "detail", None) or str(e)
                if model_kind == "text_generation":
                    runtime.model_load_progress = {
                        **(runtime.model_load_progress or {}),
                        "stage": "failed",
                        "stage_percent": None,
                        "updated_at": time.time(),
                    }
                runtime.preload_failures[model_kind] = {
                    "model": model_path,
                    "label": label,
                    "error": str(reason),
                }
                logger.error("Failed to pre-load %s %r: %s", label, model_path, reason)
                continue
            logger.info("%s ready.", label.capitalize())
            if model_kind == "text_generation" and os.environ.get("KV_BITS"):
                logger.info(
                    "KV cache quantization: bits=%s scheme=%s",
                    os.environ["KV_BITS"],
                    os.environ.get("KV_QUANT_SCHEME", "uniform"),
                )
    finally:
        runtime.preload_in_progress = False


app = FastAPI(
    title="MLX-VLM Inference API",
    description="API for using Vision Language Models (VLMs) and Omni Models (Vision, Audio and Video support) with MLX.",
    version=__version__,
    lifespan=lifespan,
)
inference_router = APIRouter(
    dependencies=[
        Depends(_require_management_api_key),
        Depends(_require_inference_ready),
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-MLX-Continuation", "X-MLX-Finish-Reason"],
)
app.add_middleware(
    ContinuationMiddleware,
    authenticate=_require_management_api_key,
    read_tenant=_read_tenant_id,
)

MAX_IMAGES = 10  # Maximum number of images to process at once


_INHERIT_ADAPTER = object()


def _unload_model_cache_group(cache_group: str) -> bool:
    registry = _model_cache_registry()
    cache = registry.for_kind(cache_group)
    if not cache:
        return False

    logger.info(
        "Unloading %s model: %s (adapter=%s)",
        cache_group,
        cache.get("model_path"),
        cache.get("adapter_path"),
    )

    apc_manager = cache.get("apc_manager")
    if apc_manager is not None:
        # APC entries own model-specific KV state. Invalidate them before the
        # generation worker starts releasing the model so no stale entry can
        # be observed during a concurrent unload/reload transition.
        apc_manager.clear()

    response_generator = cache.get("response_generator")
    if response_generator is not None:
        logger.info("Stopping response generator.")
        response_generator.stop_and_join()
        if runtime.response_generator is response_generator:
            runtime.response_generator = None

    if apc_manager is not None:
        # A worker that was already draining may have completed an APC store
        # after the first reset. Clear once more before publishing the cache
        # group as unloaded.
        apc_manager.clear()
        if runtime.apc_manager is apc_manager:
            runtime.apc_manager = None

    if "vision_cache" in cache:
        cache["vision_cache"].clear()

    registry.pop(cache_group)
    from .compaction import chat_cache

    chat_cache.clear()
    cache.clear()
    del response_generator, apc_manager
    gc.collect()
    mx.clear_cache()
    return True


def _audio_model_kind(model_kind: str) -> bool:
    return model_kind in (
        "audio",
        "audio_tts",
        "audio_stt",
        "audio_diarization",
        "audio_speaker_embedding",
    )


def _audio_cache_group(model_kind: str) -> str:
    if model_kind == "audio_tts":
        return "tts"
    if model_kind == "audio_stt":
        return "stt"
    if model_kind in ("audio_diarization", "audio_speaker_embedding"):
        return model_kind
    return "audio"


_model_load_lock = RLock()


def get_cached_model(
    model_path: str,
    adapter_path=_INHERIT_ADAPTER,
    *,
    model_kind: str = "auto",
    revision: str | None = None,
    cancel_event: Optional[Event] = None,
):
    # Text loading runs off the HTTP loop; concurrent callers reuse one loader.
    # Dedicated audio/image workers retain their own initialization lifecycle.
    with (
        _model_load_lock
        if runtime.distributed_worker is not None
        or model_kind in ("auto", "text_generation")
        else nullcontext()
    ):
        if (
            runtime.distributed_worker is not None
            and runtime.distributed_worker.shutdown_requested.is_set()
        ):
            raise ModelLoadCancelled("Distributed worker is shutting down")
        return _get_cached_model(
            model_path,
            adapter_path,
            model_kind=model_kind,
            revision=revision,
            cancel_event=cancel_event,
        )


def _draft_generator_options(draft):
    """Resolve serving policy before handing draft loading to the GPU thread."""
    worker = runtime.distributed_worker
    if worker is not None:
        return dict(
            draft_model_path=draft.model if draft is not None else None,
            draft_kind=draft.kind if draft is not None else None,
            draft_block_size=draft.block_size if draft is not None else None,
            draft_loader=worker.load_drafter if draft is not None else None,
        )
    cfg = runtime.config
    return dict(
        draft_model_path=cfg.draft_model or os.environ.get("MLX_VLM_DRAFT_MODEL"),
        draft_kind=cfg.draft_kind or os.environ.get("MLX_VLM_DRAFT_KIND"),
        draft_block_size=_get_draft_block_size_from_env(),
        draft_loader=load_local_drafter,
    )


def _get_cached_model(
    model_path: str,
    adapter_path=_INHERIT_ADAPTER,
    *,
    model_kind: str = "auto",
    revision: str | None = None,
    cancel_event: Optional[Event] = None,
):
    """
    Factory function to get or load the appropriate model resources from cache or by loading.
    Also creates/updates the ResponseGenerator for continuous batching.
    """

    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise ModelLoadCancelled("Server is shutting down")

    check_cancelled()
    load_as_edit = model_kind == "image_edit"
    load_as_audio = _audio_model_kind(model_kind)
    load_as_embedding = model_kind == "embedding"
    load_as_reranker = model_kind == "reranker"
    load_as_decision = model_kind == "decision"
    load_as_mesh = model_kind == "mesh_generation"
    load_as_image = model_kind == "image_generation" or (
        model_kind == "auto" and is_image_generation_model(model_path)
    )
    if load_as_edit:
        cache_group = "image_edit"
        effective_model_kind = "image_edit"
    elif load_as_audio:
        cache_group = _audio_cache_group(model_kind)
        effective_model_kind = model_kind
    elif load_as_embedding:
        cache_group = "embedding"
        effective_model_kind = "embedding"
    elif load_as_reranker:
        cache_group = "reranker"
        effective_model_kind = "reranker"
    elif load_as_decision:
        cache_group = "decision"
        effective_model_kind = "decision"
    elif load_as_mesh:
        cache_group = "mesh_generation"
        effective_model_kind = "mesh_generation"
    elif load_as_image:
        cache_group = "image_generation"
        effective_model_kind = "image_generation"
    else:
        cache_group = "text_generation"
        effective_model_kind = "text_generation" if model_kind == "auto" else model_kind

    registry = _model_cache_registry()
    if adapter_path is _INHERIT_ADAPTER:
        cached_cache = registry.for_kind(cache_group)
        cached = cached_cache.get("cache_key")
        adapter_path = cached[1] if cached and cached[0] == model_path else None

    cache_key = (
        model_path,
        adapter_path,
        effective_model_kind,
        runtime.config.fingerprint(kinds={effective_model_kind}),
    )
    draft = None
    scope = None
    if runtime.distributed_worker is not None:
        from .distributed_schedule import request_scope

        scope = request_scope.get()
        draft = scope.draft if scope is not None else None
        cache_key += (draft.model_dump_json() if draft is not None else None,)
    if revision is not None:
        cache_key += (revision,)
    cached_cache = registry.for_kind(cache_group)

    # A generator whose worker thread has ended (for example after an
    # out-of-memory error) has released its model; load the model again.
    worker_exited = getattr(
        cached_cache.get("response_generator") if cached_cache else None,
        "worker_exited",
        None,
    )
    if callable(worker_exited) and worker_exited():
        logger.warning(
            "Generation worker for %s has stopped; reloading the model.",
            cached_cache.get("model_path"),
        )
        _unload_model_cache_group(cache_group)

    # Return from cache if already loaded and matches the requested paths
    if cached_cache and cached_cache.get("cache_key") == cache_key:
        if cache_group == "text_generation":
            runtime.response_generator = cached_cache.get("response_generator")
            runtime.apc_manager = cached_cache.get("apc_manager")
        logger.debug("Using cached model: %s (adapter=%s)", model_path, adapter_path)
        return (
            cached_cache["model"],
            cached_cache["processor"],
            cached_cache["config"],
        )

    # If this kind has a different model cached, clear only that cache group.
    if cached_cache:
        logger.info("New %s model requested; clearing its existing cache.", cache_group)
        _unload_model_cache_group(cache_group)

    if load_as_mesh:
        if adapter_path is not None:
            raise HTTPException(400, "Adapters are not supported for 3D generation")
        model = load_3d_model(model_path, revision=revision)
        config = SimpleNamespace(model_type="idol", text_config=None)
        registry.set(
            cache_group,
            {
                "cache_key": cache_key,
                "model_path": model_path,
                "adapter_path": None,
                "model": model,
                "processor": None,
                "config": config,
                "model_kind": "mesh_generation",
            },
        )
        return model, None, config

    if load_as_edit:
        if adapter_path is not None:
            raise HTTPException(
                status_code=400,
                detail="Adapters are not supported for image edit models.",
            )
        logger.info("Loading image edit model: %s", model_path)
        try:
            model = load_image_edit_model(model_path)
        except ValueError as e:
            raise HTTPException(
                status_code=400, detail=f"Unsupported image edit model: {e}"
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to load image edit model: {e}"
            ) from e
        config = SimpleNamespace(
            model_type=getattr(model, "family", "image_edit"),
            text_config=None,
        )
        cache = {
            "cache_key": cache_key,
            "model_path": model_path,
            "adapter_path": None,
            "model": model,
            "processor": None,
            "config": config,
            "model_kind": "image_edit",
            "generation_lock": Lock(),
        }
        registry.set(cache_group, cache)
        return model, None, config

    if load_as_image:
        if adapter_path is not None:
            raise HTTPException(
                status_code=400,
                detail="Adapters are not supported for image generation models.",
            )
        logger.info("Loading image generation model: %s", model_path)
        try:
            model = load_image_generation_model(model_path)
        except ValueError as e:
            raise HTTPException(
                status_code=400, detail=f"Unsupported image generation model: {e}"
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to load image generation model: {e}"
            ) from e
        config = SimpleNamespace(
            model_type=getattr(model, "family", "image_generation"),
            text_config=None,
        )
        cache = {
            "cache_key": cache_key,
            "model_path": model_path,
            "adapter_path": None,
            "model": model,
            "processor": None,
            "config": config,
            "model_kind": "image_generation",
            "generation_lock": Lock(),
        }
        registry.set(cache_group, cache)
        return model, None, config

    if load_as_audio:
        if adapter_path is not None:
            raise HTTPException(
                status_code=400,
                detail="Adapters are not supported for audio models.",
            )
        logger.info("Loading audio model: %s", model_path)
        try:
            if model_kind in ("audio_diarization", "audio_speaker_embedding"):
                from .audio_speakers import load_speaker_model

                model = load_speaker_model(model_path, model_kind, revision)
            else:
                model = _server_package_attr("load_audio_model", load_audio_model)(
                    model_path
                )
        except RepositoryNotFoundError as e:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Model not found: {model_path!r} is not a known "
                    "Hugging Face repo or local path"
                ),
            ) from e
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(
                status_code=400, detail=f"Unsupported audio model: {e}"
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to load audio model: {e}"
            ) from e
        config = SimpleNamespace(
            model_type=getattr(model, "model_type", "audio"),
            text_config=None,
        )
        cache = {
            "cache_key": cache_key,
            "model_path": model_path,
            "adapter_path": None,
            "model": model,
            "processor": None,
            "config": config,
            "model_kind": model_kind,
            "generation_lock": Lock(),
        }
        registry.set(cache_group, cache)
        return model, None, config

    if load_as_decision:
        from ..utils import load

        if adapter_path is not None:
            raise HTTPException(
                status_code=400, detail="Decision adapters are not supported"
            )
        try:
            model, processor = load(
                model_path, trust_remote_code=get_trust_remote_code()
            )
            if not getattr(model, "decision_types", ()):
                raise ValueError("This model does not support decision prediction")
        except RepositoryNotFoundError as error:
            raise HTTPException(
                status_code=404, detail=f"Model not found: {model_path}"
            ) from error
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(
                status_code=500, detail=f"Failed to load decision model: {error}"
            ) from error
        config = model.config
        registry.set(
            cache_group,
            {
                "cache_key": cache_key,
                "model_path": model_path,
                "adapter_path": None,
                "model": model,
                "processor": processor,
                "config": config,
                "model_kind": "decision",
            },
        )
        return model, processor, config

    if load_as_embedding:
        if adapter_path is not None:
            raise HTTPException(
                status_code=400,
                detail="Adapters are not supported for embedding models.",
            )
        logger.info("Loading embedding model: %s", model_path)
        from ..embedding_loader import load_embedding_model
        from ..models.pooling import read_pooling_config
        from ..utils import get_model_path, load_processor

        try:
            model_dir = get_model_path(model_path)
            model = load_embedding_model(model_dir)
            processor = load_processor(model_dir, add_detokenizer=False)
        except RepositoryNotFoundError as e:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Model not found: {model_path!r} is not a known "
                    "Hugging Face repo or local path"
                ),
            ) from e
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(
                status_code=400, detail=f"Unsupported embedding model: {e}"
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to load embedding model: {e}"
            ) from e
        model.pooling_config = read_pooling_config(model_dir)
        config = SimpleNamespace(
            model_type=getattr(model, "model_type", "embedding"),
            text_config=None,
        )
        cache = {
            "cache_key": cache_key,
            "model_path": model_path,
            "adapter_path": None,
            "model": model,
            "processor": processor,
            "config": config,
            "model_kind": "embedding",
        }
        registry.set(cache_group, cache)
        return model, processor, config

    if load_as_reranker:
        if adapter_path is not None:
            raise HTTPException(
                status_code=400,
                detail="Adapters are not supported for reranker models.",
            )
        logger.info("Loading reranker model: %s", model_path)
        from ..reranker_loader import load_reranker

        try:
            model, processor = load_reranker(model_path)
        except RepositoryNotFoundError as e:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Model not found: {model_path!r} is not a known "
                    "Hugging Face repo or local path"
                ),
            ) from e
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(
                status_code=400, detail=f"Unsupported reranker model: {e}"
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to load reranker model: {e}"
            ) from e
        config = model.config
        try:
            kind = reranker_kind(config)
        except ValueError as e:
            raise HTTPException(
                status_code=400,
                detail=str(e),
            ) from e
        if kind != RerankerKind.SEQUENCE_CLASSIFIER:
            try:
                ensure_reranker_chat_template(processor, model_path)
            except ValueError as e:
                raise HTTPException(
                    status_code=400, detail=f"Unsupported reranker model: {e}"
                ) from e
        cache = {
            "cache_key": cache_key,
            "model_path": model_path,
            "adapter_path": None,
            "model": model,
            "processor": processor,
            "config": config,
            "model_kind": "reranker",
        }
        registry.set(cache_group, cache)
        return model, processor, config

    cfg = runtime.config
    vision_cache_size = cfg.vision_cache_size
    vision_cache = VisionFeatureCache(max_size=vision_cache_size)

    kv_bits = cfg.kv_bits if cfg.kv_bits is not None else get_quantized_kv_bits()
    default_key_bits, default_value_bits = get_quantized_kv_split_bits()
    kv_key_bits = cfg.kv_key_bits if cfg.kv_key_bits is not None else default_key_bits
    kv_value_bits = (
        cfg.kv_value_bits if cfg.kv_value_bits is not None else default_value_bits
    )
    default_key_scheme, default_value_scheme = get_kv_split_schemes()
    kv_key_scheme = (
        cfg.kv_key_scheme if cfg.kv_key_scheme is not None else default_key_scheme
    )
    kv_value_scheme = (
        cfg.kv_value_scheme if cfg.kv_value_scheme is not None else default_value_scheme
    )
    kv_group_size = (
        cfg.kv_group_size if cfg.kv_group_size is not None else get_kv_group_size()
    )
    quantized_kv_start = (
        cfg.quantized_kv_start
        if cfg.quantized_kv_start is not None
        else get_quantized_kv_start()
    )
    kv_quant_scheme = cfg.kv_quant_scheme or get_kv_quant_scheme()

    runtime.apc_manager = _apc.from_env(
        model_namespace=_apc.apc_disk_namespace(
            model_path,
            adapter_path=adapter_path,
            kv_bits=kv_bits,
            kv_key_bits=kv_key_bits,
            kv_value_bits=kv_value_bits,
            kv_group_size=kv_group_size,
            kv_quant_scheme=kv_quant_scheme,
            quantized_kv_start=quantized_kv_start,
        ),
        overrides=cfg.apc_overrides(),
    )

    def publish_loading(event):
        if event["stage"] not in ("failed", "cancelled", "ready"):
            check_cancelled()
            if runtime.distributed_worker is not None and event["stage"] != "starting":
                runtime.distributed_worker.check_loading_cancelled(
                    scope.request_id if scope else None
                )
        runtime.model_load_progress = {**event, "adapter_path": adapter_path}

    progress = LoadingProgress(model_path, publish_loading)
    response_generator = None
    try:
        progress("starting")
        draft_options = _draft_generator_options(draft)
        response_generator = ResponseGenerator(
            model_path=model_path,
            adapter_path=adapter_path,
            vision_cache=vision_cache,
            kv_bits=kv_bits,
            kv_key_bits=kv_key_bits,
            kv_value_bits=kv_value_bits,
            kv_key_scheme=kv_key_scheme,
            kv_value_scheme=kv_value_scheme,
            kv_group_size=kv_group_size,
            kv_quant_scheme=kv_quant_scheme,
            quantized_kv_start=quantized_kv_start,
            top_logprobs_k=get_top_logprobs_k(),
            apc_manager=runtime.apc_manager,
            **draft_options,
            load_progress_callback=progress.update,
        )
        model, processor, config = response_generator.wait_until_ready()
        check_cancelled()
    except Exception as error:
        progress("cancelled" if isinstance(error, ModelLoadCancelled) else "failed")
        if response_generator is not None:
            if runtime.distributed_worker is not None:
                response_generator.stop_and_join(timeout=None)
            else:
                response_generator.stop_and_join()
        elif runtime.apc_manager is not None:
            runtime.apc_manager.close()
        runtime.apc_manager = None
        vision_cache.clear()
        raise

    # Dry-run APC layout when the shared pool is enabled (log-only; never blocks serve).
    if runtime.apc_manager is not None:
        try:
            _apc.self_check_model_apc(model, kv_bits=kv_bits)
        except Exception as exc:
            logger.warning("APC self-check raised unexpectedly: %s", exc)

    cache = {
        "cache_key": cache_key,
        "model_path": model_path,
        "adapter_path": adapter_path,
        "model": model,
        "processor": processor,
        "config": config,
        "vision_cache": vision_cache,
        "model_kind": "text_generation",
        "response_generator": response_generator,
        "apc_manager": runtime.apc_manager,
    }
    registry.set(cache_group, cache)
    runtime.response_generator = response_generator
    runtime.apc_manager = cache["apc_manager"]
    progress("ready")

    return model, processor, config


# Synchronous unload function for internal use
def unload_model_sync():
    unloaded_any = False
    if runtime.mesh_jobs is not None:
        runtime.mesh_jobs.shutdown()
    if runtime.audio_queue is not None:
        is_audio_worker = getattr(
            runtime.audio_queue, "is_worker_thread", lambda: False
        )
        if not is_audio_worker():
            logger.info("Stopping audio request queue.")
            runtime.audio_queue.stop_and_join()
            runtime.audio_queue = None
            unloaded_any = True
    if runtime.realtime_engine is not None:
        is_realtime_worker = getattr(
            runtime.realtime_engine, "is_worker_thread", lambda: False
        )
        if not is_realtime_worker():
            logger.info("Stopping realtime VoiceChat engine.")
            runtime.realtime_engine.stop_and_join()
            runtime.realtime_engine = None
            unloaded_any = True

    registry = _model_cache_registry()
    for cache_group in [key for key, _ in registry.items()]:
        unloaded_any = _unload_model_cache_group(cache_group) or unloaded_any

    runtime.response_generator = None
    runtime.apc_manager = None
    runtime.model_load_progress = None
    gc.collect()
    mx.clear_cache()
    if unloaded_any:
        logger.info("Model caches cleared.")
    return unloaded_any


_protocol_deps = SimpleNamespace(
    INHERIT_ADAPTER=_INHERIT_ADAPTER,
    get_cached_model=lambda *args, **kwargs: _server_package_attr("get_cached_model")(
        *args, **kwargs
    ),
    generate=lambda *args, **kwargs: _server_package_attr("generate")(*args, **kwargs),
    stream_generate=lambda *args, **kwargs: _server_package_attr("stream_generate")(
        *args, **kwargs
    ),
    apply_chat_template=lambda *args, **kwargs: _server_package_attr(
        "apply_chat_template"
    )(*args, **kwargs),
    infer_tool_parser_from_processor=lambda *args, **kwargs: _server_package_attr(
        "_infer_tool_parser_from_processor"
    )(*args, **kwargs),
    load_tool_module=lambda *args, **kwargs: _server_package_attr("load_tool_module")(
        *args, **kwargs
    ),
    build_gen_args=_build_gen_args,
    read_tenant_id=_read_tenant_id,
    preflight_stream_context_budget=_preflight_stream_context_budget,
    as_plain_dict=_as_plain_dict,
    split_thinking=_split_thinking,
    count_thinking_tag_tokens=_count_thinking_tag_tokens,
    make_logprob_content=_make_logprob_content,
    build_metrics_envelope=_build_metrics_envelope,
)
register_anthropic_routes(inference_router, _protocol_deps)
register_openai_routes(inference_router, _protocol_deps)
register_audio_routes(inference_router, _protocol_deps)
register_realtime_routes(inference_router, _protocol_deps)
register_decision_routes(inference_router, _protocol_deps)
register_mesh_routes(inference_router, _protocol_deps)
register_embeddings_routes(inference_router, _protocol_deps)
register_reranking_routes(inference_router, _protocol_deps)


@inference_router.get("/models", response_model=ModelsResponse)
@inference_router.get(
    "/v1/models",
    response_model=ModelsResponse,
    include_in_schema=False,
)
def models_endpoint(
    model_dir: Annotated[
        Optional[List[str]],
        Query(
            description=(
                "Additional model folder or parent containing model folders on the "
                "server filesystem. Repeat for multiple paths. Applies only to this "
                "request, in addition to the cache and configured model directories."
            )
        ),
    ] = None,
):
    """
    Return cached and loaded models, indicating which are loaded in this process.

    Inspect the shared cache, configured directories, and request-specific paths.
    """
    models = {model["id"]: model for model in _served_model_entries()}

    try:
        hf_cache_info = _server_package_attr("scan_cache_dir", scan_cache_dir)()
    except CacheNotFound:
        hf_cache_info = SimpleNamespace(repos=[])

    loaded_paths = set()
    for model_id in models:
        path = Path(model_id).expanduser()
        try:
            if path.is_dir():
                loaded_paths.add(path.resolve())
        except (OSError, RuntimeError):
            continue
    paths = [p for p in os.environ.get(MODEL_PATHS_ENV, "").split(os.pathsep) if p]
    paths.extend(p for p in model_dir or [] if p)
    for model in discover_models(hf_cache_info, paths):
        if model["id"] not in models and model["path"] not in loaded_paths:
            models[model["id"]] = _model_info(
                model["id"],
                model["created"],
                reasoning_efforts=model_reasoning_efforts(model["path"]),
            )

    return {
        "object": "list",
        "data": sorted(models.values(), key=lambda model: model["id"].lower()),
    }


@inference_router.get("/images/defaults", response_model=ImageSamplingDefaults)
@inference_router.get(
    "/v1/images/defaults", response_model=ImageSamplingDefaults, include_in_schema=False
)
def image_defaults_endpoint(
    model: Annotated[str, Query(min_length=1)],
    task: Literal["generate", "edit"] = "generate",
):
    """Resolve sampling defaults using metadata only, without loading weights."""
    try:
        return resolve_image_defaults(model, task=task)
    except NotImplementedError as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


app.include_router(inference_router)


# MLX_VLM API endpoints


@app.middleware("http")
async def add_server_header(request: Request, call_next):
    response = await call_next(request)
    response.headers["Server"] = f"mlx_vlm/{__version__}"
    return response


@app.middleware("http")
async def route_distributed_request(request: Request, call_next):
    from .distributed import CANCEL_ROUTE, REQUEST_HEADER, ROUTES

    path = request.url.path
    worker = runtime.distributed_worker
    if (
        path == "/internal/distributed/shutdown"
        and request.method == "POST"
        and worker is not None
    ):
        try:
            _require_cluster_api_key(request)
            body = await request.json()
            group_id = os.environ.get("MLX_VLM_GROUP_ID")
            if (
                not group_id
                or not isinstance(body, dict)
                or body.get("group_id") != group_id
            ):
                raise HTTPException(409, "Distributed group identity changed")

            def drain():
                # The HTTP loop stays responsive while a native call completes.
                # The lock covers to_thread loaders even if their HTTP waiter left.
                with _model_load_lock:
                    worker.drain_generators()
                    unload_model_sync()

            result = worker.request_shutdown(drain)
            return JSONResponse(result, 200 if result["quiescent"] else 202)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse({"detail": "Invalid shutdown body"}, 422)
        except HTTPException as error:
            return JSONResponse({"detail": error.detail}, error.status_code)
    if path == "/internal/distributed/session":
        return await call_next(request)
    if path == CANCEL_ROUTE and request.method == "POST" and worker is not None:
        try:
            _require_management_api_key(request)
            body = await request.json()
            request_id = body.get("request_id") if isinstance(body, dict) else None
            if (
                not isinstance(request_id, str)
                or len(request_id) != 32
                or any(c not in "0123456789abcdef" for c in request_id)
            ):
                raise HTTPException(422, "Invalid distributed request ID")
            worker.remember_cancellations([request_id])
            from . import continuation

            with continuation.CHECKPOINTS.lock:
                record = continuation.CHECKPOINTS.records.get(request_id)
            if (
                record is not None
                and record.session is not None
                and record.lease == record.session.lease
            ):
                record.session.dispose("Distributed request cancelled")
            return JSONResponse({"cancelled": request_id}, 202)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse({"detail": "Invalid cancellation body"}, 422)
        except HTTPException as error:
            return JSONResponse({"detail": error.detail}, error.status_code)
    if request.method != "POST":
        if worker is not None and request.method not in {"GET", "HEAD", "OPTIONS"}:
            return JSONResponse(
                {"detail": "Distributed worker settings are fixed at startup"}, 400
            )
        return await call_next(request)
    if path not in ROUTES:
        if worker is not None:
            return JSONResponse(
                {"detail": "This endpoint is unavailable on a distributed worker"}, 400
            )
        return await call_next(request)
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return await call_next(request)
    if not isinstance(body, dict):
        return await call_next(request)
    requested = body.get("distributed", False)
    if not isinstance(requested, bool):
        return JSONResponse({"detail": "distributed must be a boolean"}, 422)
    if not requested:
        if worker is not None:
            return JSONResponse(
                {"detail": "Send requests through the distributed coordinator"}, 400
            )
        return await call_next(request)
    try:
        # Authenticate before downloading, transferring or loading anything.
        _require_management_api_key(request)
        _require_preload_finished()
        if worker is not None:
            if worker.shutdown_requested.is_set():
                raise HTTPException(409, "Distributed worker is shutting down")
            from .distributed_schedule import RequestScope, request_scope

            request_id = request.headers.get(REQUEST_HEADER, "")
            if len(request_id) != 32 or any(
                c not in "0123456789abcdef" for c in request_id
            ):
                raise HTTPException(
                    400, "Send requests through the distributed coordinator"
                )
            from pydantic import ValidationError

            from .cluster_types import SpeculativeDraft

            try:
                draft = (
                    SpeculativeDraft.model_validate(body["_distributed_draft"])
                    if body.get("_distributed_draft") is not None
                    else None
                )
            except ValidationError as error:
                raise HTTPException(
                    422, "Invalid coordinated draft configuration"
                ) from error
            token = request_scope.set(RequestScope(request_id, draft=draft))
            try:
                return await call_next(request)
            finally:
                request_scope.reset(token)
        coordinator = runtime.distributed_coordinator
        if coordinator is None:
            raise HTTPException(
                503, "Configure --distributed-config to use distributed=true"
            )
        result = await coordinator.relay(path, body, _read_tenant_id(request))
        if isinstance(result, Response):
            return result
        payload, status = result
        return JSONResponse(payload, status_code=status)
    except HTTPException as exc:
        return JSONResponse(
            {"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers
        )


@app.get("/health")
async def health_check(request: Request):
    """
    Check if the server is healthy and what model is loaded.
    """
    _require_management_api_key(request)
    runtime = _server_runtime_snapshot()
    result = {
        "status": "healthy",
        "loaded_model": runtime["loaded_model"],
        "model_ready": runtime["model_ready"],
        "preload_in_progress": runtime["preload_in_progress"],
        "preload_failures": runtime["preload_failures"],
        "model_load_progress": runtime["model_load_progress"],
        "loaded_adapter": runtime["loaded_adapter"],
        "loaded_models": runtime["loaded_models"],
        "loaded_context_size": runtime["loaded_context_size"],
        "configured_context_limit": runtime["configured_context_limit"],
        "effective_context_limit": runtime["effective_context_limit"],
        "loaded_tool_parser": runtime["loaded_tool_parser"],
        "continuous_batching_enabled": runtime["continuous_batching_enabled"],
        "apc_enabled": runtime["apc"]["enabled"],
    }
    from .runtime import runtime as server_runtime

    if server_runtime.distributed_worker is not None:
        result["distributed_worker"] = server_runtime.distributed_worker.info()
    return result


@app.get("/metrics")
@app.get("/v1/metrics", include_in_schema=False)
async def metrics_endpoint(request: Request):
    _require_management_api_key(request)
    payload = runtime.metrics.snapshot()
    payload["server"] = _server_runtime_snapshot()
    return payload


@app.get("/v1/cache/stats")
@app.get("/cache/stats", include_in_schema=False)
async def apc_cache_stats(request: Request):
    """Return Automatic Prefix Cache statistics (or ``enabled=false``)."""
    _require_management_api_key(request)
    if runtime.apc_manager is None:
        return {"enabled": False}
    snap = runtime.apc_manager.stats_snapshot()
    snap["enabled"] = True
    return snap


@app.post("/v1/cache/reset")
@app.post("/cache/reset", include_in_schema=False)
async def apc_cache_reset(request: Request):
    _require_management_api_key(request)
    if runtime.apc_manager is None:
        return {"enabled": False}
    runtime.apc_manager.clear()
    return {"enabled": True, "status": "cleared"}


@app.get("/v1/moe-offload/stats")
@app.get("/moe-offload/stats", include_in_schema=False)
async def moe_offload_stats(request: Request):
    """Report the loaded model's expert-offload eviction state (or
    ``enabled=false`` for a normal, non-offloaded checkpoint)."""
    _require_management_api_key(request)
    model = getattr(runtime.response_generator, "model", None)
    store = getattr(model, "moe_offload_store", None)
    if store is None:
        return {"enabled": False}
    snap = store.stats()
    snap["enabled"] = True
    return snap


def _settings_operation(payload: dict):
    if "op" in payload or "values" in payload:
        op = payload.get("op", "merge")
        if op not in ("merge", "replace"):
            raise HTTPException(status_code=400, detail=f"unsupported op {op!r}")
        values = payload.get("values")
        if not isinstance(values, dict):
            raise HTTPException(status_code=400, detail="values must be a JSON object")
        return op, values
    return "merge", payload


@app.get("/v1/settings")
@app.get("/settings", include_in_schema=False)
async def get_runtime_settings(request: Request):
    _require_management_api_key(request)
    cfg = runtime.config
    return {
        "schema": cfg.schema(),
        "current": cfg.current(),
        "fingerprint": cfg.fingerprint(),
    }


@app.patch("/v1/settings")
@app.patch("/settings", include_in_schema=False)
async def update_runtime_settings(request: Request):
    _require_management_api_key(request)
    _require_preload_finished(409)
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")
    op, values = _settings_operation(payload)
    before = runtime.config.current()
    applied, rejected = runtime.config.apply_changes(values, op=op)
    current = runtime.config.current()
    changed = {name: value for name, value in current.items() if before[name] != value}
    return {
        "op": op,
        "applied": applied,
        "rejected": rejected,
        "reload_kinds": sorted(runtime.config.reload_kinds(changed)),
        "fingerprint": runtime.config.fingerprint(),
        "current": current,
    }


@app.post("/unload")
async def unload_model_endpoint(request: Request):
    """
    Unload the currently loaded model from memory.
    """
    _require_management_api_key(request)
    # Loading now yields the HTTP loop. Do not unload a half-initialized model.
    _require_preload_finished(409)
    if not _model_load_lock.acquire(blocking=False):
        raise HTTPException(
            409, {"code": "model_loading", "message": "Retry after loading finishes"}
        )
    try:
        snapshot = _server_runtime_snapshot()
        unloaded_info = {
            "model_name": snapshot["loaded_model"],
            "adapter_name": snapshot["loaded_adapter"],
            "models": snapshot["loaded_models"],
        }

        if not unload_model_sync():  # Use the synchronous unload function
            return {
                "status": "no_model_loaded",
                "message": "No model is currently loaded",
            }

        return {
            "status": "success",
            "message": "Model unloaded successfully",
            "unloaded": unloaded_info,
        }
    finally:
        _model_load_lock.release()


def main():
    from .cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()


def _require_cluster_api_key(request: HTTPConnection) -> None:
    # Mutation and worker identity must never silently become unauthenticated.
    if _server_api_key() is None:
        raise HTTPException(
            503, "Set MLX_VLM_SERVER_API_KEY to enable cluster management"
        )
    _require_management_api_key(request)


from .cluster import router as _cluster_router

app.include_router(_cluster_router(_require_cluster_api_key))

from .distributed_sessions import router as _session_router

app.include_router(_session_router(_require_cluster_api_key))


_cluster_openapi = app.openapi


def _openapi_with_stream_events():
    schema = _cluster_openapi()
    from .cluster_types import ClusterEvent, GenerationProgress, PromptProgress

    for event in (ClusterEvent, GenerationProgress, PromptProgress):
        schema["components"]["schemas"][event.__name__] = event.model_json_schema(
            ref_template="#/components/schemas/{model}"
        )
    return schema


app.openapi = _openapi_with_stream_events
