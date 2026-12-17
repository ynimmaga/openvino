# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""vLLM general plugin (`vllm.general_plugins`) wiring torch.compile(backend="openvino") into the CPU runner."""

import contextlib
import itertools
import logging
import os
import re
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

# One id per compiled model for execute.py's caches; id()-based keys can be recycled after GC.
_next_model_id: Iterator[int] = itertools.count()

# Patches that failed to apply; an OV run then raises instead of compiling without OV's options.
_PATCH_ERRORS: list[str] = []


def _ov_active(self: Any) -> bool:
    """True if `self.vllm_config.compilation_config` requests the OV backend."""
    return _ov_requested(getattr(self, "vllm_config", None))


def _ov_requested(vllm_config: Any) -> bool:
    """True if `vllm_config.compilation_config` requests the OV backend."""
    comp_cfg = getattr(vllm_config, "compilation_config", None)
    if comp_cfg is None:
        return False
    try:
        mode = getattr(comp_cfg, "mode", None)
        mode_name = getattr(mode, "name", None) if mode is not None else None
        backend = getattr(comp_cfg, "backend", None)
    except Exception:
        return False
    return mode_name == "STOCK_TORCH_COMPILE" and backend == "openvino"


# OV options a user may set in compilation_config.inductor_compile_config, its only free-form
# dict; vLLM forwards it only to inductor, so the plugin reads it here.
_USER_OPTION_KEYS = ("device", "config")


def _ov_user_options(vllm_config: Any) -> dict[str, Any]:
    """The `_USER_OPTION_KEYS` entries of `compilation_config.inductor_compile_config`."""
    comp_cfg = getattr(vllm_config, "compilation_config", None)
    user = getattr(comp_cfg, "inductor_compile_config", None) or {}
    return {key: user[key] for key in _USER_OPTION_KEYS if key in user}


def _find_lm_head(model: "torch.nn.Module") -> "torch.nn.Module | None":
    """The model's lm_head; multimodal wrappers (e.g. Gemma 4) keep it on their language model."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "get_language_model"):
        lm_head = getattr(model.get_language_model(), "lm_head", None)
    return lm_head


def _model_device(model: Any) -> str:
    """The OV device the model's forward is compiled for."""
    return str((getattr(model, "_ov_compile_options", None) or {}).get("device", "CPU"))


def _ov_device(vllm_config: Any) -> str:
    """The OV device requested through compilation_config (see _ov_user_options)."""
    return str(_ov_user_options(vllm_config).get("device", "CPU"))


def _on_ov_gpu(vllm_config: Any) -> bool:
    return _ov_requested(vllm_config) and _ov_device(vllm_config).startswith("GPU")


def _int8_lm_head_source(model: Any, weight: "torch.Tensor") -> "tuple[Any, Any, Any] | None":
    """The stashed int8 tensors `weight` was decompressed from, or None; pops the stash.

    Matched on content, not name: a tied lm_head has no checkpoint entry of its own.
    """
    from openvino.frontend.pytorch.torchdynamo.vllm.embedding import match_int8

    stash = getattr(model, "_ov_nncf_int8_weights", None) or {}
    model._ov_nncf_int8_weights = {}
    return match_int8(stash, weight)


def _install_ov_lm_head(model: "torch.nn.Module") -> None:
    """(Re)build `lm_head.cpu_linear` from the current weight: OV by default on GPU, oneDNN on CPU (OV_LM_HEAD)."""
    int4 = None
    fn = None
    try:
        import vllm._cpu_ops as _ops
        from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm
        from openvino.frontend.pytorch.torchdynamo.vllm.embedding import int4_embedding_of
        from openvino.frontend.pytorch.torchdynamo.vllm.lm_head import build_ov_lm_head
        lm_head = _find_lm_head(model)
        if lm_head is not None and hasattr(lm_head, "weight") and not lm_head.weight.is_meta:
            device = _model_device(model)
            int4 = int4_embedding_of(model, lm_head.weight)
            on_ov = os.environ.get("OV_LM_HEAD", "0" if device.startswith("CPU") else "1") != "0"
            if int4 is not None and not on_ov:
                logger.warning("[OV plugin] lm_head is tied to an int4 embedding with no dense "
                               "weight, so it runs on OV despite OV_LM_HEAD=0")
            if on_ov or int4 is not None:
                try:
                    fn = build_ov_lm_head(
                        lm_head.weight.data, device=device, int4=int4,
                        int8=None if int4 is not None else _int8_lm_head_source(model, lm_head.weight.data))
                except Exception as _e:
                    logger.warning("[OV plugin] lm_head OV compile failed: %s", _e)
            # Unread on the oneDNN path; drop the ~V*H bytes it holds.
            model._ov_nncf_int8_weights = {}
            model._ov_lm_head_on_ov = fn is not None
            if fn is not None:
                lm_head.cpu_linear = fn
            elif int4 is None:
                _saved = getattr(_ops, "_supports_onednn", True)
                _ops._supports_onednn = True
                try:
                    # Keep the weight: a later rebuild needs it.
                    dispatch_cpu_unquantized_gemm(lm_head, remove_weight=False)
                    logger.info("[OV plugin] lm_head re-dispatched with onednn enabled")
                except Exception as _e:
                    logger.warning("[OV plugin] lm_head onednn re-dispatch failed: %s", _e)
                finally:
                    _ops._supports_onednn = _saved
    except Exception as _e:
        # Warning, not debug: a silent fallback here once cost ~30% GPU decode speed unnoticed.
        logger.warning("[OV plugin] lm_head fast path unavailable: %s", _e)
    if int4 is not None and fn is None:
        raise RuntimeError(
            "OpenVINO vLLM backend: lm_head is tied to an int4 embedding, which has no dense "
            "weight, and could not be compiled int4 on OV; set OV_INT4_EMBEDDING=0 to load it dense")


def _fused_head_supported(model: Any) -> bool:
    """The fused head traces lm_head into the graph: not when it is tied to an int4 embedding with no dense weight."""
    from openvino.frontend.pytorch.torchdynamo.vllm.embedding import int4_embedding_of
    lm_head = _find_lm_head(model)
    if lm_head is not None and hasattr(lm_head, "weight") and int4_embedding_of(model, lm_head.weight) is not None:
        logger.warning("[OV plugin] OV_FUSED_HEAD ignored: lm_head is tied to an int4 embedding")
        return False
    return True


def _install_fused_lm_head(model: Any) -> None:
    """Point the traced lm_head at the checkpoint's int8 table, if it has one; pops the stash either way."""
    lm_head = _find_lm_head(model)
    weight = getattr(lm_head, "weight", None)
    int8 = None
    if weight is not None and not weight.is_meta:
        int8 = _int8_lm_head_source(model, weight.data)
    model._ov_nncf_int8_weights = {}
    if int8 is not None:
        from openvino.frontend.pytorch.torchdynamo.vllm import fused_head
        fused_head.use_int8_lm_head(lm_head, *int8)


_KV_UPDATE_BACKENDS: dict[type, type] = {}


def _kv_update_owned_backend(base: type) -> type:
    """`base` subclass with forward_includes_kv_cache_update=True, one per base (vLLM groups layers by class)."""
    cached = _KV_UPDATE_BACKENDS.get(base)
    if cached is None:
        from vllm.v1.attention.backend import subclass_attention_backend_with_overrides
        cached = subclass_attention_backend_with_overrides(
            name_prefix="OVKVUpdate",
            attention_backend_cls=base,
            overrides={"forward_includes_kv_cache_update": True},
        )
        _KV_UPDATE_BACKENDS[base] = cached
    return cached


def _unsupported_attention_features(module: "torch.nn.Module") -> list[str]:
    """Settings of one attention layer the OV PagedAttention translator would silently drop."""
    from vllm.v1.attention.backend import AttentionType
    impl = getattr(module, "impl", None)
    features = []
    if getattr(impl, "alibi_slopes", None) is not None:
        features.append("ALiBi slopes")
    if getattr(impl, "sinks", None) is not None:
        features.append("attention sinks")
    if getattr(impl, "logits_soft_cap", None):
        features.append("logits soft-capping")
    attn_type = getattr(impl, "attn_type", AttentionType.DECODER)
    if attn_type != AttentionType.DECODER:
        features.append(f"attention type {attn_type}")
    return features


def _own_kv_cache_update(model: "torch.nn.Module") -> int:
    """Let OV's PagedAttention own this model's KV-cache write, per layer (CPUAttentionBackend is process-global).

    Refuses a model with unsupported attention first: there is no falling back to vLLM's attention afterwards.
    """
    from vllm.v1.attention.backend import AttentionBackend
    layers = []
    for name, module in model.named_modules():
        # Some layers hold an AttentionBackendEnum here, not a backend class.
        backend = getattr(module, "attn_backend", None)
        if (isinstance(backend, type) and issubclass(backend, AttentionBackend)
                and not backend.forward_includes_kv_cache_update):
            layers.append((name, module, backend))
    unsupported = {name: features for name, module, _ in layers
                   if (features := _unsupported_attention_features(module))}
    if unsupported:
        first = next(iter(unsupported))
        raise NotImplementedError(
            f"The OpenVINO backend does not support {', '.join(unsupported[first])} in attention "
            f"(layer {first!r}, {len(unsupported)} layer(s) affected). Run this model without "
            f"the OpenVINO compilation backend.")
    for _, module, backend in layers:
        module.attn_backend = _kv_update_owned_backend(backend)
    return len(layers)


# Past the limit dynamo falls back to eager, which corrupts decode once OV owns the KV-cache write.
_DYNAMO_CACHE_SIZE_LIMIT_DEFAULT = 64


def _raise_dynamo_cache_limit() -> None:
    """Raise dynamo's cache_size_limit unless customized; OV_DYNAMO_FAIL_ON_CACHE_LIMIT=1 errors on exhaustion."""
    try:
        import torch._dynamo.config as _dynamo_cfg
    except Exception as _e:
        logger.debug("[OV plugin] dynamo cache_size_limit raise skipped: %s", _e)
        return
    limit = int(os.environ.get(
        "OV_DYNAMO_CACHE_SIZE_LIMIT", _DYNAMO_CACHE_SIZE_LIMIT_DEFAULT))
    if _dynamo_cfg.cache_size_limit == 8 and limit != 8:
        _dynamo_cfg.cache_size_limit = limit
        logger.debug("[OV plugin] dynamo cache_size_limit raised 8 -> %d", limit)
    if os.environ.get("OV_DYNAMO_FAIL_ON_CACHE_LIMIT", "0") != "0":
        _dynamo_cfg.fail_on_recompile_limit_hit = True
        logger.debug("[OV plugin] dynamo fail_on_recompile_limit_hit enabled")


# Forward inputs sized by the step's token count, and the index of that dim.
# positions is [3, num_tokens] under M-RoPE, hence -1.
_TOKEN_DIM_INPUTS = {"input_ids": 0, "positions": -1, "inputs_embeds": 0}


def _mark_token_dim_dynamic(compiled_forward: "Callable[..., Any]",
                            eager_forward: "Callable[..., Any]") -> "Callable[..., Any]":
    """Wrap `compiled_forward` so dynamo's first trace has a symbolic token count.

    Otherwise the profile run compiles a static model, then the first request a dynamic one.
    """
    import inspect
    import torch
    param_names = list(inspect.signature(eager_forward).parameters)

    def forward(*args: Any, **kwargs: Any) -> Any:
        for name, dim in _TOKEN_DIM_INPUTS.items():
            tensor = kwargs.get(name)
            if tensor is None and name in param_names and param_names.index(name) < len(args):
                tensor = args[param_names.index(name)]
            if isinstance(tensor, torch.Tensor) and tensor.dim() > 0:
                torch._dynamo.maybe_mark_dynamic(tensor, dim if dim >= 0 else tensor.dim() + dim)
        return compiled_forward(*args, **kwargs)

    return forward


_SELF_ROOTED_GUARD = re.compile(r"(\w+\()*self\b")


def _drop_self_guards(guard_entries: "Sequence[Any]") -> list[bool]:
    """Dynamo `guard_filter_fn`: drop guards rooted at `self`, keep those on inputs and globals.

    Weights are OV constants, so `self` guards (~20k on Gemma 4, per step) can't change the graph.
    """
    # Names are source expressions, possibly wrapped: "self._modules[...]", "dict(type(self)...)".
    keep = [not _SELF_ROOTED_GUARD.match(entry.name) for entry in guard_entries]
    logger.debug("[OV plugin] dynamo guards: kept %d of %d", sum(keep), len(keep))
    return keep


def _compile_ov_forward(model: "torch.nn.Module", options: dict[str, Any]) -> None:
    import torch
    from openvino.frontend.pytorch.torchdynamo.vllm import fused_head
    if os.environ.get("OV_DYNAMO_FULL_GUARDS", "0") == "0":
        options = dict(options, guard_filter_fn=_drop_self_guards)
    fused = fused_head.enabled() and hasattr(model, "compute_logits") and _fused_head_supported(model)
    compiled = torch.compile(
        fused_head.fused_forward(model) if fused else model._ov_eager_forward,
        backend="openvino",
        fullgraph=False,
        dynamic=None,
        options=options,
    )
    forward = _mark_token_dim_dynamic(compiled, model._ov_eager_forward)
    if not fused:
        model.forward = forward
        return
    if getattr(model, "_ov_fused_step", None) is None:
        model._ov_fused_step = fused_head._Step()
        fused_head.install_compute_logits(model)
    fused_head.install_forward(model, forward)


def _rebuild_ov_model(runner: Any, model: "torch.nn.Module") -> None:
    """Recompile the OV forward and lm_head after an in-place weight update, which frozen constants don't see."""
    recompiled = getattr(model, "_ov_eager_forward", None) is not None
    if recompiled:
        import torch
        from openvino.frontend.pytorch.torchdynamo import execute
        execute.clear_caches()
        # Dynamo's cached frames hold the old OV graphs.
        torch._dynamo.reset()
        options = dict(model._ov_compile_options, model_id=next(_next_model_id))
        _compile_ov_forward(model, options)
    from openvino.frontend.pytorch.torchdynamo.vllm.embedding import install_compressed_embeddings
    install_compressed_embeddings(model, _model_device(model))
    if getattr(model, "_ov_fused_step", None) is None:
        _install_ov_lm_head(model)
    else:
        _install_fused_lm_head(model)
    if recompiled and hasattr(runner, "warming_up_model"):
        # As at load: the warmup compiles the dynamic serving model, not the first request.
        runner.warming_up_model()


def _patch_stock_compile() -> None:
    """Skip MRV2's own model.compile(backend="openvino") for OV runs; patched_load_model compiles with OV's options."""
    import vllm.v1.worker.gpu.model_runner as _mr
    if getattr(_mr, "_ov_plugin_compile_patched", False):
        return
    _orig = _mr.compile_model_with_stock_torch

    def _patched(model: "torch.nn.Module", vllm_config: Any) -> None:
        if not _ov_requested(vllm_config):
            _orig(model, vllm_config)

    _mr.compile_model_with_stock_torch = _patched
    _mr._ov_plugin_compile_patched = True


def _patch_cpu_model_runner() -> None:
    try:
        from vllm.v1.worker.cpu.model_runner import CPUModelRunner
        _patch_stock_compile()
    except Exception as _e:
        _PATCH_ERRORS.append(f"CPUModelRunner.load_model: {_e!r}")
        return

    if getattr(CPUModelRunner, "_ov_plugin_patched", False):
        return

    _orig_load_model = CPUModelRunner.load_model

    def patched_load_model(self: Any, load_dummy_weights: bool = False, *args: Any, **kwargs: Any) -> None:
        # vLLM's FC layers read _supports_onednn at load; restore it for a later non-OV model.
        is_ov = _ov_active(self)
        global _host_scope_on
        _host_scope_on = is_ov
        if not is_ov:
            try:
                import vllm._cpu_ops as _ops
                if getattr(_ops, "_ov_plugin_onednn_disabled", False):
                    _ops._supports_onednn = getattr(_ops, "_ov_plugin_onednn_saved", True)
                    _ops._ov_plugin_onednn_disabled = False
                    logger.debug("[OV plugin] _supports_onednn restored (backend != openvino)")
            except Exception as _e:
                logger.debug("[OV plugin] _supports_onednn restore skipped: %s", _e)
            _orig_load_model(self, load_dummy_weights, *args, **kwargs)
            return

        try:
            import vllm._cpu_ops as _ops
            if not getattr(_ops, "_ov_plugin_onednn_disabled", False):
                _ops._ov_plugin_onednn_saved = getattr(_ops, "_supports_onednn", True)
                _ops._supports_onednn = False
                _ops._ov_plugin_onednn_disabled = True
                logger.debug("[OV plugin] _supports_onednn forced False (backend=openvino)")
        except Exception as _e:
            logger.debug("[OV plugin] _supports_onednn flip skipped: %s", _e)

        _check_layername()
        _warn_if_unpinned()
        # vLLM picks each Linear's CPU kernel while loading weights.
        with _sgl_kernel_disabled():
            _orig_load_model(self, load_dummy_weights, *args, **kwargs)

        options: dict[str, Any] = {"aot_autograd": True, "vllm": True, "model_id": next(_next_model_id)}
        # The dtype vLLM built the model with, for the frontend decoder.
        _model_dtype = getattr(getattr(self, "model_config", None), "dtype", None)
        if _model_dtype is not None:
            options["default_float_type"] = _model_dtype
        options.update(_ov_user_options(self.vllm_config))

        from openvino.frontend.pytorch.torchdynamo.vllm import owns_kv_cache_update
        if owns_kv_cache_update(options):
            try:
                _n = _own_kv_cache_update(self.model)
                logger.debug(
                    "[OV plugin] kv-cache update ownership moved to OV "
                    "PagedAttention for %d attention layer(s)", _n)
            except NotImplementedError:
                raise  # attention the OV rewrite can't express: refuse the model
            except Exception as _e:
                logger.debug(
                    "[OV plugin] kv_cache_update suppression skipped: %s", _e)

        try:
            import openvino.torch  # registers the backend
        except Exception as e:
            logger.warning("OV plugin: failed to import openvino.torch: %s", e)
            return

        # Undo vLLM's 1-core pin before OV's thread pool is created.
        try:
            from openvino.frontend.pytorch.torchdynamo.vllm import compile_hooks as _vh_aff
            _vh_aff.widen_affinity_if_needed()
        except Exception as _e:
            logger.debug("[OV plugin] affinity widen skipped: %s", _e)
        try:
            from openvino.frontend.pytorch.torchdynamo.vllm import side_channel as _sc
            _sc.set_gdn_runner(self)
        except Exception as _e:
            logger.debug("[OV plugin] GDN state ownership skipped: %s", _e)
        try:
            from openvino.frontend.pytorch.torchdynamo.vllm import host_cores
            host_cores.install()
        except Exception as _e:
            logger.debug("[OV plugin] host-core reservation skipped: %s", _e)

        _raise_dynamo_cache_limit()
        _patch_openvino_compile()
        _warn_if_spinning_single_process()

        logger.info("[OV plugin] Compiling model with torch.compile backend=openvino")
        # Stops dynamo specializing num_tokens==1, so decode reuses prefill's compiled model.
        import torch.fx.experimental._config as _dynamo_cfg
        _dynamo_cfg.backed_size_oblivious = True
        # dynamic=None with only the token dim marked dynamic (see
        # _mark_token_dim_dynamic) -- cheaper than dynamic=True (~1.7x
        # steady-state cost), which symbolizes every dim.
        self.model._ov_eager_forward = self.model.forward
        self.model._ov_compile_options = options
        _compile_ov_forward(self.model, options)

        from openvino.frontend.pytorch.torchdynamo.vllm.embedding import install_compressed_embeddings
        install_compressed_embeddings(self.model, _model_device(self.model))
        if getattr(self.model, "_ov_fused_step", None) is not None:
            # lm_head is traced into the graph; the runner reads the graph's outputs.
            from openvino.frontend.pytorch.torchdynamo.vllm import fused_head
            _install_fused_lm_head(self.model)
            fused_head.install_runner_hooks()
        else:
            # lm_head runs outside forward(), and disabling onednn left it on plain F.linear.
            _install_ov_lm_head(self.model)
        # After the fused-head hooks, so the scope also covers their host-side sampling.
        _scope_mrv2_host_threads()

    CPUModelRunner.load_model = patched_load_model
    CPUModelRunner._ov_plugin_patched = True
    logger.debug("[OV plugin] CPUModelRunner.load_model patched")


# Whether the loaded model runs on OV: the MRV2 thread scoping below is class-wide.
_host_scope_on = False


def _scope_mrv2_host_threads() -> None:
    """Run MRV2's host-side Triton kernels on one OpenMP thread (OV_HOST_SCOPED_THREADS=0 disables).

    triton-cpu spreads each launch over every OpenMP thread, and OV runs set OMP_WAIT_POLICY=PASSIVE, so each launch
    first wakes the sleeping pool: ~0.5 ms for kernels that need microseconds. Other torch ops keep vLLM's count.
    """
    if os.environ.get("OV_HOST_SCOPED_THREADS", "1") == "0":
        return
    try:
        import torch
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except ImportError:
        return  # Model Runner V1
    if getattr(GPUModelRunner, "_ov_host_threads_scoped", False):
        return

    def scoped(fn: "Callable[..., Any]") -> "Callable[..., Any]":
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            threads = torch.get_num_threads()
            if not _host_scope_on or threads == 1:
                return fn(*args, **kwargs)
            # vLLM stubs torch.set_num_threads once its threads are bound, hence the C entry point.
            torch._C.set_num_threads(1)
            try:
                return fn(*args, **kwargs)
            finally:
                torch._C.set_num_threads(threads)
        return wrapper

    for owner, name in ((GPUModelRunner, "prepare_inputs"), (GPUModelRunner, "prepare_attn"),
                        (GPUModelRunner, "postprocess_sampled")):
        setattr(owner, name, scoped(getattr(owner, name)))
    # Only the fused head's [n, K] sampling: vLLM's Sampler sorts the whole vocab and keeps vLLM's thread count.
    from openvino.frontend.pytorch.torchdynamo.vllm import fused_head
    fused_head._mrv2_sample = scoped(fused_head._mrv2_sample)
    GPUModelRunner._ov_host_threads_scoped = True


# The worker's execute_model call after which the serving-time objects are frozen too.
_GC_FREEZE_STEP = 8


def _patch_gc_freeze() -> None:
    """gc.freeze() after warmup and again early in serving, for OV runs (OV_GC_FREEZE=0 disables).

    The worker holds ~1M long-lived objects (model, vLLM state, compiled OV models), which a full collection scans
    in ~160 ms; frozen, collections scan only what serving allocates. vLLM freezes its GPU worker, not the CPU one.
    """
    if os.environ.get("OV_GC_FREEZE", "1") == "0":
        return
    try:
        from vllm.v1.worker.cpu.model_runner import CPUModelRunner
    except Exception:
        return
    if getattr(CPUModelRunner, "_ov_gc_freeze_patched", False):
        return
    import gc
    _orig_warmup = CPUModelRunner.warming_up_model
    _orig_execute = CPUModelRunner.execute_model

    def warming_up_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = _orig_warmup(self, *args, **kwargs)
        if _ov_active(self):
            gc.collect()
            gc.freeze()
        return out

    def execute_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        steps = getattr(self, "_ov_gc_steps", 0) + 1
        if steps <= _GC_FREEZE_STEP:
            self._ov_gc_steps = steps
            if steps == _GC_FREEZE_STEP and _ov_active(self):
                gc.freeze()
        return _orig_execute(self, *args, **kwargs)

    CPUModelRunner.warming_up_model = warming_up_model
    CPUModelRunner.execute_model = execute_model
    CPUModelRunner._ov_gc_freeze_patched = True


def _patch_gdn_warmup_reset() -> None:
    """Drop the OV-owned GDN rows after the worker's warmup: its dummy requests aren't served ones."""
    try:
        from vllm.v1.worker.cpu_worker import CPUWorker
    except Exception:
        return
    if getattr(CPUWorker, "_ov_gdn_reset_patched", False):
        return
    _orig = CPUWorker.compile_or_warm_up_model

    def compile_or_warm_up_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = _orig(self, *args, **kwargs)
        from openvino.frontend.pytorch.torchdynamo.vllm import side_channel
        side_channel._gdn_state.reset()
        return out

    CPUWorker.compile_or_warm_up_model = compile_or_warm_up_model
    CPUWorker._ov_gdn_reset_patched = True


def _patch_reload_weights() -> None:
    """Rebuild the OV model and lm_head after CPUModelRunner.reload_weights."""
    try:
        from vllm.v1.worker.cpu.model_runner import CPUModelRunner
    except Exception as _e:
        _PATCH_ERRORS.append(f"CPUModelRunner.reload_weights: {_e!r}")
        return

    if getattr(CPUModelRunner, "_ov_plugin_reload_patched", False):
        return

    _orig_reload_weights = CPUModelRunner.reload_weights

    def patched_reload_weights(self: Any, *args: Any, **kwargs: Any) -> None:
        _orig_reload_weights(self, *args, **kwargs)
        if _ov_active(self):
            if _released_storages:
                _forget_released(self.model)
            _rebuild_ov_model(self, self.model)
            if _release_enabled(self.vllm_config):
                _release_after_compile(self.model)

    CPUModelRunner.reload_weights = patched_reload_weights
    CPUModelRunner._ov_plugin_reload_patched = True
    logger.debug("[OV plugin] CPUModelRunner.reload_weights patched")


def _patch_worker_update_weights() -> None:
    """Rebuild the OV model and lm_head at CPUWorker.finish_weight_update, once per RLHF sync, not per chunk."""
    try:
        from vllm.v1.worker.cpu_worker import CPUWorker
    except Exception as _e:
        _PATCH_ERRORS.append(f"CPUWorker.finish_weight_update: {_e!r}")
        return

    if getattr(CPUWorker, "_ov_plugin_update_patched", False):
        return

    _orig_finish_weight_update = CPUWorker.finish_weight_update

    def patched_finish_weight_update(self: Any, *args: Any, **kwargs: Any) -> None:
        _orig_finish_weight_update(self, *args, **kwargs)
        model_runner = getattr(self, "model_runner", None)
        if model_runner is not None and _ov_active(model_runner):
            model = model_runner.get_model()
            if _released_storages:
                # A partial update leaves the other released weights reading zeros for the rebuild.
                raise RuntimeError(
                    "OpenVINO vLLM backend: weight updates need the torch weights released after the GPU compile; "
                    "set OV_RELEASE_TORCH_WEIGHTS=0 to keep them")
            if hasattr(model, "modules") and any(
                    getattr(m, "_ov_nncf_int4", None) is not None for m in model.modules()):
                # The dense table was never loaded, so a partial sync would rebuild from garbage.
                raise RuntimeError(
                    "OpenVINO vLLM backend: weight updates need the dense embedding, which an int4 "
                    "embedding never loads; set OV_INT4_EMBEDDING=0 to load it")
            _rebuild_ov_model(model_runner, model)

    CPUWorker.finish_weight_update = patched_finish_weight_update
    CPUWorker._ov_plugin_update_patched = True
    logger.debug("[OV plugin] CPUWorker.finish_weight_update patched")


def _check_layername() -> None:
    """Warn if vLLM latched VLLM_USE_LAYERNAME=1 at import; too late to fix here."""
    try:
        from vllm.utils.torch_utils import _USE_LAYERNAME
    except Exception:
        return
    if not _USE_LAYERNAME:
        return
    logger.warning(
        "[OV plugin] VLLM_USE_LAYERNAME is enabled; the OV backend cannot "
        "compile graphs whose layer_name is a hoisted LayerName input and "
        "will fail with \"'LayerName' object has no attribute 'type'\". Call "
        "openvino.frontend.pytorch.torchdynamo.vllm.preset.set_pre_import_env() "
        "before importing vllm. Setting the env var now has no effect: vLLM "
        "reads it at import, before plugins load."
    )


def _apply_default_env() -> None:
    """Fill in unset env vars only; any user-set value takes priority."""
    defaults = {
        # Caches input bindings and output views across steps; read only by the OV backend.
        "OV_FAST_INFER": "1",
    }
    for key, value in defaults.items():
        if os.environ.get(key) is None:
            os.environ[key] = value
            logger.debug("[OV plugin] %s=%s (default)", key, value)


def _warn_if_unpinned() -> None:
    """Warn when the process is not pinned: threads on several NUMA nodes cut decode memory bandwidth."""
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return
    ncpus = os.cpu_count() or 0
    if ncpus and len(allowed) >= ncpus:
        logger.warning(
            "[OV plugin] process is not CPU-pinned (%d cores visible). "
            "For best decode throughput on multi-socket systems, launch with "
            "`taskset -c 0-N` or `numactl --cpunodebind=0 --membind=0` to pin "
            "to a single NUMA node.",
            len(allowed),
        )


# Only the KV pool; small bookkeeping tensors may rely on zeros.
_LAZY_KV_MIN_BYTES = 64 << 20


@contextlib.contextmanager
def _sgl_kernel_disabled() -> Iterator[None]:
    """Keep vLLM's CPU linears off the SGL kernel for one model load (OV_DISABLE_SGL_KERNEL=0 opts out).

    Its op is unsupported by the partitioner and would split the graph into one partition per layer.
    """
    if os.environ.get("OV_DISABLE_SGL_KERNEL", "1") == "0":
        logger.info("[OV plugin] SGL-kernel disable OFF (OV_DISABLE_SGL_KERNEL=0)")
        yield
        return
    try:
        from vllm.model_executor.layers import utils as _vllm_utils
        saved = _vllm_utils.check_cpu_sgl_kernel
    except Exception as _e:
        logger.debug("[OV plugin] disable-SGL patch skipped: %s", _e)
        yield
        return
    _vllm_utils.check_cpu_sgl_kernel = lambda *a, **kw: False
    logger.debug("[OV plugin] check_cpu_sgl_kernel forced to False for this model load")
    try:
        yield
    finally:
        _vllm_utils.check_cpu_sgl_kernel = saved


# KV-cache GiB for OV runs with no size set; vLLM's default fills node memory and OOMs on shared nodes.
_OV_DEFAULT_KVCACHE_GIB = 4


def _patch_kv_cache_default() -> None:
    """Default kv_cache_memory_bytes for OV runs, where vLLM applies VLLM_CPU_KVCACHE_SPACE."""
    try:
        from vllm.platforms.cpu import CpuPlatform
    except Exception as _e:
        logger.debug("[OV plugin] KV-cache default skipped: %s", _e)
        return
    if getattr(CpuPlatform, "_ov_plugin_kv_default_patched", False):
        return
    _orig = CpuPlatform.check_and_update_config.__func__

    def _patched(cls: Any, vllm_config: Any) -> None:
        _orig(cls, vllm_config)
        if _PATCH_ERRORS and _ov_requested(vllm_config):
            raise RuntimeError(
                "OpenVINO vLLM backend: this vLLM version is not supported, the plugin could not hook "
                f"{'; '.join(_PATCH_ERRORS)}")
        cache_config = getattr(vllm_config, "cache_config", None)
        if (cache_config is None or cache_config.kv_cache_memory_bytes is not None
                or not _ov_requested(vllm_config)):
            return
        if _on_ov_gpu(vllm_config):
            return  # sized from device memory, see _patch_device_kv_cache
        cache_config.kv_cache_memory_bytes = _OV_DEFAULT_KVCACHE_GIB << 30
        logger.info(
            "[OV plugin] KV cache size defaults to %d GiB for the OpenVINO backend; "
            "set VLLM_CPU_KVCACHE_SPACE or kv_cache_memory_bytes to change it",
            _OV_DEFAULT_KVCACHE_GIB)

    CpuPlatform.check_and_update_config = classmethod(_patched)
    CpuPlatform._ov_plugin_kv_default_patched = True


def _patch_omp_wait_policy() -> None:
    """Spawn OV workers with OMP_WAIT_POLICY=PASSIVE unless the user set it.

    Spinning libgomp threads steal the cores OV's TBB workers are pinned to. Set at spawn, since libgomp reads it at
    load, and scoped like vLLM's own OMP variables, so other engines keep the spin.
    """
    try:
        from vllm.utils.ompmultiprocessing import OMPProcessManager
    except Exception as _e:
        logger.debug("[OV plugin] OMP wait-policy patch skipped: %s", _e)
        return
    if getattr(OMPProcessManager, "_ov_plugin_omp_patched", False):
        return
    _orig_init = OMPProcessManager.__init__
    _orig_configure = OMPProcessManager.configure_omp_envs

    def _patched_init(self: Any, config: Any) -> None:
        _orig_init(self, config)
        self._ov_requested = _ov_requested(config)

    @contextlib.contextmanager
    def _patched_configure(self: Any, rank: int, local_rank: int) -> Iterator[None]:
        with _orig_configure(self, rank, local_rank):
            if not getattr(self, "_ov_requested", False) or "OMP_WAIT_POLICY" in os.environ:
                yield
                return
            os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
            try:
                yield
            finally:
                os.environ.pop("OMP_WAIT_POLICY", None)

    OMPProcessManager.__init__ = _patched_init
    OMPProcessManager.configure_omp_envs = _patched_configure
    OMPProcessManager._ov_plugin_omp_patched = True


def _warn_if_spinning_single_process() -> None:
    """Warn when an in-process engine runs without OMP_WAIT_POLICY.

    No worker is spawned, so _patch_omp_wait_policy never applies; the script must set it before importing torch.
    """
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1") == "0" and "OMP_WAIT_POLICY" not in os.environ:
        logger.warning(
            "[OV plugin] VLLM_ENABLE_V1_MULTIPROCESSING=0 without OMP_WAIT_POLICY: torch's OpenMP "
            "threads will spin on the cores OV needs; set OMP_WAIT_POLICY=PASSIVE before importing torch")


def _patch_lazy_kv_cache() -> None:
    """Allocate the KV pool with torch.empty (OV_LAZY_KVCACHE=1): PA writes each block before reading it."""
    if os.environ.get("OV_LAZY_KVCACHE", "0") == "0":
        return
    try:
        import torch
        import vllm.v1.worker.gpu.model_runner as _mr
    except Exception as _e:
        logger.debug("[OV plugin] lazy KV patch skipped: %s", _e)
        return

    if getattr(_mr, "_ov_plugin_lazy_kv_patched", False):
        return

    _orig_init = _mr.init_kv_cache

    def _patched_init(*args: Any, **kwargs: Any) -> Any:
        # vllm_config is init_kv_cache's fifth positional argument.
        vllm_config = kwargs.get("vllm_config", args[4] if len(args) > 4 else None)
        if _ov_requested(vllm_config) and kwargs.get("allocate") is None:
            kwargs["allocate"] = lambda nbytes: (torch.empty if nbytes >= _LAZY_KV_MIN_BYTES else torch.zeros)(
                nbytes, dtype=torch.int8)
        return _orig_init(*args, **kwargs)

    _mr.init_kv_cache = _patched_init
    _mr._ov_plugin_lazy_kv_patched = True
    logger.info("[OV plugin] KV cache pool allocated lazily (OV_LAZY_KVCACHE=1)")


# Storage addresses of the torch tensors OV compiles baked in, and of those released since.
_baked_storages: set[int] = set()
_released_storages: set[int] = set()
_MADV_DONTNEED = 4


def _host_storages(gm: Any, args: Sequence[Any]) -> set[int]:
    """Storage addresses of the host tensors an FX graph holds or is called with."""
    import torch
    tensors = list(gm.parameters()) + list(gm.buffers())
    for node in gm.graph.nodes:
        if node.op == "get_attr":
            obj = gm
            for part in str(node.target).split("."):
                obj = getattr(obj, part, None)
            tensors.append(obj)
    tensors += list(args)
    return {t.untyped_storage().data_ptr() for t in tensors
            if isinstance(t, torch.Tensor) and t.device.type == "cpu" and not t.is_meta}


def _patch_openvino_compile() -> None:
    """Track the weights each OV compile bakes in, and refuse a compile that needs released ones.

    Released weights read as zeros: a compile reading them would bake zeros in and serve wrong tokens silently.
    Re-traces that hit the structural cache never compile, so they are unaffected.
    """
    from openvino.frontend.pytorch.torchdynamo import execute
    if getattr(execute, "_ov_plugin_compile_patched", False):
        return
    _orig_compile = execute.openvino_compile

    def _patched_compile(gm: Any, *args: Any, **kwargs: Any) -> Any:
        storages = _host_storages(gm, args)
        if storages & _released_storages:
            raise RuntimeError(
                "OpenVINO vLLM backend: a new OV compile needs torch weights that were released after the GPU "
                "compile; set OV_RELEASE_TORCH_WEIGHTS=0 to keep them")
        compiled = _orig_compile(gm, *args, **kwargs)
        _baked_storages.update(storages)
        return compiled

    execute.openvino_compile = _patched_compile
    execute._ov_plugin_compile_patched = True


def _release_baked_weights(model: "torch.nn.Module") -> int:
    """Return the host pages of every torch weight an OV GPU compile baked in; return the bytes released.

    The GPU model holds its own copy in device memory (on an iGPU that is host memory too), so the torch copy is dead
    weight. madvise(MADV_DONTNEED) frees the pages while every tensor keeps its object, shape and address: dynamo's
    guards still hold, and the structural cache, which keys large constants by address, still matches a re-trace.
    Constants it keys by content (up to _KEY_CONTENT_NUMEL elements) stay, as does lm_head's weight when torch still
    reads it (OV_LM_HEAD=0); weights torch reads eagerly were never baked in.
    """
    import ctypes
    import torch
    from openvino.frontend.pytorch.torchdynamo.execute import _KEY_CONTENT_NUMEL
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    page = os.sysconf("SC_PAGE_SIZE")
    keep = set()
    lm_head = _find_lm_head(model)
    if (lm_head is not None and not getattr(model, "_ov_lm_head_on_ov", False)
            and isinstance(getattr(lm_head, "weight", None), torch.Tensor)):
        keep.add(lm_head.weight.untyped_storage().data_ptr())
    freed = 0
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        if tensor.device.type != "cpu" or tensor.is_meta:
            continue
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if (ptr not in _baked_storages or ptr in keep or ptr in _released_storages
                or tensor.numel() <= _KEY_CONTENT_NUMEL):
            continue
        # Whole pages only: the first and last may be shared with other allocations.
        start = -(-ptr // page) * page
        end = (ptr + storage.nbytes()) // page * page
        if end > start and libc.madvise(start, end - start, _MADV_DONTNEED) == 0:
            freed += end - start
            _released_storages.add(ptr)
    return freed


def _forget_released(model: "torch.nn.Module") -> None:
    """A full reload rewrote every released tensor, so OV may read them again."""
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        _released_storages.discard(tensor.untyped_storage().data_ptr())


def _release_enabled(vllm_config: Any) -> bool:
    """On by default on the OV GPU device only: on CPU the OV model may read the torch weights in place."""
    return _on_ov_gpu(vllm_config) and os.environ.get("OV_RELEASE_TORCH_WEIGHTS", "1") != "0"


def _release_after_compile(model: "torch.nn.Module") -> None:
    freed = _release_baked_weights(model)
    logger.warning("[OV plugin] released %.2f GiB of torch weights the OV GPU model no longer reads", freed / 2**30)


def _patch_release_weights() -> None:
    """Release the baked torch weights once vLLM's warmup has compiled the serving model."""
    try:
        from vllm.v1.worker.cpu_worker import CPUWorker
    except Exception as _e:
        _PATCH_ERRORS.append(f"weight release: {_e!r}")
        return
    if getattr(CPUWorker, "_ov_plugin_release_patched", False):
        return
    _orig_warm_up = CPUWorker.compile_or_warm_up_model

    def _patched_warm_up(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = _orig_warm_up(self, *args, **kwargs)
        if _release_enabled(getattr(self, "vllm_config", None)):
            _release_after_compile(self.model_runner.get_model())
        return result

    CPUWorker.compile_or_warm_up_model = _patched_warm_up
    CPUWorker._ov_plugin_release_patched = True


# On an iGPU, device memory is host memory: cap the KV cache unless its size is set explicitly.
_OV_DEFAULT_GPU_KVCACHE_GIB = 1


def _serving_compiled_model() -> Any:
    """The compiled OV model with PagedAttention inputs, if the warmup kept one."""
    from openvino.frontend.pytorch.torchdynamo import execute
    from openvino.frontend.pytorch.torchdynamo.vllm.runtime_hooks import has_pa_inputs
    candidates = [c for c, _req in execute.structural_cache.values()] + list(execute.compiled_cache.values())
    return next((c for c in candidates if has_pa_inputs(c)), None)


def _ov_kv_block_bytes(compiled: Any) -> int:
    """Bytes one OV KV block takes across all layers, in the layout and precision the device plugin chose."""
    import numpy as np
    from openvino.frontend.pytorch.torchdynamo.vllm.compile_hooks import _is_kv_cache_port
    total = 0
    for port in compiled.inputs:
        if _is_kv_cache_port(port):
            block_dims = [d.get_length() for d in list(port.get_partial_shape())[1:]]
            total += int(np.prod(block_dims)) * port.get_element_type().size
    return total


def _gpu_kv_budget(vllm_config: Any) -> int:
    """KV-cache bytes on the OV GPU device: kv_cache_memory_bytes, else free device memory capped for an iGPU."""
    cache_config = vllm_config.cache_config
    if cache_config.kv_cache_memory_bytes is not None:
        return int(cache_config.kv_cache_memory_bytes)
    from openvino.frontend.pytorch.torchdynamo.compile import get_core
    core, device = get_core(), _ov_device(vllm_config)
    total = core.get_property(device, "GPU_DEVICE_TOTAL_MEM_SIZE")
    used = sum(core.get_property(device, "GPU_MEMORY_STATISTICS").values())
    budget = int(total * cache_config.gpu_memory_utilization) - used
    if str(core.get_property(device, "DEVICE_TYPE")).endswith("INTEGRATED"):
        import psutil
        budget = min(budget, int(psutil.virtual_memory().available * cache_config.gpu_memory_utilization))
    return max(min(budget, _OV_DEFAULT_GPU_KVCACHE_GIB << 30), 0)


def _patch_device_kv_cache() -> None:
    """On an OV GPU device, OV owns the KV cache in device memory (side_channel._device_kv_tensors).

    vLLM still manages the blocks (tables, prefix caching, scheduling); its own pool becomes a shape-only placeholder
    on the meta device, and the block count comes from device memory instead of host RSS.
    """
    try:
        import torch
        import vllm.v1.worker.gpu.model_runner as _mr
        from vllm.v1.worker.cpu_worker import CPUWorker
    except Exception as _e:
        _PATCH_ERRORS.append(f"device KV cache: {_e!r}")
        return
    if getattr(_mr, "_ov_plugin_device_kv_patched", False):
        return

    _orig_init = _mr.init_kv_cache

    def _patched_init(*args: Any, **kwargs: Any) -> Any:
        # kv_cache_config and vllm_config are init_kv_cache's second and fifth positional arguments.
        kv_cache_config = kwargs.get("kv_cache_config", args[1] if len(args) > 1 else None)
        vllm_config = kwargs.get("vllm_config", args[4] if len(args) > 4 else None)
        if _on_ov_gpu(vllm_config):
            from vllm.v1.kv_cache_interface import MambaSpec
            if any(isinstance(g.kv_cache_spec, MambaSpec) for g in kv_cache_config.kv_cache_groups):
                # Their state shares vLLM's one host pool with the attention layers; Qwen3.5-0.8B grew past 10 GiB
                # of host memory and hit the system OOM killer (GPU memory is outside the process's cgroup).
                raise NotImplementedError("OpenVINO vLLM backend: models with Gated DeltaNet / Mamba layers are not "
                                          "supported on GPU yet; use the CPU device")
            kwargs["allocate"] = lambda nbytes: torch.empty(nbytes, dtype=torch.int8, device="meta")
        return _orig_init(*args, **kwargs)

    _orig_available = CPUWorker.determine_available_memory

    def _patched_available(self: Any) -> int:
        vllm_config = getattr(self, "vllm_config", None)
        if not _on_ov_gpu(vllm_config):
            return _orig_available(self)
        self.model_runner.warming_up_model()
        budget = _gpu_kv_budget(vllm_config)
        specs = self.model_runner.get_kv_cache_spec()
        vllm_block_bytes = sum(spec.page_size_bytes for spec in specs.values())
        # One vLLM block spans block_size / 16 GPU blocks; without a compiled model yet, assume vLLM's own page size.
        per_block = vllm_block_bytes
        try:
            if (compiled := _serving_compiled_model()) is not None:
                from openvino.frontend.pytorch.torchdynamo.vllm.side_channel import _GPU_PA_BLOCK_SIZE
                per_block = _ov_kv_block_bytes(compiled) * (vllm_config.cache_config.block_size // _GPU_PA_BLOCK_SIZE)
        except Exception as _e:
            logger.debug("[OV plugin] OV KV block size unreadable, using vLLM's: %s", _e)
        num_blocks = budget // max(per_block, 1)
        logger.warning("[OV plugin] KV cache on %s: %d blocks of %d tokens, %.2f GiB of device memory",
                       _ov_device(vllm_config), num_blocks, vllm_config.cache_config.block_size,
                       num_blocks * per_block / 2**30)
        # vLLM derives the block count from its own page size: report what yields num_blocks.
        return num_blocks * vllm_block_bytes

    _mr.init_kv_cache = _patched_init
    CPUWorker.determine_available_memory = _patched_available
    _mr._ov_plugin_device_kv_patched = True


def _register_quantization() -> None:
    """Register the NNCF quantization method and loader; unconditional, as vLLM reads them before load_model."""
    try:
        from openvino.frontend.pytorch.torchdynamo.vllm import quantization as _q
        _q.register()
    except Exception as _e:
        logger.debug("[OV plugin] quantization registration skipped: %s", _e)
    try:
        from openvino.frontend.pytorch.torchdynamo.vllm import model_loader as _ml
        _ml.register()
    except Exception as _e:
        logger.debug("[OV plugin] model loader registration skipped: %s", _e)


def register() -> None:
    """Entry point for `vllm.general_plugins`; runs in every process, so nothing here may affect non-OV runs."""
    _apply_default_env()
    _register_quantization()
    _patch_kv_cache_default()
    _patch_omp_wait_policy()
    _patch_cpu_model_runner()
    _patch_gc_freeze()
    _patch_gdn_warmup_reset()
    _patch_reload_weights()
    _patch_worker_update_weights()
    _patch_lazy_kv_cache()
    _patch_device_kv_cache()
    _patch_release_weights()
