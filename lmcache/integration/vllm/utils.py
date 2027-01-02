# SPDX-License-Identifier: Apache-2.0
# Standard
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Tuple
import functools
import hashlib

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.lora.request import LoRARequest
    from vllm.multimodal.inputs import PlaceholderRange
    from vllm.v1.request import Request

# Third Party
import torch

# First Party
from lmcache import torch_device_type
from lmcache.v1.common.kv_format.types import KVLayoutName
from lmcache.v1.common.logging import init_logger

# Kept for LMCache_inprocess and LMCache-Ascend, which import it from this module.
from lmcache.v1.common.utils import get_size_bytes as get_size_bytes

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.common.utils import LayoutHints

logger = init_logger(__name__)
ENGINE_NAME = "vllm-instance"


def is_false(value: str) -> bool:
    """Check if the given string value is equivalent to 'false'."""
    return value.lower() in ("false", "0", "no", "n", "off")


# Request-configuration key that asks the server to pin a store's admitted
# keys until a lookup on the same server takes its own read lock.
PIN_PREFILL_WRITES_CONFIG_KEY = "lmcache.pin_prefill_writes"


def parse_pin_prefill_writes_extra_config(value: Any) -> bool:
    """Validate the ``lmcache.mp.pin_prefill_writes`` extra-config value.

    Args:
        value: Value read from the connector extra config, or the False default.

    Returns:
        The boolean switch value.

    Raises:
        ValueError: If ``value`` is not a boolean.
    """
    if not isinstance(value, bool):
        raise ValueError("lmcache.mp.pin_prefill_writes must be a boolean")
    return value


def apply_pin_prefill_writes_config(
    request_configs: dict[str, Any] | None, *, request_id: str | None = None
) -> dict[str, Any]:
    """Return request configs with the prefill-pin marker set to true.

    ``lmcache.mp.pin_prefill_writes`` describes the role of the serving
    endpoint, so its enabled value wins over a caller-supplied value for the
    same request-configuration key. A conflicting caller value is logged and
    overridden. The caller decides when to call this helper; when the extra
    config is disabled the request configuration is left untouched.

    Args:
        request_configs: The request's existing ``lmcache.*`` configs.
        request_id: Request identifier used only for the conflict warning.

    Returns:
        A new dict containing the existing entries plus the pin marker.
    """
    configs = dict(request_configs or {})
    configured = configs.get(PIN_PREFILL_WRITES_CONFIG_KEY)
    if configured is not None and configured is not True:
        logger.warning(
            "Request %s sets %s=%r, overriding it with True",
            request_id,
            PIN_PREFILL_WRITES_CONFIG_KEY,
            configured,
        )
    configs[PIN_PREFILL_WRITES_CONFIG_KEY] = True
    return configs


def vllm_layout_hints(vllm_config: "VllmConfig | None" = None) -> "LayoutHints":
    """Build layout_hints dict by querying vLLM at runtime."""
    hints: dict[str, str] = {}
    kv_layout = try_get_vllm_kv_cache_layout(vllm_config)
    if kv_layout is None and torch_device_type == "cpu":
        kv_layout = "HND"
    if kv_layout is not None:
        hints["kv_layout"] = kv_layout
    return hints  # type: ignore[return-value]


def translate_vllm_kv_cache_layout(kv_cache_layout: str) -> KVLayoutName:
    """Map a vLLM ``KVCacheLayout`` member name to LMCache's name
    (``LBNHC`` -> ``NHD``, ``LBHNC`` -> ``HND``).

    Raises:
        NotImplementedError: for layouts LMCache cannot transfer.
    """
    names = {
        "NHD": "NHD",
        "HND": "HND",
        "LBNHC": "NHD",
        "LBHNC": "HND",
        "BLHNC": "BLHNC",
        "BLNHC": "BLNHC",
    }
    translated = names.get(kv_cache_layout)
    if translated is not None:
        return translated  # type: ignore[return-value]
    # TODO: support heads-outermost layouts; the transfer kernels address
    # one contiguous run per (layer, block), which these fragment per head.
    raise NotImplementedError(
        f"LMCache does not support the {kv_cache_layout!r} KV cache "
        "layout: per-block content is fragmented per head. If it was "
        "selected via VLLM_KV_CACHE_LAYOUT, unset it or choose LBNHC, "
        "LBHNC, BLHNC, or BLNHC."
    )


def try_get_vllm_kv_cache_layout(
    vllm_config: "VllmConfig | None" = None,
) -> KVLayoutName | None:
    """Return vLLM's resolved KV cache layout as LMCache's name.

    Returns ``None`` when vLLM is unavailable (i.e. the MP server).
    Legacy CPU, Neuron, and MLU backends use physical HND caches even when
    vLLM's generic backend query reports NHD. Resolved layouts take precedence.

    Raises:
        ValueError: from vLLM, if the layout has not been resolved yet;
            hints must be built at KV-cache registration time.
    """
    try:
        if vllm_config is None:
            # Third Party
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        cache_config = vllm_config.cache_config
    except Exception:
        logger.error(
            "vLLM is not available but tried to query kv cache "
            "layout information, cannot get KV cache layout"
        )
        return None

    # vllm#51718 and later: vLLM owns alias resolution, unknown-name
    # validation, and the not-yet-resolved error.
    if hasattr(cache_config, "get_resolved_kv_cache_layout"):
        return translate_vllm_kv_cache_layout(
            cache_config.get_resolved_kv_cache_layout().name
        )

    try:
        # Third Party
        from vllm.v1.attention.backends.utils import (  # type: ignore[import-untyped]
            get_kv_cache_layout,
        )
    except Exception:
        logger.error("Could not query the KV cache layout from this vLLM version")
        return None

    kv_layout = translate_vllm_kv_cache_layout(get_kv_cache_layout())
    # Legacy vLLM could report NHD on CPU even though the CPU attention backend
    # physically allocated [B, H, N, C] (HND). Post-vllm#51718 layouts are
    # returned from CacheConfig above, so normalize only this legacy fallback.
    # vllm-neuron and vllm-mlu likewise allocate [2, NB, NH, BS, HS].
    if torch_device_type in ("cpu", "neuron", "mlu") and kv_layout in ("NHD", "HND"):
        return "HND"
    return kv_layout


def extract_request_configs_from_sampling_params(
    sampling_params: object,
) -> dict[str, Any] | None:
    """Extract LMCache request configs from a vLLM sampling-params object.

    Forward ``lmcache.*`` entries from ``extra_args["kv_transfer_params"]``,
    excluding the connector-owned ``lmcache.hint.*`` namespace.

    Args:
        sampling_params: A vLLM sampling-params object.

    Returns:
        A new dict of request configs, or None if no entries qualify.
    """
    extra_args = getattr(sampling_params, "extra_args", None)
    if not isinstance(extra_args, Mapping):
        return None
    kv_transfer_params = extra_args.get("kv_transfer_params")
    if not isinstance(kv_transfer_params, Mapping):
        return None

    request_configs = {
        key: value
        for key, value in kv_transfer_params.items()
        if isinstance(key, str)
        and key.startswith("lmcache.")
        and not key.startswith("lmcache.hint.")
    }
    return request_configs or None


def extract_request_configs_from_request(
    request: "Request",
) -> dict[str, Any] | None:
    """Extract LMCache request configs from a vLLM request object."""
    return extract_request_configs_from_sampling_params(
        getattr(request, "sampling_params", None)
    )


# Request config that carries the vLLM LoRA adapter into the cache keys
LORA_TAG_KEY = "lmcache.tag.lora"


def lora_cache_tag(lora_request: "LoRARequest") -> str:
    """Return the cache key tag value for a vLLM LoRA adapter.

    The tag is a 128-bit BLAKE2b digest of the adapter name, path and, when
    set, ``lora_version``. This follows vLLM's prefix cache: the path
    (vllm-project/vllm#59335) makes a name re-pointed at different weights
    miss instead of hitting stale KV, and the version (vllm-project/vllm#77789)
    does the same for new weights loaded under the same name and path, for
    example with ``load_inplace`` or in-memory adapters in RL. Without a
    version, the digest covers the name and path only. A short hex digest also
    keeps adapter names out of key strings and keeps tagged storage file names
    short.

    Args:
        lora_request: The adapter the request runs with.

    Returns:
        A 32-character lowercase hex digest.
    """
    payload = f"{lora_request.lora_name}\0{lora_request.lora_path}"
    # Older vLLM releases have no lora_version.
    lora_version = getattr(lora_request, "lora_version", None)
    if lora_version is not None:
        payload += f"\0{lora_version}"
    return hashlib.blake2b(payload.encode(), digest_size=16).hexdigest()


def apply_lora_tag(
    request_configs: dict[str, Any] | None,
    lora_request: "LoRARequest | None",
) -> dict[str, Any] | None:
    """Make a request's LoRA adapter part of its cache keys.

    ``lmcache.tag.*`` request configs are part of the cache key, so the base
    model and each adapter get separate keys for the same tokens. The
    connector owns ``lmcache.tag.lora``: a value sent by the client in
    ``kv_transfer_params`` is dropped, so a request can only read and write
    the cache of the adapter it actually runs with.

    Args:
        request_configs: Configs from
            ``extract_request_configs_from_sampling_params``.
        lora_request: The request's adapter, or None for the base model.

    Returns:
        A new dict with the client configs except ``lmcache.tag.lora``, plus
        ``lmcache.tag.lora`` for an adapter request; None when no config is
        left.
    """
    configs = {
        key: value
        for key, value in (request_configs or {}).items()
        if key != LORA_TAG_KEY
    }
    if lora_request is not None:
        configs[LORA_TAG_KEY] = lora_cache_tag(lora_request)
    return configs or None


# Number of bits kept per substituted placeholder token. 31 bits keeps the
# values positive in a signed int32, the narrowest integer type token IDs may
# pass through on any downstream serialization path.
_MM_TOKEN_VALUE_BITS = 31
_MM_TOKEN_VALUE_MASK = (1 << _MM_TOKEN_VALUE_BITS) - 1
# SHA-256 digests are 32 bytes; each substituted value consumes 4 bytes.
_MM_VALUES_PER_DIGEST = 8


@functools.lru_cache(maxsize=256)
def mm_hash_to_token_values(identifier: str, length: int) -> Tuple[int, ...]:
    """
    Derive a deterministic sequence of pseudo-token values from a full
    multimodal identifier.

    The returned values replace the placeholder token IDs of one multimodal
    item before token-based chunk hashing, so that the chunk hashes carry the
    item's full content identity. Every position gets a distinct value derived
    from ``(identifier, position)``, which means:

    - Two different items produce entirely different sequences (collision
      probability per overlapping token is 2^-31, and any chunk overlapping
      k placeholder tokens carries 31*k bits of item identity).
    - The value at a given offset within the item is stable regardless of how
      the surrounding tokens are chunked, preserving prefix-hash stability.
    - Prefixes are consistent: ``mm_hash_to_token_values(x, m)`` is a prefix
      of ``mm_hash_to_token_values(x, n)`` for ``m <= n``.

    Args:
        identifier: The multimodal identifier (vLLM ``mm_hash``). Treated as
            an opaque string; both content hashes and request-scoped
            identifiers (e.g. ``chatcmpl-...-image-0``) are accepted.
        length: The number of values to derive (the placeholder span length).
            Must be non-negative.

    Returns:
        A tuple of ``length`` integers, each in ``[0, 2**31)``.

    Raises:
        ValueError: If ``length`` is negative.
    """
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    # Be defensive: vLLM may pass non-string identifiers.
    seed = hashlib.sha256(str(identifier).encode("utf-8")).digest()
    values: list[int] = []
    for counter in range((length + _MM_VALUES_PER_DIGEST - 1) // _MM_VALUES_PER_DIGEST):
        block = hashlib.sha256(seed + counter.to_bytes(8, byteorder="big")).digest()
        for i in range(0, len(block), 4):
            values.append(
                int.from_bytes(block[i : i + 4], byteorder="big") & _MM_TOKEN_VALUE_MASK
            )
    return tuple(values[:length])


def apply_mm_hashes_to_token_ids(
    token_ids: torch.Tensor,
    mm_hashes: list[str],
    mm_positions: list["PlaceholderRange"],
) -> torch.Tensor:
    """
    Overwrite multimodal placeholder spans of ``token_ids`` in-place with
    values derived from the corresponding full multimodal identifiers.

    vLLM emits identical placeholder token IDs for every multimodal item, so
    without this substitution two different images would produce identical
    chunk hashes (and thus silently share KV cache entries). Each placeholder
    span is filled with the per-position sequence from
    :func:`mm_hash_to_token_values`, which carries the full identifier
    entropy into every chunk that overlaps the span.

    Args:
        token_ids: 1-D tensor of token IDs to modify in-place. Must be the
            full prompt or a prefix of it, because ``mm_positions`` offsets
            are absolute: a suffix or a mid-slice would overwrite unrelated
            positions and leave the placeholder spans untouched, silently
            restoring the cross-image collision this substitution exists to
            prevent. A prefix is fine; spans are truncated to its length.
        mm_hashes: Multimodal identifiers, parallel to ``mm_positions``.
        mm_positions: Placeholder ranges (``offset``/``length``) within the
            full prompt, parallel to ``mm_hashes``.

    Returns:
        The same ``token_ids`` tensor, modified in-place.
    """
    n = token_ids.size(0)
    for hash_str, placeholder in zip(mm_hashes, mm_positions, strict=False):
        start, length = placeholder.offset, placeholder.length
        if start >= n:
            continue
        end = min(start + length, n)
        values = mm_hash_to_token_values(hash_str, end - start)
        token_ids[start:end] = torch.tensor(values, dtype=token_ids.dtype)
    return token_ids


# Rows digested together; vLLM hashes prompt embeds per 16-token block too.
_EMBEDS_GROUP_ROWS = 16


def apply_prompt_embeds_to_token_ids(
    token_ids: torch.Tensor,
    prompt_embeds: torch.Tensor,
    prompt_is_token_ids: list[bool] | None,
) -> torch.Tensor:
    """
    Overwrite the positions of ``token_ids`` fed by ``prompt_embeds`` in-place
    with values derived from the embeddings.

    vLLM puts token ID 0 at every such position, so without this two prompts
    with different embeddings would hash to the same chunks and share KV.
    Rows are digested in groups of 16 positions, with the dtype, and each
    digest is spread over its group with :func:`mm_hash_to_token_values`.
    One changed row changes every substituted value in its group, and
    prompts sharing an embeddings prefix keep the same values for the
    groups they share. In mixed mode a group holding any embeddings
    position is substituted whole, its real token IDs digested with the
    rows, so a lone embedding still gets the full digest rather than one
    31-bit value. Groups of real token IDs only are left alone.

    Args:
        token_ids: 1-D tensor of prompt token IDs to modify in-place, one per
            row of ``prompt_embeds``.
        prompt_embeds: The request's prompt embeddings,
            ``[num_prompt_tokens, hidden_size]``.
        prompt_is_token_ids: vLLM's mixed-mode mask, ``True`` where the
            position holds a real token ID. ``None`` when every position
            comes from ``prompt_embeds``.

    Returns:
        The same ``token_ids`` tensor, modified in-place.
    """
    rows = prompt_embeds.cpu().contiguous().view(torch.uint8).numpy()
    dtype_tag = str(prompt_embeds.dtype).encode()
    values = token_ids.tolist()
    for start in range(0, len(rows), _EMBEDS_GROUP_ROWS):
        end = min(start + _EMBEDS_GROUP_ROWS, len(rows))
        is_token = (
            [False] * (end - start)
            if prompt_is_token_ids is None
            else prompt_is_token_ids[start:end]
        )
        if all(is_token):
            continue
        digest = hashlib.sha256(dtype_tag + bytes(is_token))
        for i in range(start, end):
            if is_token[i - start]:
                digest.update(values[i].to_bytes(8, byteorder="big"))
            else:
                digest.update(rows[i])
        values[start:end] = mm_hash_to_token_values(digest.hexdigest(), end - start)
    token_ids.copy_(torch.tensor(values, dtype=token_ids.dtype))
    return token_ids


def mla_enabled(model_config: "ModelConfig") -> bool:
    return (
        hasattr(model_config, "use_mla")
        and isinstance(model_config.use_mla, bool)
        and model_config.use_mla
    )


def extract_mm_features(
    request: "Request", modify: bool = False
) -> Tuple[list[str], list["PlaceholderRange"]]:
    """
    Normalize multimodal information from a Request into parallel lists.

    This helper reads either:
      1) `request.mm_features` (objects each exposing `.identifier` and
      `.mm_position`), or
      2) legacy fields `request.mm_hashes` and `request.mm_positions`.

    It returns two equally sized lists: the multimodal hash identifiers and their
    corresponding positions. If the request contains no multimodal info, it returns
    `([], [])`.

    Args:
        request (Request): The source object.
        modify (bool):
            Controls copy semantics for the legacy-path return values.
            - If True and legacy fields are used, shallow-copies are returned so
              the caller can mutate the lists without affecting `request`.
            - If False, the original legacy sequences are returned as-is
              (zero-copy); treat them as read-only.

    Returns:
        Tuple[list[str], list[PlaceholderRange]]: (`mm_hashes`, `mm_positions`).
        May be `([], [])` when no multimodal data is present.
    """
    if getattr(request, "mm_features", None):
        mm_hashes, mm_positions = zip(
            *((f.identifier, f.mm_position) for f in request.mm_features), strict=False
        )
        return (list(mm_hashes), list(mm_positions))
    elif getattr(request, "mm_hashes", None):
        if modify:
            return (request.mm_hashes.copy(), request.mm_positions.copy())
        else:
            return (request.mm_hashes, request.mm_positions)
    else:
        return ([], [])


def calculate_draft_layers(vllm_config: "VllmConfig") -> int:
    """Calculate the number of draft layers for speculative decoding."""
    assert vllm_config is not None, "vllm_config required for vLLM mode"

    num_draft_layers = 0
    model_config = vllm_config.model_config

    if vllm_config.speculative_config is not None:
        logger.info(
            "vllm_config.speculative_config: %s", vllm_config.speculative_config
        )
        if vllm_config.speculative_config.method == "deepseek_mtp":
            num_draft_layers = getattr(
                model_config.hf_config, "num_nextn_predict_layers", 0
            )
        elif vllm_config.speculative_config.use_eagle():
            try:
                draft_model_config = vllm_config.speculative_config.draft_model_config
                num_draft_layers = draft_model_config.get_num_layers(
                    vllm_config.parallel_config
                )
                logger.info("EAGLE detected %d extra layer(s)", num_draft_layers)
            except Exception:
                logger.info(
                    "EAGLE detected, but failed to get the number of extra layers, "
                    "falling back to 1"
                )
                num_draft_layers = 1
    return num_draft_layers


def is_dp_rank0(vllm_config: "VllmConfig") -> bool:
    return vllm_config.parallel_config.data_parallel_rank_local == 0
