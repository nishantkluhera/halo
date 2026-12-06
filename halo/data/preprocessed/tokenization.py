"""Offline tokenization of a corpus: text and VLM rows to input_ids, attention_mask and baked labels."""

import contextlib
import functools
import gc
import logging
import multiprocessing as mp
import os
import shutil
import tempfile
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset, Features
from jinja2 import TemplateError
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from transformers import AutoConfig, PreTrainedTokenizer

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS, reject_unsupported_media_parts, resolve_json_value
from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    TRL_PACKERS,
    coordinated_filter,
    coordinated_map,
    resolve_map_num_proc,
)
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_row_processor, text_render_kwargs
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import (
    VLM_GRID_COLUMNS,
    VLM_OUTPUT_FEATURES,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_backend import (
    GigatokenTokenizerProxy,
    install_processor_backend,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_setup import (
    record_special_token_id,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
)

logger = logging.getLogger(__name__)

# Per-row data failures, dropped with a warning. Image errors are named rather than ``OSError``, so a full disk aborts.
_VLM_ROW_DATA_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FileNotFoundError,
    UnidentifiedImageError,
    DecompressionBombError,
    TemplateError,
)

# Rows the fully-masked-labels refusal probes at each end of a baked split.
_LABEL_PROBE_ROWS = 64

# Rows encoded per Rust Rayon batch on the fast raw-text path.
_TEXT_ENCODE_CHUNK_ROWS = 4096


def _completion_only_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    extra_ignore_token_ids: tuple[int, ...] = (),
    span_policy: dict[str, bool] = PADDED_SPAN_POLICY,
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """By the span rule every runtime collator labels through, so a baked row masks exactly like an untouched one;
    ``span_policy`` is that collator's, ``extra_ignore_token_ids`` (image tokens) are masked on top."""
    ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    batch = {"input_ids": ids, "labels": ids.clone()}
    batch = mask_batch_to_completion_spans(
        batch,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=assistant_template,
        tokenizer=tokenizer,
        span_policy=span_policy,
        extra_ignore_token_ids=extra_ignore_token_ids,
        span_bounds=span_bounds,
    )
    return batch["labels"][0].tolist()


def resolve_label_eos_token_ids(config: PreprocessingConfig, tokenizer: PreTrainedTokenizer) -> frozenset[int]:
    """The bake's turn terminators, which close a row's last assistant turn and end a completion span: what
    :func:`~halo.data.turn_markers.resolve_eos_token_ids` reads off the checkpoint's model and generation configs, as
    a run reads them off its model once it has recorded an ``eos_token`` override on both. An unreadable model config
    raises: GLM-4's turn terminators are listed only there."""
    hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    generation_config = find_generation_config(config.model_name_or_path)
    if config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)
    return resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _drop_rejected_rows(
    tokenized: Dataset,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> Dataset:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    original_len = len(tokenized)
    tokenized = coordinated_filter(
        tokenized,
        is_valid_example,
        desc=f"filtering {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    filtered_len = len(tokenized)

    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during {stage} "
            f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
            f"Inspect one raw example against the config."
        )

    report_rejected_rows(original_len, filtered_len, context)
    return tokenized


def _reject_fully_masked_labels(tokenized: Dataset, split_name: str) -> None:
    """A mistyped assistant template masks everything without tripping the ``input_ids`` filters. Head and tail are
    probed, since an ordered dataset may open with legitimately masked rows."""
    total = len(tokenized)
    if total == 0 or "labels" not in tokenized.column_names:
        return
    indices = list(range(min(total, _LABEL_PROBE_ROWS)))
    if total > _LABEL_PROBE_ROWS:
        indices += list(range(max(total - _LABEL_PROBE_ROWS, _LABEL_PROBE_ROWS), total))
    probe = tokenized.select(indices)
    if all(all(v == LABEL_IGNORE_INDEX for v in row) for row in probe["labels"]):
        raise ValueError(
            f"Every probed label in '{split_name}' ({len(probe)} rows from head and tail) is "
            f"the ignore index ({LABEL_IGNORE_INDEX}): the assistant_message_template never "
            f"matched a rendered assistant turn, so this dataset would train ZERO tokens. "
            f"Check the template against the tokenizer's chat template before re-preprocessing."
        )


def _row_processor(
    config: PreprocessingConfig, tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int] | None
) -> Callable:
    """A packed raw-text artifact leaves the overflow to the strategy."""
    if config.mode == "text":
        return build_text_row_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
    return build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        add_generation_prompt=False,
        eos_token_ids=eos_token_ids,
        **text_render_kwargs(config),
    )


def _bake_labels(
    tokenized: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    eos_token_ids: frozenset[int] | None,
) -> Dataset:
    """Baked for good (the artifact's collators only pad): completion-only under the span policy of the collator that
    would have masked them, else none. Stored at ``input_ids``' integer width, which inference would widen."""
    if not config.train_on_completions_only:
        return tokenized
    marker = config.assistant_message_template
    response_token_ids = tokenize_response_template(marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker, eos_token_ids)
    span_policy = PACKED_SPAN_POLICY if config.pack_sequences else PADDED_SPAN_POLICY
    return coordinated_map(
        tokenized,
        lambda x: {
            "labels": _completion_only_labels(
                x["input_ids"],
                tokenizer,
                marker,
                response_token_ids,
                eos_token_ids=eos_token_ids,
                span_bounds=span_bounds,
                span_policy=span_policy,
            )
        },
        desc=f"masking completions in {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        features=Features({**tokenized.features, "labels": tokenized.features["input_ids"]}),
        # Two artifacts of one corpus can differ by the span policy alone.
        cache_key_extras={
            "completion_only": True,
            "assistant_template": marker,
            "eos_token_ids": sorted(eos_token_ids),
            "span_policy": span_policy,
        },
    )


def _supports_fast_text_tokenization(tokenizer: PreTrainedTokenizer, config: PreprocessingConfig) -> bool:
    """True when ``config.mode == 'text'`` can encode directly through a fast HF Rust ``backend_tokenizer``."""
    if config.mode != "text" or isinstance(tokenizer, GigatokenTokenizerProxy):
        return False
    if getattr(tokenizer, "split_special_tokens", False):
        return False
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return backend is not None and hasattr(backend, "encode_batch_fast")


def _build_ones_mask_array(input_ids: pa.ChunkedArray) -> pa.ChunkedArray:
    """All-ones ``int8`` list column matching ``input_ids`` row lengths, built in C++/NumPy without Python loops."""
    mask_chunks = []
    for chunk in input_ids.chunks:
        offsets = chunk.offsets.to_numpy(zero_copy_only=False)
        shifted = (offsets - offsets[0]).astype(np.int32, copy=False)
        total = int(shifted[-1]) if len(shifted) else 0
        ones = pa.array(np.ones(total, dtype=np.int8), type=pa.int8())
        mask_chunks.append(pa.ListArray.from_arrays(pa.array(shifted, type=pa.int32()), ones))
    return pa.chunked_array(mask_chunks, type=pa.list_(pa.int8()))


# Module-level state shared read-only across Linux COW fork workers (cleared after each pool exits).
_fork_text_column: pa.ChunkedArray | None = None
_fork_backend: Any = None
_fork_cap: int | None = None
_fork_add_eos: bool = False
_fork_eos_id: int | None = None
_fork_packer: Callable | None = None
_fork_seq_length: int = 0
_fork_parts_dir: str | None = None


def _fork_worker_init() -> None:
    """Disable cyclic GC and Rust Rayon threadpools inside each forked worker so every worker owns 1 core cleanly."""
    gc.disable()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _write_table_to_part(table: pa.Table, idx: int) -> str:
    path = os.path.join(_fork_parts_dir, f"part-{idx:05d}.arrow")
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    return path


def _read_part_zero_copy(path: str) -> pa.Table:
    mm = pa.memory_map(path, "r")
    try:
        table = pa.ipc.open_file(mm).read_all()
    finally:
        # On Linux, unlinking after mmap removes the directory entry immediately while keeping pages alive until GC.
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.unlink(path)
    return table


def _concat_tables_zero_copy(tables: list[pa.Table]) -> pa.Table:
    """Assemble chunked columns across tables without copying underlying buffers."""
    if len(tables) == 1:
        return tables[0]
    names = tables[0].column_names
    return pa.Table.from_arrays(
        [
            pa.chunked_array(
                [chunk for t in tables for chunk in t.column(name).chunks], type=tables[0].schema.field(name).type
            )
            for name in names
        ],
        names=names,
    )


def _fork_worker_tokenize_slice(task: tuple[int, int, int]) -> tuple[int, str | pa.Table | None, int]:
    """Encode (and optionally pack) ``_fork_text_column[start:stop]`` in a forked worker with its own Python GIL."""
    idx, start, stop = task
    raw_texts = _fork_text_column.slice(start, stop - start).to_pylist()
    valid_texts = [text for text in raw_texts if isinstance(text, str) and text]
    if not valid_texts:
        return idx, None, 0
    encodings = _fork_backend.encode_batch_fast(valid_texts, add_special_tokens=False)
    batch_ids: list[list[int]] = []
    cap = _fork_cap
    add_eos = _fork_add_eos
    eos_id = _fork_eos_id
    for enc in encodings:
        ids = enc.ids
        if cap is not None and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids.append(eos_id)
        if ids:
            batch_ids.append(ids)
    if not batch_ids:
        return idx, None, 0
    arr = pa.array(batch_ids, type=pa.list_(pa.int32()))
    table = pa.table({"input_ids": arr})
    if _fork_packer is not None:
        table = _fork_packer(table, _fork_seq_length)
    if _fork_parts_dir is not None:
        return idx, _write_table_to_part(table, idx), len(batch_ids)
    return idx, table, len(batch_ids)


def _filter_non_empty_texts(text_column: pa.ChunkedArray) -> pa.ChunkedArray:
    """Drop null and empty string rows in C++ PyArrow before batch slicing so fused tokenize+pack preserves exact
    ``_PACK_BATCH_ROWS`` boundaries even when empty rows exist."""
    if pa.types.is_string(text_column.type) or pa.types.is_large_string(text_column.type):
        mask = pc.and_(pc.is_valid(text_column), pc.greater(pc.utf8_length(text_column), 0))
        return pc.filter(text_column, mask)
    return text_column


def _lpt_ordered_tasks(text_column: pa.ChunkedArray, chunk_rows: int) -> list[tuple[int, int, int]]:
    """Build ``(chunk_idx, start, stop)`` tasks sorted by descending UTF-8 byte mass (LPT) to prevent tail stragglers."""
    n_rows = len(text_column)
    starts = list(range(0, n_rows, chunk_rows))
    tasks = [(idx, start, min(start + chunk_rows, n_rows)) for idx, start in enumerate(starts)]
    if len(tasks) <= 1 or not (pa.types.is_string(text_column.type) or pa.types.is_large_string(text_column.type)):
        return tasks
    lengths = pc.utf8_length(text_column).to_numpy(zero_copy_only=False)
    masses = np.add.reduceat(lengths, np.asarray(starts, dtype=np.int64))
    order = np.argsort(-masses, kind="stable")
    return [tasks[int(i)] for i in order]


def _run_fast_text_pipeline(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    *,
    pack: bool,
) -> Dataset:
    """In-process or COW-fork 16-GIL Rust-batched raw-text tokenization (and optional fused packing) producing compact
    ``int32`` Arrow tables, bit-identical to :func:`build_text_row_processor` + :func:`coordinated_pack`."""
    global \
        _fork_text_column, \
        _fork_backend, \
        _fork_cap, \
        _fork_add_eos, \
        _fork_eos_id, \
        _fork_packer, \
        _fork_seq_length, \
        _fork_parts_dir
    backend = tokenizer.backend_tokenizer
    saved_padding = backend.padding
    saved_truncation = backend.truncation
    eos_id = tokenizer.eos_token_id
    add_eos = config.append_eos and eos_id is not None
    truncate = not config.pack_sequences
    cap = (config.max_length - 1 if add_eos else config.max_length) if truncate else None

    original_len = len(dataset)
    tables: list[pa.Table] = []
    kept_len = 0

    if config.text_field in dataset.column_names and original_len > 0:
        if getattr(dataset, "_indices", None) is not None:
            raw_col = dataset.with_format("arrow")[config.text_field]
            raw_column = raw_col if isinstance(raw_col, pa.ChunkedArray) else pa.chunked_array([raw_col])
        else:
            raw_column = dataset.data.column(config.text_field)
        text_column = _filter_non_empty_texts(raw_column)
        chunk_rows = PACK_BATCH_ROWS if pack else _TEXT_ENCODE_CHUNK_ROWS
        tasks = _lpt_ordered_tasks(text_column, chunk_rows)
        n_chunks = len(tasks)
        workers = resolve_map_num_proc(config.num_proc)
        packer = TRL_PACKERS[config.packing_strategy] if pack else None
        use_fork = workers > 1 and n_chunks > 1 and hasattr(os, "fork")

        backend.no_padding()
        backend.no_truncation()
        parts_dir = tempfile.mkdtemp(prefix="halo-tok-parts-") if use_fork else None
        _fork_text_column = text_column
        _fork_backend = backend
        _fork_cap = cap
        _fork_add_eos = add_eos
        _fork_eos_id = eos_id
        _fork_packer = packer
        _fork_seq_length = config.max_length
        _fork_parts_dir = parts_dir
        prev_parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        ordered: list[tuple[str | pa.Table | None, int]] = [(None, 0)] * n_chunks
        try:
            if use_fork:
                # Freeze parent heap before fork() to avoid COW page faults across workers during gen-2 GC.
                gc.collect()
                gc.freeze()
                ctx = mp.get_context("fork")
                with ctx.Pool(processes=min(workers, n_chunks), initializer=_fork_worker_init) as pool:
                    for idx, payload, count in pool.imap_unordered(_fork_worker_tokenize_slice, tasks, chunksize=1):
                        ordered[idx] = (payload, count)
            else:
                for idx, payload, count in (_fork_worker_tokenize_slice(t) for t in tasks):
                    ordered[idx] = (payload, count)
        finally:
            if use_fork:
                gc.unfreeze()
            _fork_text_column = None
            _fork_backend = None
            _fork_packer = None
            _fork_parts_dir = None
            if prev_parallelism is None:
                os.environ.pop("TOKENIZERS_PARALLELISM", None)
            else:
                os.environ["TOKENIZERS_PARALLELISM"] = prev_parallelism
            if saved_padding is not None:
                backend.enable_padding(**saved_padding)
            if saved_truncation is not None:
                backend.enable_truncation(**saved_truncation)

        try:
            for payload, count in ordered:
                if payload is not None:
                    tables.append(_read_part_zero_copy(payload) if isinstance(payload, str) else payload)
                    kept_len += count
        finally:
            if parts_dir is not None:
                shutil.rmtree(parts_dir, ignore_errors=True)

    if original_len > 0 and kept_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
            f"or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )
    report_rejected_rows(
        original_len,
        kept_len,
        f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )

    if pack:
        if not tables:
            raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")
        return Dataset(_concat_tables_zero_copy(tables))

    if tables:
        input_ids = _concat_tables_zero_copy(tables).column("input_ids")
    else:
        input_ids = pa.chunked_array([], type=pa.list_(pa.int32()))
    if config.pack_sequences:
        table = pa.table({"input_ids": input_ids})
    else:
        table = pa.table({"input_ids": input_ids, "attention_mask": _build_ones_mask_array(input_ids)})
    return Dataset(table)


def supports_fused_text_pack(tokenizer: PreTrainedTokenizer, config: PreprocessingConfig) -> bool:
    """True when offline raw-text preparation can fuse tokenization and packing in one COW-fork pass."""
    return (
        config.pack_sequences
        and not config.train_on_completions_only
        and config.packing_strategy in TRL_PACKERS
        and _supports_fast_text_tokenization(tokenizer, config)
    )


def tokenize_and_pack_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Fused raw-text tokenization + packing in a single COW-fork pass over ``_PACK_BATCH_ROWS`` batches."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    logger.info(f"Tokenizing and packing {split_name} split ({len(dataset)} examples)...")
    return _run_fast_text_pipeline(dataset, tokenizer, config, split_name, pack=True)


def _tokenize_text_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
) -> Dataset:
    return _run_fast_text_pipeline(dataset, tokenizer, config, split_name, pack=False)


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids and attention_mask, plus labels under ``train_on_completions_only``; resolves unset terminators.
    Refuses ``reasoning_effort_field`` under a template that renders no level, as run setup does, since a run training
    the baked rows renders none of them."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.mode != "text" and eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)

    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")
    if _supports_fast_text_tokenization(tokenizer, config):
        tokenized = _tokenize_text_fast(dataset, tokenizer, config, split_name)
    else:
        tokenized = coordinated_map(
            dataset,
            _row_processor(config, tokenizer, eos_token_ids),
            desc=f"tokenizing {split_name}",
            num_proc=resolve_map_num_proc(config.num_proc),
            # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
            remove_columns=list(dataset.column_names),
        )
        tokenized = _drop_rejected_rows(
            tokenized,
            config,
            split_name,
            stage="tokenization",
            cause=(
                "a wrong field name (check conversation_field / text_field) or an "
                "assistant_message_template that does not match the rendered assistant turn"
            ),
            context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
    tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized


def _vision_columns(result: Any) -> dict[str, Any]:
    """Stored form: float16 ``pixel_values`` bytes with their shape, the patch grid as a list."""
    columns = {}
    if "pixel_values" in result:
        pixel_values = result["pixel_values"]
        if hasattr(pixel_values, "numpy"):
            pixel_values = pixel_values.numpy()
        columns["pixel_values"] = pixel_values.astype("float16").tobytes()
        columns["pixel_values_shape"] = list(pixel_values.shape)
    for column in VLM_GRID_COLUMNS:
        if column in result:
            grid = result[column]
            if hasattr(grid, "numpy"):
                grid = grid.numpy()
            columns[column] = grid.tolist() if hasattr(grid, "tolist") else grid
    return columns


def _vlm_labels(
    input_ids: list[int],
    attention_mask: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> list[int]:
    if config.train_on_completions_only:
        return _completion_only_labels(
            input_ids,
            tokenizer,
            config.assistant_message_template,
            response_token_ids,
            extra_ignore_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
    # The runtime builder, given the row's all-ones mask so its pad-value fallback cannot erase a real EOS at pad==eos.
    return build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tokenizer,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()


def tokenize_vlm_row(
    example: dict[str, Any],
    *,
    config: PreprocessingConfig,
    processor: Any,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> dict[str, Any]:
    """Through the runtime VLM path's own builder and renderer, so it tokenizes as an untouched run renders it, its
    last assistant turn closed against ``eos_token_ids`` alike. An empty, over-length or bad-data row becomes the
    all-None row, Arrow-safe because the map pins ``VLM_OUTPUT_FEATURES``. A media part no collator feeds raises
    instead: dropping it would leave an artifact looking whole with those rows gone."""
    reject_unsupported_media_parts(example.get(config.conversation_field), "A row of this VLM bake")
    try:
        raw_conversation = resolve_json_value(example.get(config.conversation_field))
        if not raw_conversation:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        history, images = build_vlm_history(
            raw_conversation,
            example.get(config.images_field) if config.images_field else None,
            system_prompt=config.system_prompt,
            model_supports_system_role=config.model_supports_system_role,
        )
        # No truncation: cutting expanded image placeholders desyncs text from vision.
        text = render_vlm_training_text(processor, tokenizer, history, eos_token_ids)
        result = run_vlm_processor(processor, [text], [images], padding=False, truncation=False)
        # Text-only rows may drop such extras, being derivable from input_ids alone.
        unsupported = set(result) - set(VLM_OUTPUT_FEATURES)
        if unsupported and images:
            raise NotImplementedError(
                f"Processor emitted vision keys {sorted(unsupported)} the preprocessed VLM schema "
                "cannot store — train this model family through the runtime VLM path instead."
            )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        input_ids = input_ids[0] if input_ids.dim() == 2 else input_ids
        attention_mask = attention_mask[0] if attention_mask.dim() == 2 else attention_mask
        if input_ids.shape[0] > config.max_length:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        output = {
            **dict.fromkeys(VLM_OUTPUT_FEATURES),
            **_vision_columns(result),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        }
        output["labels"] = _vlm_labels(
            output["input_ids"],
            output["attention_mask"],
            tokenizer=tokenizer,
            config=config,
            response_token_ids=response_token_ids,
            image_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
        return output
    except _VLM_ROW_DATA_ERRORS as e:
        logger.warning(f"Dropping VLM example ({type(e).__name__}: {e})")
        return dict.fromkeys(VLM_OUTPUT_FEATURES)


def tokenize_vlm_dataset(
    dataset: Dataset,
    processor: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids with expanded placeholders, attention_mask, labels, fp16 ``pixel_values`` and their patch grid;
    resolves unset terminators."""
    unrendered = [knob for knob in (*TEMPLATE_COLUMN_KNOBS, "interleaved_thinking") if getattr(config, knob)]
    if unrendered:
        raise NotImplementedError(
            f"VLM offline preprocessing does not render {unrendered} — the preprocessed tokenization would silently "
            f"diverge from the runtime render. Train these datasets through the runtime VLM path instead."
        )
    logger.info(f"Tokenizing VLM {split_name} split ({len(dataset)} examples)...")

    processor = install_processor_backend(processor, config.tokenizer_backend)
    tokenizer = resolve_tokenizer(processor)
    if eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)
    tokenize_row = functools.partial(
        tokenize_vlm_row,
        config=config,
        processor=processor,
        tokenizer=tokenizer,
        response_token_ids=(
            tokenize_response_template(config.assistant_message_template, tokenizer)
            if config.train_on_completions_only
            else None
        ),
        # Read once from the full vocab; sorted so the key does not depend on set order.
        image_token_ids=tuple(sorted(resolve_image_token_ids(tokenizer, processor))),
        eos_token_ids=eos_token_ids,
        span_bounds=(
            resolve_span_bounds(tokenizer, config.assistant_message_template, eos_token_ids, template_owner=processor)
            if config.train_on_completions_only
            else None
        ),
    )
    tokenized = coordinated_map(
        dataset,
        tokenize_row,
        desc=f"tokenizing VLM {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=[col for col in dataset.column_names if col not in VLM_OUTPUT_FEATURES],
        features=VLM_OUTPUT_FEATURES,
        # The key reads ``config`` by type alone, so every field the row reads rides here; the pixel budget lives on
        # the image processor.
        cache_key_extras={
            "max_length": config.max_length,
            "conversation_field": config.conversation_field,
            "system_prompt": config.system_prompt,
            "model_supports_system_role": config.model_supports_system_role,
            "images_field": config.images_field,
            "train_on_completions_only": config.train_on_completions_only,
            "assistant_template": config.assistant_message_template,
            "eos_token_ids": sorted(eos_token_ids),
            "min_pixels": config.min_pixels,
            "max_pixels": config.max_pixels,
        },
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="VLM tokenization",
        cause=(
            "a wrong field name (check conversation_field), a processor that cannot render the "
            "conversations, or an assistant_message_template that does not match the rendered "
            "assistant turn"
        ),
        context=f"VLM tokenization of '{split_name}'",
    )
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized
