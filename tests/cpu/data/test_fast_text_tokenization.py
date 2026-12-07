"""Offline CPU equivalence tests for fast COW-fork raw-text tokenization and fused BFD packing."""

from __future__ import annotations

import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_and_pack_text_dataset, tokenize_dataset

pytestmark = pytest.mark.cpu


def _build_offline_fast_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<eos>": 1, "<pad>": 2}
    for i in range(64):
        vocab[f"tok{i}"] = i + 3
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<pad>",
    )


def _sample_texts(n: int) -> list[str | None]:
    rows: list[str | None] = []
    for i in range(n):
        if i % 37 == 0:
            rows.append("")
        elif i % 53 == 0:
            rows.append(None)
        else:
            length = 3 + (i * 7) % 19
            rows.append(" ".join(f"tok{(i + j) % 64}" for j in range(length)))
    return rows


def _eager_reference(dataset: Dataset, tokenizer: PreTrainedTokenizerFast, config: PreprocessingConfig) -> list[dict]:
    proc = build_text_row_processor(
        tokenizer,
        max_length=config.max_length,
        text_field=config.text_field,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
    )
    rows = []
    for row in dataset:
        out = proc(row)
        if is_valid_example(out):
            rows.append({"input_ids": out["input_ids"]} if config.pack_sequences else out)
    ref = Dataset.from_list(rows)
    if config.pack_sequences:
        ref = coordinated_pack(ref, seq_length=config.max_length, strategy=config.packing_strategy, num_proc=1)
    return [dict(r) for r in ref]


@pytest.mark.parametrize("num_proc", [1, 4])
def test_fused_text_pack_matches_eager_across_multiple_pack_batches(num_proc: int) -> None:
    """Crossing multiple PACK_BATCH_ROWS=1000 boundaries with empty/null rows must match eager bit-for-bit."""
    tokenizer = _build_offline_fast_tokenizer()
    dataset = Dataset.from_dict({"text": _sample_texts(2350)})
    config = PreprocessingConfig(
        model_name_or_path="offline-synthetic",
        mode="text",
        max_length=32,
        pack_sequences=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        num_proc=num_proc,
    )
    actual = [dict(r) for r in tokenize_and_pack_text_dataset(dataset, tokenizer, config)]
    expected = _eager_reference(dataset, tokenizer, config)
    assert actual == expected


def test_fast_text_pipeline_respects_dataset_select_indices() -> None:
    """Dataset.select() produces a non-None ``_indices`` mapping; fast path must bake only selected rows."""
    tokenizer = _build_offline_fast_tokenizer()
    full = Dataset.from_dict({"text": _sample_texts(120)})
    subset = full.select(range(10, 75, 2))
    config = PreprocessingConfig(
        model_name_or_path="offline-synthetic",
        mode="text",
        max_length=24,
        pack_sequences=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        num_proc=2,
    )
    actual = [dict(r) for r in tokenize_and_pack_text_dataset(subset, tokenizer, config)]
    expected = _eager_reference(subset, tokenizer, config)
    assert actual == expected


def test_fast_text_unpacked_truncates_overlength_rows_identically() -> None:
    """Unpacked mode must truncate over-length docs while preserving trailing EOS and int8 ones attention_mask."""
    tokenizer = _build_offline_fast_tokenizer()
    texts = [
        " ".join(f"tok{i % 64}" for i in range(40)),
        "",
        "tok1 tok2 tok3",
        " ".join(f"tok{i % 64}" for i in range(16)),
    ]
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="offline-synthetic",
        mode="text",
        max_length=16,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=2,
    )
    actual = [dict(r) for r in tokenize_dataset(dataset, tokenizer, config)]
    expected = _eager_reference(dataset, tokenizer, config)
    assert actual == expected
