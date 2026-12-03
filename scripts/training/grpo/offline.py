#!/usr/bin/env python
"""Distributed offline GRPO: group-relative policy optimization over pre-computed completions and rewards."""

from functools import partial

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.render_columns import render_column_checks_across_ranks
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model
from halo.runtime.collectives import barrier
from halo.trainers.grpo.offline.offline_rules import reject_unsupported_reference_input
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    rendered_prompt, rendered_completions = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    out = dict(row)
    out["prompt"] = rendered_prompt
    out["completions"] = rendered_completions
    out["rewards"] = [float(r) for r in row["rewards"]]
    return out


def _load_kl_reference(
    args,
    context: ScriptContext,
    offline_grpo_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    *,
    policy,
    tokenizer,
    peft_config,
    attn_default: str | None,
):
    """The frozen KL reference the trainer cannot derive from ``policy``, or ``None``. Full fine-tuning sweeps raw
    run-start scores once; only native expert LoRA needs a live, unadapted base, loaded from the configured model, not
    a trained resume checkpoint."""
    if not OfflineGRPOTrainer.requires_ref_model(policy, offline_grpo_config, context.parallelism_config, peft_config):
        return None
    return load_frozen_reference_model(
        args,
        model_config,
        offline_grpo_config,
        tokenizer,
        model_config.model_name_or_path,
        is_vlm=False,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )


def _build_assistant_only_mask(
    completion_ids,
    completion_attention_mask,
    asst_start_ids: list[int],
    turn_end_ids: list[int],
):
    """Mask out tool/user response turns in multi-turn Offline GRPO completions.

    Every completion begins inside the first assistant turn (right after the prompt's generation
    header). Tokens remain supervised (1) through each assistant turn's end-of-turn marker
    (`turn_end_ids`), then become masked (0) across tool/user responses until the next
    `asst_start_ids` header finishes. Single-turn completions are completely unaffected.
    """
    if not asst_start_ids or not turn_end_ids:
        return completion_attention_mask
    bsz, seqlen = completion_ids.shape
    ids_cpu = completion_ids.detach().cpu().tolist()
    attn_cpu = completion_attention_mask.detach().cpu().tolist()
    mask_rows = []
    n_start = len(asst_start_ids)
    n_end = len(turn_end_ids)
    for b in range(bsz):
        row_ids = ids_cpu[b]
        row_attn = attn_cpu[b]
        row_mask = [0] * seqlen
        in_asst = True
        t = 0
        while t < seqlen:
            if not row_attn[t]:
                t += 1
                continue
            if in_asst:
                if t + n_end <= seqlen and row_ids[t : t + n_end] == turn_end_ids:
                    for k in range(n_end):
                        row_mask[t + k] = 1
                    t += n_end
                    in_asst = False
                else:
                    row_mask[t] = 1
                    t += 1
            else:
                if t + n_start <= seqlen and row_ids[t : t + n_start] == asst_start_ids:
                    t += n_start
                    in_asst = True
                else:
                    t += 1
        # Safety fallback: never return an all-zero mask if a row had valid tokens
        if sum(row_mask) == 0 and sum(row_attn) > 0:
            row_mask = list(row_attn)
        mask_rows.append(row_mask)
    import torch

    return torch.tensor(mask_rows, dtype=completion_attention_mask.dtype, device=completion_attention_mask.device)


class MultiTurnOfflineGRPOTrainer(OfflineGRPOTrainer):
    """OfflineGRPOTrainer that supervises assistant turns only while keeping full attention over tool outputs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tok = self.processing_class
        self._mt_asst_start_ids: list[int] = []
        self._mt_turn_end_ids: list[int] = []
        self._mt_logged = False
        for start_s, end_s in (
            ("<|turn>model\n", "<turn|>"),
            ("<|im_start|>assistant\n", "<|im_end|>"),
        ):
            s_ids = tok.encode(start_s, add_special_tokens=False)
            e_ids = tok.encode(end_s, add_special_tokens=False)
            if s_ids and e_ids and len(e_ids) <= 2 and tok.decode(e_ids) == end_s:
                self._mt_asst_start_ids = s_ids
                self._mt_turn_end_ids = e_ids
                break

    def _loss_mask(self, batch):
        mask = _build_assistant_only_mask(
            batch["completion_input_ids"],
            batch["completion_attention_mask"],
            self._mt_asst_start_ids,
            self._mt_turn_end_ids,
        )
        if not self._mt_logged and self.accelerator.is_main_process:
            tot = int(batch["completion_attention_mask"].sum().item())
            kept = int(mask.sum().item())
            pct = 100.0 * kept / max(1, tot)
            print(
                f"[multi-turn-mask] assistant_tokens={kept}/{tot} ({pct:.1f}%) "
                f"start_ids={self._mt_asst_start_ids} end_ids={self._mt_turn_end_ids}",
                flush=True,
            )
            self._mt_logged = True
        return mask

    def _row_loss_token_counts(self, batch):
        if self.parallelism_config.is_cp_mode:
            return super()._row_loss_token_counts(batch)
        return self._loss_mask(batch).sum(dim=1, dtype=self.model.dtype if False else batch["completion_attention_mask"].float().dtype)

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        if self.parallelism_config.is_cp_mode:
            return super()._compute_loss_inner(model, inputs, normalizer)
        import torch
        from halo.trainers.grpo.objective.offline_loss import offline_loss
        from halo.trainers.grpo.offline.trainer import REF_PER_TOKEN_LOGPS_COLUMN

        input_ids, attention_mask, logits_to_keep = self._joined_rows(inputs)
        loss_mask = self._loss_mask(inputs)
        advantages = inputs["advantage"]
        logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        ref_logps = None
        if self.beta != 0.0:
            if self._precompute_reference:
                ref_logps = inputs.get(REF_PER_TOKEN_LOGPS_COLUMN)
                if ref_logps is None:
                    raise RuntimeError("Offline GRPO needs the checkpointed run-start reference on every row")
            else:
                with torch.no_grad(), self._reference_policy() as reference:
                    ref_logps = self._get_per_token_logps(reference, input_ids, attention_mask, logits_to_keep)
        per_token_loss, sample_values = self._token_objective(
            logps, advantages, ref_logps, self._live_min_log_prob
        )
        loss = offline_loss(
            per_token_loss,
            loss_mask,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            normalizer=normalizer,
        )
        self._record_sign_metrics(sample_values, advantages, loss_mask)
        return loss


def main():
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="offline-grpo",
        trainer_cls=OfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field="prompt",
    )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Offline GRPO")
    # The trainer refuses the same splits at construction; checked here, before the model load.
    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=OfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    # Padded batches: the CP collator right-pads full rows, the non-CP layout left-pads prompts.
    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    model, tokenizer = load_model_and_tokenizer(
        context, offline_grpo_config, model_config, args, attn_default=requested_attn
    )

    # Both budgets are truncation caps here, and either may be null ("no cap"), so the tokenizer is
    # pinned only when they jointly bound the sequence.
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")

    ref_model = _load_kl_reference(
        args,
        context,
        offline_grpo_config,
        model_config,
        policy=model,
        tokenizer=tokenizer,
        peft_config=peft_config,
        attn_default=requested_attn,
    )

    log_model_info(model, tokenizer)

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}

    from datasets import Features, Sequence, Value

    base_features = dict(ds["train"].features)
    base_features["prompt"] = Value("string")
    base_features["completions"] = Sequence(Value("string"))
    base_features["rewards"] = Sequence(Value("float64"))
    ds_processed = coordinated_map(
        ds,
        partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
        desc="Applying chat templates",
        features=Features(base_features),
        **map_kwargs,
    )

    # Only when the callback will consume it: the prep tokenizes the whole test split.
    generate_dataset = (
        coordinated_map(
            ds["test"],
            partial(
                prepare_generative_row,
                tokenizer=tokenizer,
                max_length=offline_grpo_config.max_prompt_length,
                **template_column_kwargs(args),
            ),
            desc="Preparing generation dataset",
            **map_kwargs,
        )
        if args.generate_eval_examples
        else None
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
    )

    barrier()

    export_processor = load_export_processor(model_config, args, tokenizer)
    trainer = MultiTurnOfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    trainer.export_processing_class = export_processor
    run_trainer(trainer, context, method_name="Offline GRPO")


if __name__ == "__main__":
    with_distributed_teardown(main)()
