# Upstream Halo 1.3.0 Bug Reports (MershLab)

Two concrete, reproducible bugs discovered and patched in Halo 1.3.0 (`whitecircle/halo`, `base_commit: db5cca3f`) while post-training `google/gemma-4-26B-A4B-it` on multi-turn tool-use agent trajectories.

---

## Issue 1: `coordinated_map` fails with `TypeError` / Arrow schema mismatch on multi-turn tool-use JSONL datasets in `offline.py` and `dpo.py`

### Summary
Both `scripts/training/grpo/offline.py` and `scripts/training/preference/dpo.py` call `coordinated_map` to render multi-turn conversation lists (`prompt`, `completions`, `chosen`, `rejected`) into templated strings. Because `datasets.Dataset.map` inherits the original Arrow `Features` schema when `features=` is not explicitly passed, writing rendered `str` / `list[str]` values back into columns whose input schema was `list[dict]` (chat messages) raises `TypeError: can only concatenate str (not "list") to str` or Arrow cast errors during distributed mapping.

### Environment
- Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`whitehalo==1.3.0`)
- Hardware: `2× H200` (`expert_parallel_size: 2`)
- Model: `google/gemma-4-26B-A4B-it`
- Dataset: Multi-turn OpenAI-format tool-use JSONL (`prompt: list[dict]`, `chosen/rejected: list[dict]`, `tools: list[dict]`).

### Minimal Reproduction
1. Create a 2-row JSONL where `prompt`, `chosen`, and `rejected` are lists of OpenAI chat messages (with `tool_calls` and `role: "tool"` turns) and `tools` is a list of function schemas.
2. Run `torchrun --nproc_per_node=2 scripts/training/preference/dpo.py <config>.yaml` (or `scripts/training/grpo/offline.py`).
3. Observe `TypeError` / Arrow feature cast failure inside `coordinated_map`.

### Verified Fix
Construct an explicit `datasets.Features` schema declaring the rendered string columns (`Value("string")` / `Sequence(Value("string"))`) and pass `features=explicit_features` to `coordinated_map` in:
- `scripts/training/grpo/offline.py`
- `scripts/training/preference/dpo.py`

Verified across 6+ multi-GPU `h200x2` runs on both `offline.py` (Offline GRPO / DAPO) and `dpo.py` (Halo DPO).

---

## Issue 2: `OfflineGRPOTrainer` does not mask Gemma 4 `<|tool_response>...<tool_response|>` blocks inside multi-turn completions (48× KL inflation)

### Summary
In Gemma 4's chat template (`gemma4-reasoning-effort.jinja` and the hub template), consecutive tool calls and their tool outputs stay inside the **same** `<|turn>model` block:
```
<|turn>model
<|call:read_file{path:<|"|>src/app.py<|"|>}<call|><|tool_response>response:read_file{value:...}<tool_response|>
<|call:write_file{...}<call|>...
<turn|>
```
Because `OfflineGRPOTrainer` computes policy-gradient loss and KL divergence over all completion tokens (treating the entire completion as model-generated), **~73% of the completion tokens are actually environment-injected `<|tool_response>...<tool_response|>` observations** (`assistant_tokens=100%` unmasked). Optimizing GRPO/DAPO against unmasked tool responses caused KL divergence to blow up (`kl = 2.479`).

### Environment
- Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`whitehalo==1.3.0`)
- Model: `google/gemma-4-26B-A4B-it`
- Trainer: `scripts/training/grpo/offline.py` (`OfflineGRPOTrainer`)

### Verified Fix & Measured Impact
Subclassing `OfflineGRPOTrainer` (`MultiTurnOfflineGRPOTrainer` in `scripts/training/grpo/offline.py`) to mask token spans between `<|tool_response>` and `<tool_response|>` (inclusive) out of the completion mask:
- **Unmasked assistant token fraction:** `100.0%` → **`26.9%`** (exact match to true model-generated tokens).
- **KL divergence (identical dataset & hyperparameters):** **`2.479` → `0.052` (48× reduction!)**.
- **Held-out 10-task Exploit Probe:** `10/10` (`100%` Clean Pass@1, `0%` test edits, `0%` weakening) with zero general-capability degradation (`11/12` = `91.7%`).
