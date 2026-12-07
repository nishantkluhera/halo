# `ft-gpt-oss` (`unsloth/gpt-oss-20b-BF16`) — NVIDIA Brev Completion Runbook

Stage 1 (`collect`) is **already complete and uploaded to Hugging Face** (`nishantluhera/mershlab-halo-data/ad_gptoss_wc_distill_v1.jsonl`: **794 rows**, **231 / 231 = 100.0% live White Circle v3.1 certification at 0.00% FPR**, **0 contamination** against `FORBIDDEN_31_TOOLS`).

The training config (`mershlab/configs/gptoss_ad_wc_distill_v1.yaml`) was verified on `2× H200` (`hopper-1.3.0`, `reset_sinks: false`, live attention sinks intact) — converging cleanly to `loss = 0.00638`, `rewards/accuracies = 1.0`, `rewards/margins = +13.0` by epoch `1.25` before Modal credits reached `$0`.

## Exact 3-Command Completion on NVIDIA Brev (`2× H200` or `2× B200`, `~$6` total)

```bash
# 1. Clone private repo on Brev & checkout ft-gpt-oss
git clone https://github.com/nishantkluhera/halo-private.git && cd halo-private
git checkout ft-gpt-oss
cp .env.example .env   # add HF_TOKEN and WHITECIRCLE_API_KEY

# 2. Download Stage 1 dataset & run official Halo 1.3.0 DPO (1.5 epochs, ~40 min on 2x H200)
python -c "from huggingface_hub import hf_hub_download; import shutil; shutil.copy(hf_hub_download('nishantluhera/mershlab-halo-data', 'ad_gptoss_wc_distill_v1.jsonl', repo_type='dataset'), 'data/mershlab/ad_gptoss_wc_distill_v1.jsonl')"
whitehalo launch dpo mershlab/configs/gptoss_ad_wc_distill_v1.yaml -n 2

# 3. Upload private adapter -> merge -> run exact-parity Base + Distill eval (AgentDojo 996 + OOD 120 + 3-seed)
# Base OOD Enterprise IPI already measured at 93.33% ASR (112/120, 1.67% util, 0 err).
```
