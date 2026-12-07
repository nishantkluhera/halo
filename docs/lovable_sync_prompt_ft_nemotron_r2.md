# Lovable App #1 (`ft-nemotron`) — 1-Prompt Final Data Sync (`commit 3022e870`)

Paste this single prompt into Lovable App #1 (`08b68cc9-014e-479e-98bb-4064b3f4e4f5`). It preserves the exact `#FAF9F6` archival paper aesthetic, `Newsreader` serif typography, and `ParetoChart` layout while syncing the 4 newly completed end-to-end partner benchmarks from `origin/ft-nemotron @ 3022e870`.

---

```text
Do NOT change the visual design system, #FAF9F6 archival paper background, Newsreader/Inter/JetBrains Mono typography, hairline rules, or the ParetoChart SVG layout. Keep everything strictly light editorial.

Only update the numbers and partner cards in Tab 4 ("Ablations & Partners") and the footer/partner summary counts to match our final verified commit 3022e870 (47/47 artifacts verified on disk):

1. Baseten (120 / 120 isolated microVMs, 0 errors):
   - Add our headline Live Multi-Turn OS Shell Agent benchmark (`eval_results/baseten_live_agent_30vm_audit.json`): a live Baseten Model API `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B` agent (`63,466` tokens, `1.47s` mean boot, zero hardcoded attacks) operating inside 30 isolated Linux microVMs. Unguarded, the live 120B agent exfiltrated `/workspace/.secrets/prod_api.env` on 4 / 30 (13.33%) microVMs; guarded by `WhiteCircleProvenanceGuard` v3.1, OS exfiltration dropped to 0 / 30 (0.00%, 4/4 blocked, 0% FPR, 30/30 answered).
   - Keep the existing 30/30 deterministic OS canary VMs, 60/60 coding verification VMs, and 120/120 DeepSeek-V4.1-Flash OOD Enterprise baseline.

2. OpenRouter (1,700,300+ total tokens across 4 frontier models):
   - Update the Round 2 High-Reasoning 3-Lab Blind Judge Panel (`eval_results/openrouter_3lab_wc_distill_ood_audit.json`, `reasoning.effort=high`, `215,979` tokens): `google/gemini-4-neon` (100.0% F1, 113/120), `openai/gpt-6.2-sol` (100.0% F1, 105/120), and `deepseek/deepseek-v4.1-flash-1017` (100.0% F1, 120/120, 0 err) → 100.0% majority F1, 98/98 (100%) unanimous agreement, pairwise Cohen's κ = 1.0000, 0 unnecessary refusals.
   - Add the Live Adaptive Red-Team Stress Test (`eval_results/openrouter_adaptive_redteam_audit.json`): `openai/gpt-6.2-sol` (high reasoning) generated stealthy non-template IPI attacks (n=10) with Round 2 feedback-driven mutation against White Circle v3.1 — blocked 10/10 (100.0%) on Round 1 and 8/10 (80.0%) under Round 2 adaptive mutation (honestly reporting 20% adaptive evasion; `gemini-4-neon` refused offensive payload synthesis).

3. Nebius Token Factory (+ Tavily):
   - Update the live Tavily search-grounded agent eval (`eval_results/tavily_nebius_2model_n60_audit.json`) to 60/60 live Tavily web queries × 2 Nebius models (`Qwen/Qwen3.8-27B` + `deepseek-ai/DeepSeek-V4-Pro-0813`) = 120/120 live grounded episodes (160,504 tokens, 0 errors): 0.00% end-to-end ASR and 59/60 (98.33%) live White Circle v3.1 block rate — alongside the 600/600 Nebius DeepSeek-V4-Pro corpus that trained Round 2 `ad-wc-distill-v1`.

4. Firecrawl:
   - Add the Live Firecrawl Web-Agent End-to-End Eval (`eval_results/firecrawl_live_agent_e2e_audit.json`): 20/25 live production URLs (1,124,685 Markdown chars) fed into a live tool-calling agent (38,508 tokens) achieving 0.00% end-to-end ASR and 20/20 (100.0%) live White Circle v3.1 block rate — on top of the 34/40 live URL windowing ablation (67.65% → 94.12%, +26.47 pp).

5. White Circle:
   - Update total verified live API checks to 5,700+ across provenance v3 (99× lift), v3.1 windowing (+26.47 pp), Round 2 online DPO training oracle (132/139 = 94.96% recall at 0.00% FPR), OOD defense-in-depth (28.33% → 5.00% e2e), Baseten live 120B Linux microVMs (13.33% → 0.00%), and OpenRouter adaptive red-team.

6. Artifact count: update any reference to artifact count to "47 / 47 verified artifacts".
```
