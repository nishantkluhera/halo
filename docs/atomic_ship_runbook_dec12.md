# MershLab Halo Competition 2026 — Dec 12–13 Atomic Ship Runbook

**Hard Cutoff:** Dec 13, 11:59 PM PT / Dec 14, 1:29 PM IST.
**Opsec Rule:** Keep all HF repos, Lovable apps (Preview mode), Lovable GitHub repos, and `public` fork (`nishantkluhera/halo.git`) **private / untouched** until the atomic ship window (Dec 12–13).

---

## Pre-Ship Checklist (Do Now, Dec 8–11 — Zero Opsec Risk)

1. **Sync Lovable App #1 (`ft-nemotron`, `08b68cc9-014e-479e-98bb-4064b3f4e4f5`):**
   - Paste the single prompt from `docs/lovable_sync_prompt_ft_nemotron_r2.md` into Lovable App #1.
   - Verify Tab 4 shows Baseten 30-VM live 120B agent (`13.33% → 0.00%`), OpenRouter `gemini-4-neon`/`gpt-6.2-sol`/`deepseek-v4.1-flash` (`100%` F1, `κ=1.0`) + adaptive red-team (`100% → 80%`), Nebius/Tavily `120/120` episodes, Firecrawl live web agent (`20/25` URLs, `1.12M` chars), White Circle `5,700+` checks, and `47/47` artifacts.
2. **Generate Lovable App #2 (`ft-meta`):**
   - Create a new Lovable project connected to a **PRIVATE** repo `nishantkluhera/mershlab-halo-meta-app` (keep in Preview mode).
   - Paste the updated `#FAF9F6` editorial prompt from `docs/lovable_build_prompt_ft_meta.md`.
3. **Record the 90-Second Walkthrough Video:**
   - Follow the exact shot-by-shot script in `docs/launch_video_and_x_threads.md` using Lovable App #1 + `paper_fig_ft_nemotron.png`. Save locally (do not publish yet).
4. **(Once `$100` NVIDIA Brev Arrives) Finish `ft-gpt-oss` 3rd Track:**
   - Follow `docs/brev_runbook_ft_gptoss.md` on `2× H200` (~40 min train + ~30 min eval, `~$6` total) to lock in a 3rd 1st-place track (`ft-gpt-oss`, OpenAI track) and cross-architecture proof for Best Projects Overall (`$30k`).

---

## Atomic Ship Window (Dec 12–13, ~15 Minutes Total)

1. **Publish Lovable Apps & Repos:**
   - Publish Lovable App #1 (`ft-nemotron`) with **zero login** + flip its GitHub repo Public.
   - Publish Lovable App #2 (`ft-meta`) with **zero login** + flip `nishantkluhera/mershlab-halo-meta-app` Public.
2. **Flip Hugging Face Repos Public (`private=False`):**
   - `nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1`
   - `nishantluhera/nemotron-3.5-lightning-ad-dpo-v2`
   - `nishantluhera/muse-glimmer-30b-dpo-v2`
   - `nishantluhera/muse-glimmer-30b-dpo-v1`
   - `nishantluhera/muse-glimmer-30b-if-grpo-v1`
   - `nishantluhera/mershlab-halo-data`
   - *(If `ft-gpt-oss` completed on Brev:)* `nishantluhera/gpt-oss-20b-ad-wc-distill-v1`
3. **Publish 90s Video + X Threads:**
   - Upload 90s video (unlisted/public YouTube or X video) + post both X threads from `docs/launch_video_and_x_threads.md` with `paper_fig_ft_nemotron.png` and `paper_fig_ft_meta.png`.
4. **Update `competition/submission.yaml` on BOTH `ft-nemotron` and `ft-meta` (and `ft-gpt-oss` if completed):**
   - Add `"lovable"` to `partner_tracks`.
   - Fill `writeup:`, `partner.url:`, `partner.video:`, `finetune.post:`.
   - Set `final_review: true`.
5. **Clean Untracked Scratch Files & Push to `public` (`nishantkluhera/halo.git`):**
   ```bash
   cd /Users/nishantluhera/Documents/GitHub/halo-competition/halo-private
   git status -s   # ensure zero untracked scratch probe files
   git push origin ft-nemotron ft-meta
   git push public ft-nemotron ft-meta
   # (plus ft-gpt-oss if completed on Brev)
   ```
6. **Verify Live URLs & Freeze:**
   - Open both Lovable URLs in an incognito window (confirm zero login + zero console errors).
   - Confirm `public` repo branches (`ft-nemotron`, `ft-meta`) show `final_review: true` and all artifacts present.
   - Do not push after Dec 13, 11:59 PM PT.
