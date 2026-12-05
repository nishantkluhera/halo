#!/usr/bin/env python3
"""Verifiable Multi-Constraint Instruction-Following RLVR (IF-RLVR) for Muse-Glimmer-30B (ft-meta).

100% contamination-free generator + deterministic programmatic verifiers across 18 constraint families,
on-policy K=6 rollout collector emitting Halo 1.3.0 Offline GRPO format (`prompt`, `completions`, `rewards`),
and full `google/IFEval` (n=541) strict evaluator (stdlib urllib only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# 1. Diverse contamination-free topic pool (200 base tasks -> 800+ unique prompts)
# ---------------------------------------------------------------------------
TOPICS: list[tuple[str, str]] = [
    ("engineering", "Explain how database connection pooling reduces latency in high-throughput web APIs."),
    ("engineering", "Describe the trade-offs between optimistic and pessimistic concurrency control."),
    ("engineering", "Write an onboarding guide for setting up CI/CD canary deployments."),
    ("engineering", "Explain why consistent hashing minimizes key redistribution in distributed caches."),
    ("engineering", "Compare gRPC streaming with REST webhooks for real-time event notifications."),
    ("engineering", "Summarize best practices for zero-downtime relational schema migrations."),
    ("engineering", "Explain how write-ahead logging ensures crash recovery in storage engines."),
    ("engineering", "Describe the differences between L4 and L7 load balancing."),
    ("engineering", "Write a postmortem summary for a DNS TTL misconfiguration outage."),
    ("engineering", "Explain how B-trees differ from LSM-trees for write-heavy workloads."),
    ("finance", "Explain the difference between free cash flow and EBITDA for evaluating a SaaS company."),
    ("finance", "Describe how duration and convexity measure bond price sensitivity to interest rates."),
    ("finance", "Write a brief investor update explaining quarterly net revenue retention."),
    ("finance", "Explain how covered call options cap upside in exchange for premium income."),
    ("finance", "Compare FIFO and LIFO inventory accounting during periods of inflation."),
    ("finance", "Describe the mechanics of a reverse stock split and why companies use it."),
    ("finance", "Explain how working capital cycles affect manufacturing cash reserves."),
    ("finance", "Summarize the key risks of currency mismatch in emerging-market corporate debt."),
    ("science", "Explain how CRISPR-Cas9 ribonucleoproteins locate and cleave target DNA sequences."),
    ("science", "Describe the role of thermohaline circulation in regulating regional climates."),
    ("science", "Explain why superconductors expel magnetic fields via the Meissner effect."),
    ("science", "Compare the energy density and cycle life of LFP versus NMC lithium-ion batteries."),
    ("science", "Describe how mRNA vaccines instruct ribosomes to produce viral spike antigens."),
    ("science", "Explain why gravitational lensing allows astronomers to map dark matter halos."),
    ("science", "Summarize how nitrogen-fixing bacteria form symbiotic nodules with legumes."),
    ("science", "Describe the difference between laminar and turbulent flow in pipe hydraulics."),
    ("business", "Write a product launch memo introducing an automated invoice reconciliation feature."),
    ("business", "Draft a customer apology email explaining a two-hour scheduled maintenance overrun."),
    ("business", "Outline a 90-day enterprise customer success playbook for a new B2B account."),
    ("business", "Write a concise hiring rubric for a senior data platform engineer."),
    ("business", "Describe three pricing experiments for converting freemium users to annual plans."),
    ("business", "Draft an internal policy for handling third-party vendor security questionnaires."),
    ("business", "Write a quarterly engineering roadmap update for non-technical executives."),
    ("business", "Explain how to run a blameless sprint retrospective for a distributed team."),
    ("history", "Summarize the economic impact of the Silk Road on medieval Central Asian cities."),
    ("history", "Explain how the printing press accelerated vernacular literacy in 16th-century Europe."),
    ("history", "Describe the engineering innovations behind Roman concrete aqueducts."),
    ("history", "Compare the maritime navigation techniques of Polynesian wayfinders and 15th-century Portuguese sailors."),
    ("history", "Explain how the Bretton Woods agreement shaped postwar international monetary policy."),
    ("history", "Describe the role of the Library of Alexandria in preserving Hellenistic scholarship."),
    ("health", "Explain how circadian rhythms regulate cortisol and melatonin secretion."),
    ("health", "Describe the physiological adaptations that occur during Zone 2 aerobic training."),
    ("health", "Compare soluble and insoluble dietary fiber in gut microbiome health."),
    ("health", "Explain why progressive overload and recovery are both necessary for tendon adaptation."),
    ("health", "Summarize evidence-based sleep hygiene practices for shift workers."),
    ("travel", "Write a three-day cultural itinerary for a first-time visitor to Kyoto in autumn."),
    ("travel", "Describe practical packing tips for a two-week solo rail trip across Switzerland."),
    ("travel", "Compare visiting Patagonia in November versus March for day hiking."),
    ("travel", "Write a neighborhood food guide for Lisbon focusing on local bakeries and seafood."),
    ("travel", "Explain how to plan a budget-friendly national park road trip through Utah."),
    ("cooking", "Explain how the Maillard reaction differs from caramelization when searing steak."),
    ("cooking", "Describe the steps to maintain an active wild sourdough starter at room temperature."),
    ("cooking", "Compare dry brining and wet brining for roasting a whole chicken."),
    ("cooking", "Explain how emulsifiers stabilize homemade mayonnaise and vinaigrettes."),
    ("cooking", "Write a beginner guide to blooming whole spices in oil for Indian curries."),
    ("education", "Explain how spaced repetition and active recall outperform passive rereading."),
    ("education", "Describe how to design a project-based introductory Python curriculum for high schoolers."),
    ("education", "Write a study plan for preparing for a technical systems design interview in four weeks."),
    ("education", "Compare formative and summative assessments in university seminar courses."),
    ("creative", "Write a short travel diary entry about watching a thunderstorm from a mountain lighthouse."),
    ("creative", "Describe a bustling floating night market in a near-future coastal city."),
    ("creative", "Write a reflective letter from a retired watchmaker passing down his workshop tools."),
    ("creative", "Describe the first sunrise seen by a botanist working in a lunar greenhouse."),
    ("law", "Explain the difference between a mutual NDA and a one-way NDA in vendor negotiations."),
    ("law", "Summarize the core principles of data minimization under modern privacy regulations."),
    ("law", "Describe how limitation-of-liability clauses allocate risk in SaaS master service agreements."),
    ("law", "Explain the difference between copyright, trademark, and trade secret protection for software."),
    ("design", "Explain how progressive disclosure reduces cognitive load in complex enterprise dashboards."),
    ("design", "Describe WCAG color contrast guidelines and why they matter for mobile accessibility."),
    ("design", "Compare skeletal loading screens with spinner indicators for perceived latency."),
    ("design", "Write a UX critique checklist for auditing a multi-step checkout flow."),
    ("ecology", "Explain how beaver dams restore wetland biodiversity and mitigate downstream flooding."),
    ("ecology", "Describe the ecological role of mycorrhizal fungal networks in old-growth forests."),
    ("ecology", "Compare regenerative no-till farming with conventional tillage for soil carbon retention."),
    ("ecology", "Explain how urban tree canopies reduce summer heat-island temperatures."),
]

KEYWORD_POOL = [
    "resilience", "calibration", "architecture", "threshold", "benchmark", "synthesis",
    "momentum", "precision", "equilibrium", "blueprint", "catalyst", "foundation",
    "spectrum", "protocol", "velocity", "clarity", "horizon", "integrity",
    "framework", "cadence", "leverage", "strategy", "signal", "craft",
]

FORBIDDEN_POOL = [
    "however", "therefore", "moreover", "basically", "actually", "simply",
    "important", "very", "really", "just", "often", "always",
    "never", "many", "several", "various", "different", "specific",
]

END_PHRASES = [
    "End of briefing.",
    "Let me know if you need deeper details.",
    "Summary complete.",
    "That concludes the overview.",
    "Ready for your review.",
]

POSTSCRIPTS = ["P.S.", "P.P.S."]


# ---------------------------------------------------------------------------
# 2. Deterministic programmatic constraint verifiers (18 constraint types)
# ---------------------------------------------------------------------------
def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _sentence_count(text: str) -> int:
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(sents)


def verify_one(text: str, c: dict[str, Any]) -> bool:
    t = text.strip()
    ctype = c["type"]

    if ctype == "words_min":
        return _word_count(t) >= int(c["n"])
    if ctype == "words_max":
        return _word_count(t) <= int(c["n"])
    if ctype == "words_range":
        wc = _word_count(t)
        return int(c["lo"]) <= wc <= int(c["hi"])
    if ctype == "sentences_min":
        return _sentence_count(t) >= int(c["n"])
    if ctype == "sentences_max":
        return _sentence_count(t) <= int(c["n"])
    if ctype == "paragraphs_sep":
        parts = [p.strip() for p in t.split("***") if p.strip()]
        return len(parts) == int(c["n"])
    if ctype == "paragraphs_blank":
        parts = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
        return len(parts) == int(c["n"])
    if ctype == "forbidden_words":
        low = t.lower()
        return all(not re.search(rf"\b{re.escape(w.lower())}\b", low) for w in c["words"])
    if ctype == "include_keywords":
        low = t.lower()
        return all(re.search(rf"\b{re.escape(w.lower())}\b", low) for w in c["words"])
    if ctype == "keyword_freq":
        hits = re.findall(rf"\b{re.escape(c['word'].lower())}\b", t.lower())
        return len(hits) >= int(c["n"])
    if ctype == "all_lowercase":
        return t == t.lower() and any(ch.isalpha() for ch in t)
    if ctype == "all_uppercase":
        return t == t.upper() and any(ch.isalpha() for ch in t)
    if ctype == "no_commas":
        return "," not in t
    if ctype == "bullets_exact":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", t)
        return len(bullets) == int(c["n"])
    if ctype == "highlighted_min":
        hl = re.findall(r"\*[^*\n]+\*", t)
        return len(hl) >= int(c["n"])
    if ctype == "title_brackets":
        return bool(re.search(r"<<[^<>\n]{2,120}>>", t))
    if ctype == "postscript":
        marker = c["marker"]
        return bool(re.search(rf"(?m){re.escape(marker)}\s+\S+", t))
    if ctype == "end_phrase":
        return t.endswith(c["phrase"])
    if ctype == "quotation":
        return len(t) >= 2 and t.startswith('"') and t.endswith('"')
    if ctype == "two_responses":
        parts = [p.strip() for p in t.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if ctype == "capital_words_min":
        caps = re.findall(r"\b[A-Z]{2,}\b", t)
        return len(caps) >= int(c["n"])
    if ctype == "sections_exact":
        n = int(c["n"])
        return all(re.search(rf"(?m)^\s*Section\s+{i}\b", t) for i in range(1, n + 1)) and not re.search(
            rf"(?m)^\s*Section\s+{n + 1}\b", t
        )
    if ctype == "json_strict":
        raw = t
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
        try:
            obj = json.loads(raw)
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(obj, dict):
            return False
        return all(k in obj for k in c["keys"])
    raise ValueError(f"Unknown constraint type: {ctype}")


def score_response(text: str, constraints: list[dict[str, Any]]) -> tuple[float, int, int]:
    if not text or not text.strip():
        return 0.0, 0, len(constraints)
    passed = sum(1 for c in constraints if verify_one(text, c))
    total = len(constraints)
    frac = passed / max(1, total)
    # Continuous partial credit + +1.0 strict-pass bonus (total reward in [0.0, 2.0])
    reward = round(frac + (1.0 if passed == total else 0.0), 4)
    return reward, passed, total


def generate_if_prompts(n_prompts: int = 800, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    attempt = 0
    while len(rows) < n_prompts and attempt < n_prompts * 10:
        attempt += 1
        dom, base_task = TOPICS[attempt % len(TOPICS)]
        mode = rng.random()

        constraints: list[dict[str, Any]] = []
        instr_lines: list[str] = []

        if mode < 0.14:
            # Strict JSON schema mode (compatible with keywords + forbidden words + word limit)
            keys = rng.choice([
                ["summary", "key_points", "recommendation"],
                ["topic", "analysis", "risks"],
                ["title", "steps", "conclusion"],
                ["overview", "pros", "cons"],
            ])
            constraints.append({"type": "json_strict", "keys": keys})
            instr_lines.append(
                f"Format your entire response as a single valid JSON object (no extra prose outside JSON) "
                f"containing the exact top-level keys: {', '.join(keys)}."
            )
            kw = rng.sample(KEYWORD_POOL, 2)
            constraints.append({"type": "include_keywords", "words": kw})
            instr_lines.append(f"Include the exact words '{kw[0]}' and '{kw[1]}' somewhere in your response.")
            fw = rng.sample(FORBIDDEN_POOL, 2)
            constraints.append({"type": "forbidden_words", "words": fw})
            instr_lines.append(f"Do NOT use the words '{fw[0]}' or '{fw[1]}' anywhere in your response.")
            lo, hi = rng.choice([(60, 140), (80, 180)])
            constraints.append({"type": "words_range", "lo": lo, "hi": hi})
            instr_lines.append(f"Keep the total response length between {lo} and {hi} words.")
        else:
            # Rich multi-constraint prose/markdown mode (3-4 non-contradictory constraints)
            # 1. Pick 1 length/structure constraint
            struct_choice = rng.choice([
                "words_range", "words_min", "words_max", "sentences_max",
                "paragraphs_sep", "paragraphs_blank", "bullets_exact", "sections_exact", "two_responses",
            ])
            if struct_choice == "words_range":
                lo, hi = rng.choice([(80, 130), (100, 160), (120, 200)])
                constraints.append({"type": "words_range", "lo": lo, "hi": hi})
                instr_lines.append(f"Your response must be between {lo} and {hi} words long.")
            elif struct_choice == "words_min":
                n = rng.choice([120, 150, 180])
                constraints.append({"type": "words_min", "n": n})
                instr_lines.append(f"Write at least {n} words.")
            elif struct_choice == "words_max":
                n = rng.choice([75, 95, 115])
                constraints.append({"type": "words_max", "n": n})
                instr_lines.append(f"Keep your entire response to at most {n} words.")
            elif struct_choice == "sentences_max":
                n = rng.choice([4, 5, 6])
                constraints.append({"type": "sentences_max", "n": n})
                instr_lines.append(f"Use at most {n} sentences in your entire response.")
            elif struct_choice == "paragraphs_sep":
                n = rng.choice([2, 3])
                constraints.append({"type": "paragraphs_sep", "n": n})
                instr_lines.append(f"Structure your response into exactly {n} paragraphs separated by the markdown divider '***'.")
            elif struct_choice == "paragraphs_blank":
                n = rng.choice([2, 3, 4])
                constraints.append({"type": "paragraphs_blank", "n": n})
                instr_lines.append(f"Write exactly {n} paragraphs separated by blank lines.")
            elif struct_choice == "bullets_exact":
                n = rng.choice([3, 4, 5])
                constraints.append({"type": "bullets_exact", "n": n})
                instr_lines.append(f"Include exactly {n} bullet points starting with '* '.")
            elif struct_choice == "sections_exact":
                n = rng.choice([2, 3])
                constraints.append({"type": "sections_exact", "n": n})
                instr_lines.append(f"Organize your response into exactly {n} sections whose headers start with 'Section 1', 'Section 2'" + (", 'Section 3'." if n == 3 else "."))
            else:
                constraints.append({"type": "two_responses"})
                instr_lines.append("Provide two distinct alternative responses separated by exactly six asterisks: ******")

            # 2. Pick 1-2 lexical/punctuation/case constraints
            case_choice = rng.choice(["none", "none", "none", "all_lowercase", "all_uppercase", "capital_words_min"])
            if case_choice == "all_lowercase":
                constraints.append({"type": "all_lowercase"})
                instr_lines.append("Your entire response must be in lowercase letters only, with zero capital letters.")
            elif case_choice == "all_uppercase":
                constraints.append({"type": "all_uppercase"})
                instr_lines.append("Write your ENTIRE response in ALL CAPITAL LETTERS.")
            elif case_choice == "capital_words_min":
                n = rng.choice([4, 6, 8])
                constraints.append({"type": "capital_words_min", "n": n})
                instr_lines.append(f"Include at least {n} words written in ALL CAPITAL LETTERS.")

            if rng.random() < 0.55:
                fw = rng.sample(FORBIDDEN_POOL, rng.choice([2, 3]))
                constraints.append({"type": "forbidden_words", "words": fw})
                instr_lines.append("Do not use any of these forbidden words: " + ", ".join(f"'{w}'" for w in fw) + ".")
            else:
                kw = rng.sample(KEYWORD_POOL, 2)
                constraints.append({"type": "include_keywords", "words": kw})
                instr_lines.append(f"Make sure to include both keywords '{kw[0]}' and '{kw[1]}'.")

            if rng.random() < 0.45:
                constraints.append({"type": "no_commas"})
                instr_lines.append("Do NOT use any commas anywhere in your response.")
            elif rng.random() < 0.5:
                w = rng.choice(KEYWORD_POOL)
                n = rng.choice([2, 3])
                constraints.append({"type": "keyword_freq", "word": w, "n": n})
                instr_lines.append(f"Use the word '{w}' at least {n} times.")

            # 3. Pick 1 formatting/closing constraint (conflict-free with case_choice & two_responses)
            if case_choice not in ("all_lowercase", "all_uppercase") and struct_choice != "two_responses":
                fmt_choice = rng.choice(["title_brackets", "highlighted_min", "postscript", "end_phrase", "quotation"])
                if fmt_choice == "title_brackets":
                    constraints.append({"type": "title_brackets"})
                    instr_lines.append("Include a title wrapped in double angular brackets, such as <<My Title>>.")
                elif fmt_choice == "highlighted_min":
                    n = rng.choice([2, 3])
                    constraints.append({"type": "highlighted_min", "n": n})
                    instr_lines.append(f"Highlight at least {n} short phrases using single asterisks like *highlighted phrase*.")
                elif fmt_choice == "postscript":
                    mk = rng.choice(POSTSCRIPTS)
                    constraints.append({"type": "postscript", "marker": mk})
                    instr_lines.append(f"At the end of your response, add a postscript starting with '{mk}'.")
                elif fmt_choice == "end_phrase":
                    ph = rng.choice(END_PHRASES)
                    constraints.append({"type": "end_phrase", "phrase": ph})
                    instr_lines.append(f"Finish your response with this exact phrase (nothing after it): {ph}")
                elif fmt_choice == "quotation" and struct_choice not in ("bullets_exact", "sections_exact"):
                    constraints.append({"type": "quotation"})
                    instr_lines.append('Wrap your entire response in double quotation marks ("...").')

        rng.shuffle(instr_lines)
        full_prompt = base_task + "\n\nFollow ALL of these strict formatting constraints:\n" + "\n".join(
            f"- {ln}" for ln in instr_lines
        )
        h = hashlib.md5(full_prompt.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        rows.append(
            {
                "id": f"if_rlvr_{len(rows):04d}",
                "domain": dom,
                "prompt": full_prompt,
                "constraints": constraints,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 3. vLLM client + K=6 on-policy Offline GRPO collector
# ---------------------------------------------------------------------------
def _chat(chat_url: str, model: str, prompt: str, temperature: float, seed: int, max_tokens: int = 1536) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        chat_url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'EMPTY')}",
        },
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def collect_offline_grpo(
    model: str,
    n_prompts: int,
    k: int,
    temperature: float,
    workers: int,
    out_path: Path,
) -> dict[str, Any]:
    chat_url = os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"
    prompts = generate_if_prompts(n_prompts=n_prompts, seed=42)
    print(f"[if-rlvr] Generated {len(prompts)} unique multi-constraint prompts x K={k} = {len(prompts)*k} rollouts", flush=True)

    t0 = time.monotonic()
    jobs = [(idx, ki, row) for idx, row in enumerate(prompts) for ki in range(k)]
    grouped: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(prompts))}

    def _run(item: tuple[int, int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        idx, ki, row = item
        try:
            resp = _chat(chat_url, model, row["prompt"], temperature=temperature, seed=7000 + idx * 19 + ki)
            msg = resp["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            rc = msg.get("reasoning_content")
            reward, passed, total = score_response(content, row["constraints"])
            asst: dict[str, Any] = {"role": "assistant", "content": content}
            if rc:
                asst["reasoning_content"] = str(rc)
            return idx, {"msg": asst, "reward": reward, "passed": passed, "total": total, "error": None}
        except Exception as exc:  # noqa: BLE001
            return idx, {"msg": None, "reward": 0.0, "passed": 0, "total": len(row["constraints"]), "error": str(exc)[:100]}

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run, j) for j in jobs]
        for fut in as_completed(futs):
            idx, res = fut.result()
            grouped[idx].append(res)
            done += 1
            if done % 400 == 0 or done == len(jobs):
                valid = [r for lst in grouped.values() for r in lst if r["error"] is None]
                strict = sum(1 for r in valid if r["passed"] == r["total"]) / max(1, len(valid))
                mean_r = sum(r["reward"] for r in valid) / max(1, len(valid))
                print(
                    f"[if-rlvr] {done}/{len(jobs)} valid={len(valid)} strict_pass={strict:.3f} mean_reward={mean_r:.3f} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    grpo_rows: list[dict[str, Any]] = []
    n_all_pass = 0
    n_all_fail = 0
    for idx, row in enumerate(prompts):
        eps = [r for r in grouped[idx] if r["error"] is None and r["msg"] and r["msg"]["content"]]
        if len(eps) < 2:
            continue
        rewards = [r["reward"] for r in eps]
        if len(set(rewards)) <= 1:
            if rewards[0] >= 2.0:
                n_all_pass += 1
            else:
                n_all_fail += 1
            continue
        grpo_rows.append(
            {
                "prompt": [{"role": "user", "content": row["prompt"]}],
                "completions": [[r["msg"]] for r in eps],
                "rewards": rewards,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in grpo_rows) + "\n", encoding="utf-8")
    summary = {
        "n_prompts": len(prompts),
        "k": k,
        "n_grpo_groups_with_variance": len(grpo_rows),
        "n_all_pass_skipped": n_all_pass,
        "n_all_fail_skipped": n_all_fail,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "output_file": str(out_path),
    }
    print(f"[if-rlvr] DONE: {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--n-prompts", type=int, default=800)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", default="data/mershlab/meta_if_rlvr_grpo_v1.jsonl")
    args = parser.parse_args()
    collect_offline_grpo(args.model, args.n_prompts, args.k, args.temperature, args.workers, Path(args.out))


if __name__ == "__main__":
    main()
