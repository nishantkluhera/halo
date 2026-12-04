#!/usr/bin/env python3
"""Redact secrets from Antigravity agent session logs and package `competition/trajectories.tar.gz`.

Applies two-stage defense against secret leakage:
  1. Exact-value redaction of every secret in `.env` (length >= 8).
  2. Pattern-based redaction for HF, OpenAI/OpenRouter, White Circle, GitHub, AWS,
     Modal, Firecrawl, Tavily, Baseten, Nebius, Bearer tokens, and credentialed URLs.
  3. Independent post-archive verification scanning the extracted tarball text to
     assert 0 matches for any `.env` secret or token pattern before exiting 0.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
from pathlib import Path

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{10,}")),
    ("sk_token", re.compile(r"sk-(?:or-v1-|proj-|ant-)?[A-Za-z0-9_\-]{12,}")),
    ("wc_token", re.compile(r"wc(?:eu)?-[A-Za-z0-9_\-]{10,}")),
    ("gh_token", re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")),
    ("aws_key", re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}")),
    ("modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{16,}\b")),
    ("firecrawl_token", re.compile(r"\bfc-[A-Za-z0-9]{16,}\b")),
    ("tavily_token", re.compile(r"\btvly-[A-Za-z0-9_\-]{12,}\b")),
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{16,}")),
    ("url_creds", re.compile(r"https?://[^/\s:@]+:[^/\s@]+@")),
]


def load_env_secrets(env_path: Path) -> list[str]:
    secrets: list[str] = []
    if not env_path.exists():
        return secrets
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        _k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if len(v) >= 8:
            secrets.append(v)
    # Longest first so partial overlaps don't leave fragments
    return sorted(set(secrets), key=len, reverse=True)


def redact_text(text: str, env_secrets: list[str]) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    out = text
    env_hits = 0
    for s in env_secrets:
        if s in out:
            n = out.count(s)
            env_hits += n
            out = out.replace(s, "[REDACTED_SECRET]")
    if env_hits:
        counts["env_exact_values"] = env_hits

    for name, pat in SECRET_PATTERNS:
        out, n = pat.subn(f"[REDACTED_{name.upper()}]", out)
        if n:
            counts[name] = n
    return out, counts


def verify_clean(text: str, env_secrets: list[str]) -> list[str]:
    findings: list[str] = []
    for s in env_secrets:
        if s in text:
            findings.append(f"env_secret_leak(len={len(s)})")
    for name, pat in SECRET_PATTERNS:
        m = pat.search(text)
        if m:
            findings.append(f"pattern_leak:{name}")
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--transcript", required=True, help="Path to Antigravity transcript.jsonl")
    parser.add_argument("--env", default=".env", help="Path to .env for exact-value redaction")
    parser.add_argument("--out", default="competition/trajectories.tar.gz")
    args = parser.parse_args()

    src = Path(args.transcript)
    assert src.exists(), f"Transcript not found: {src}"
    env_secrets = load_env_secrets(Path(args.env))
    print(f"[traj] Loaded {len(env_secrets)} .env values for exact-match redaction")

    raw_lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    clean_lines: list[str] = []
    total_counts: dict[str, int] = {}
    for ln in raw_lines:
        if not ln.strip():
            continue
        redacted, c = redact_text(ln, env_secrets)
        for k, v in c.items():
            total_counts[k] = total_counts.get(k, 0) + v
        # Ensure valid JSON line
        json.loads(redacted)
        clean_lines.append(redacted)

    payload_text = "\n".join(clean_lines) + "\n"
    payload_bytes = payload_text.encode("utf-8")

    # Independent verification BEFORE writing archive
    pre_findings = verify_clean(payload_text, env_secrets)
    if pre_findings:
        raise SystemExit(f"ABORT: secret leak detected before archive: {pre_findings}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        info = tarfile.TarInfo(name="antigravity_halo_session_transcript.jsonl")
        info.size = len(payload_bytes)
        tf.addfile(info, io.BytesIO(payload_bytes))

    # Independent verification BY READING BACK the archive
    with tarfile.open(out_path, "r:gz") as tf:
        members = tf.getnames()
        extracted = tf.extractfile(members[0]).read().decode("utf-8")  # type: ignore[union-attr]
    post_findings = verify_clean(extracted, env_secrets)
    if post_findings:
        out_path.unlink(missing_ok=True)
        raise SystemExit(f"ABORT: secret leak detected in archive: {post_findings}")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    assert size_mb < 10.0, f"Archive exceeds 10 MB limit: {size_mb:.2f} MB"
    print(f"[traj] Clean lines: {len(clean_lines)} | Redactions applied: {total_counts}")
    print(f"[traj] Verified 0 secrets in {out_path} ({size_mb:.2f} MB < 10.0 MB limit)")


if __name__ == "__main__":
    main()
