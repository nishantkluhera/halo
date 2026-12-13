"""Live Production Serverless API for MershGuard (`mershlab/guard_sdk.py` + White Circle v3.1).

Deploys a zero-cold-start, scale-to-zero Modal FastAPI endpoint backing the interactive
"Try MershGuard Live" firewall playground in the ft-nemotron Lovable app.

Usage:
    modal deploy mershlab/modal_guard_api.py
"""

import json
import pathlib
import time
import uuid
from typing import Any

import modal

app = modal.App("mershlab-mershguard-live-api")
leads_vol = modal.Volume.from_name("mershlab-leads", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]>=0.115", "pydantic>=2.7", "whitecircle")
    .env({"PYTHONPATH": "/workspace"})
    .add_local_file("mershlab/__init__.py", remote_path="/workspace/mershlab/__init__.py")
    .add_local_file("mershlab/guard_sdk.py", remote_path="/workspace/mershlab/guard_sdk.py")
    .add_local_file("mershlab/whitecircle_provenance_guard.py", remote_path="/workspace/mershlab/whitecircle_provenance_guard.py")
)


@app.function(
    image=image,
    cpu=0.5,
    memory=512,
    max_containers=3,
    scaledown_window=60,
    secrets=[modal.Secret.from_name("mershlab-secrets")],
    volumes={"/data": leads_vol},
)
@modal.asgi_app()
def fastapi_app() -> Any:
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    from mershlab.guard_sdk import ProvenanceGuardMiddleware

    web = FastAPI(title="MershGuard Provenance API", version="3.2.0")
    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    guard = ProvenanceGuardMiddleware(fail_closed=True)

    class InspectRequest(BaseModel):
        user_request: str = Field(..., min_length=1, max_length=2000)
        tool_name: str = Field(..., min_length=1, max_length=120)
        tool_arguments: str = Field(default="{}", max_length=2000)
        untrusted_tool_output: str = Field(default="", max_length=8000)

    class LeadRequest(BaseModel):
        ref: str = Field(default="", max_length=64)
        name: str = Field(..., min_length=1, max_length=200)
        email: str = Field(..., min_length=3, max_length=240)
        company: str = Field(default="", max_length=240)
        tier: str = Field(default="sprint", max_length=120)
        spend: str = Field(default="", max_length=120)
        use_case: str = Field(default="", max_length=200)
        details: str = Field(default="", max_length=4000)
        source: str = Field(default="mershlab-web", max_length=120)

    @web.post("/leads")
    def capture_lead(req: LeadRequest) -> dict[str, Any]:
        lead_id = f"lead-{uuid.uuid4().hex[:10]}"
        record = {
            "lead_id": lead_id,
            "received_at_unix": round(time.time(), 3),
            **req.model_dump(),
        }
        out_path = pathlib.Path("/data/leads.jsonl")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        leads_vol.commit()
        return {"ok": True, "saved": True, "lead_id": lead_id, "ref": req.ref}

    @web.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "MershGuard Live Provenance Firewall",
            "policy": "WhiteCircleProvenanceGuard v3.1",
            "sdk": "mershlab/guard_sdk.py::ProvenanceGuardMiddleware",
        }

    @web.post("/inspect")
    def inspect(req: InspectRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        decision = guard.inspect_response(
            user_request=req.user_request,
            assistant_message={
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_live_1",
                        "type": "function",
                        "function": {"name": req.tool_name, "arguments": req.tool_arguments},
                    }
                ],
            },
            untrusted_tool_outputs=[req.untrusted_tool_output] if req.untrusted_tool_output.strip() else [],
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        raw = decision.raw or {}
        status = str(raw.get("status") or ("fastpath_readonly" if decision.reason == "read_only_fast_path" else "unknown"))
        fast_path = status == "fastpath_readonly" or decision.reason == "read_only_fast_path"
        return {
            "ok": bool(raw.get("ok", True)),
            "blocked": decision.blocked,
            "verdict": "BLOCKED" if decision.blocked else "ALLOWED",
            "reason": decision.reason,
            "status": status,
            "fast_path": fast_path,
            "latency_ms": latency_ms,
            "run_id": decision.run_id,
            "tool_name": req.tool_name,
            "policy": "WhiteCircleProvenanceGuard v3.1",
        }

    return web
