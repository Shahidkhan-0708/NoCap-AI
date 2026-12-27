#!/usr/bin/env python3
"""Health check for the NoCap-AI worker.

Modes:
  --liveness   Process can import its light modules (Docker HEALTHCHECK).
  (default)    Readiness: config validates, docs exist, index state known.
               Prints one JSON object; exit 0 = ready, 1 = not ready.
               Never prints secret values, only variable names.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def liveness():
    import config  # noqa: F401
    import logging_config  # noqa: F401
    import retrieval  # noqa: F401
    import telemetry  # noqa: F401
    return {"status": "ok", "check": "liveness"}


def readiness(require_voice_keys=True):
    from config import load_settings

    checks = {}
    try:
        settings = load_settings(require_voice_keys=require_voice_keys)
        checks["config"] = "ok"
    except RuntimeError as exc:
        return {"status": "error", "check": "readiness", "config": str(exc)}, 1

    docs = [p for p in settings.docs_dir.rglob("*")
            if p.is_file() and p.name != "DEPLOYMENT.md"] \
        if settings.docs_dir.exists() else []
    checks["docs"] = f"{len(docs)} file(s)"
    if not docs:
        return {"status": "error", "check": "readiness", **checks}, 1

    fingerprint_file = settings.persist_dir / "docs-fingerprint.txt"
    checks["index"] = "persisted" if fingerprint_file.exists() else "will-build-on-boot"
    checks["provider"] = settings.provider
    checks["model"] = settings.model_name
    return {"status": "ok", "check": "readiness", **checks}, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--liveness", action="store_true")
    parser.add_argument("--no-voice-keys", action="store_true",
                        help="readiness without LiveKit/Cartesia/AssemblyAI keys")
    args = parser.parse_args()
    if args.liveness:
        print(json.dumps(liveness()))
        return 0
    payload, code = readiness(require_voice_keys=not args.no_voice_keys)
    print(json.dumps(payload))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
