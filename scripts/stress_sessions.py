"""Scaffold: 10-concurrent-session connect check (unmeasured until run).

Mints a LiveKit token per session and connects N participants to one room,
reporting connect latency percentiles. This measures join/connect only --
not voice quality or agent response under load. A full voice stress test
needs the agent worker running plus an audio fixture per session.

Usage:
    python scripts/stress_sessions.py --dry-run   # validate config only
    python scripts/stress_sessions.py --sessions 10
Requires LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET in .env.
"""
import argparse
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from telemetry import percentile


def check_env():
    missing = [n for n in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
               if not os.getenv(n)]
    return missing


async def connect_one(index, room_name):
    from livekit import api, rtc

    token = (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(f"stress-{index}")
        .with_grants(api.VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )
    room = rtc.Room()
    started = time.monotonic()
    await room.connect(os.environ["LIVEKIT_URL"], token)
    elapsed_ms = (time.monotonic() - started) * 1000
    await room.disconnect()
    return elapsed_ms


async def main_async(sessions):
    room_name = f"nocap-stress-{int(time.time())}"
    results = await asyncio.gather(
        *(connect_one(i, room_name) for i in range(sessions)),
        return_exceptions=True,
    )
    latencies = [r for r in results if isinstance(r, float)]
    failures = [r for r in results if isinstance(r, BaseException)]
    print(f"sessions={sessions} connected={len(latencies)} failed={len(failures)}")
    if latencies:
        print(f"connect_ms p50={percentile(latencies, 50):.1f} "
              f"p95={percentile(latencies, 95):.1f} max={max(latencies):.1f}")
    for failure in failures:
        print(f"failure: {type(failure).__name__}: {failure}")
    return 0 if not failures else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate configuration without connecting")
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    missing = check_env()
    if missing:
        print(f"Missing environment variables: {', '.join(missing)}")
        return 2
    if args.dry_run:
        print(f"Config OK. Would connect {args.sessions} sessions. "
              "No measurements taken (dry run).")
        return 0
    return asyncio.run(main_async(args.sessions))


if __name__ == "__main__":
    sys.exit(main())
