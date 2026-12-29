'''
One-shot screenshot capture worker (subprocess isolation).

Run by SnapshotEngine on low-memory hosts: the parent bot process
never launches Chromium itself, so Chromium/driver memory spikes (and
any OOM kill) hit only this short-lived subprocess, which exits after
writing the JPEG and returns all memory to the OS. The parent then
starts the next image with a clean slate.
'''

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

# The worker IS the subprocess: capture in-process here.
os.environ['SIRCHATALOT_CAPTURE_SUBPROCESS'] = '0'


async def _run(args) -> int:
    from sirchatalot.payment_screenshot import SnapshotEngine

    html = Path(args.html_file).read_text(encoding='utf-8')
    overlay = None
    if args.overlay_raw:
        meta = {}
        if args.overlay_meta:
            try:
                meta = json.loads(
                    Path(args.overlay_meta).read_text(encoding='utf-8'))
            except Exception:
                meta = {}
        meta['raw'] = Path(args.overlay_raw).read_bytes()
        overlay = meta
    engine = SnapshotEngine()
    try:
        data = await engine.capture(
            html, Path(args.template), overlay=overlay)
    finally:
        await engine.close()
    Path(args.out).write_bytes(data)
    try:
        import resource
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f'worker peak RSS MB: {peak_kb // 1024}', file=sys.stderr)
    except Exception:
        pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--html-file', required=True)
    parser.add_argument('--template', required=True)
    parser.add_argument('--overlay-raw', default='')
    parser.add_argument('--overlay-meta', default='')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    try:
        return asyncio.run(_run(args))
    except Exception as exc:  # surfaced to parent via stderr + exit code
        print(f'capture worker failed: {type(exc).__name__}: {exc}',
              file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
