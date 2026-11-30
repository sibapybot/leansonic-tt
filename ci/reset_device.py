"""Reset the Tenstorrent card after a failed device gate, so one hang does not fail every later job.

    python ci/reset_device.py

Does nothing when another process (a server, a user job; tt-smi telemetry excepted) has the card open: never
reset a card someone else is using. Otherwise runs `tt-smi -r 0` twice, 15 s apart (TT_SMI, else
`uvx tt-smi@latest`). Exit code 0 also when skipped; the gate's own failure is what fails the job.
"""
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from device_lock import holders  # noqa: E402


def main():
    h = holders()
    if h:
        print(f"card in use by {h}: not resetting")
        return
    cmd = shlex.split(os.environ.get("TT_SMI") or "uvx tt-smi@latest") + ["-r", "0"]
    for k in (1, 2):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        print(f"reset {k}/2: {' '.join(cmd)} -> rc {r.returncode}", flush=True)
        time.sleep(15)


if __name__ == "__main__":
    main()
