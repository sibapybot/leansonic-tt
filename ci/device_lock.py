"""Exclusive use of the Tenstorrent card for a gate run.

    python ci/device_lock.py [--wait SECONDS] -- COMMAND ...

Takes an flock on ~/.cache/leansonic-tt/device.lock (gate runs queue on it), then waits until no other process
has /dev/tenstorrent/* open (a running server or a user job; tt-smi telemetry, also when started through
uvx / python, is ignored), then runs COMMAND and
exits with its code. Gives up with exit code 75 after --wait seconds.
"""
import argparse
import fcntl
import glob
import os
import subprocess
import sys
import time

IGNORE = {"tt-smi"}


def holders():
    me = os.getpid()
    out = []
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            if os.readlink(fd).startswith("/dev/tenstorrent/"):
                pid = int(fd.split("/")[2])
                if pid != me:
                    comm = open(f"/proc/{pid}/comm").read().strip()
                    argv = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
                    names = {comm} | {os.path.basename(x.decode(errors="replace")) for x in argv[:2]}
                    if not names & IGNORE:
                        out.append((pid, comm))
        except OSError:
            pass
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=int, default=3600)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    lock = os.path.expanduser("~/.cache/leansonic-tt/device.lock")
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    f = open(lock, "w")
    t0 = time.time()
    fcntl.flock(f, fcntl.LOCK_EX)
    said = False
    while True:
        h = holders()
        if not h:
            break
        if time.time() - t0 > a.wait:
            print(f"device busy for {a.wait}s: {h}", flush=True)
            sys.exit(75)
        if not said:
            print(f"waiting for the device: {h}", flush=True)
            said = True
        time.sleep(10)
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
