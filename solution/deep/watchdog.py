#!/usr/bin/env python3
"""Watchdog for training runs: kills the deep-learning processes before they take the machine down.

    python3 solution/deep/watchdog.py &                 # system python, standard library only
    python3 solution/deep/watchdog.py --dry-run         # only log what it would do

Every 5 seconds it reads the free RAM (MemAvailable in /proc/meminfo) and each GPU's memory
(nvidia-smi). A line goes to logs/watchdog.log every 30 seconds. If
    free RAM            < --min-ram-gb       (default 20), or
    GPU 0 free memory   < --min-gpu0-free-gb (default 3; GPU 0 drives the desktop), or
    GPU 1 used memory   > --max-gpu1-gb      (default 16)
every process whose command line contains deep/.venv/bin/python gets SIGTERM and, if still alive
10 seconds later, SIGKILL. What was killed and why is logged; the watchdog keeps running.
"""

import argparse
import os
import signal
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "logs", "watchdog.log")
MARKS = ("solution/deep/.venv/bin/python", "deep/.venv/bin/python")


def log(text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except OSError as err:
        print(f"cannot write {LOG}: {err}", flush=True)


def ram_available_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2 ** 20          # kB -> GB
    except (OSError, ValueError):
        pass
    return None


def gpus():
    """{index: (used GB, total GB)}; empty if nvidia-smi fails."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    found = {}
    for line in out.strip().splitlines():
        try:
            index, used, total = (float(x) for x in line.split(","))
        except ValueError:
            continue
        found[int(index)] = (used / 1024, total / 1024)
    return found


def targets():
    """[(pid, command line)] of the deep-learning processes (never this process or its parent)."""
    skip = {os.getpid(), os.getppid()}
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) in skip:
            continue
        try:
            with open(f"/proc/{name}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except OSError:
            continue
        if any(mark in cmd for mark in MARKS) and "watchdog.py" not in cmd:
            found.append((int(name), cmd))
    return found


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"      # a zombie is dead enough
    except (OSError, IndexError):
        return False


def kill_all(reason, dry_run):
    victims = targets()
    if not victims:
        log(f"LIMIT PASSED ({reason}) but no deep/.venv/bin/python process is running: nothing to kill")
        return
    for pid, cmd in victims:
        log(f"{'WOULD KILL' if dry_run else 'KILL (SIGTERM)'} pid {pid} because {reason}: {cmd[:300]}")
    if dry_run:
        return
    for pid, _ in victims:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError as err:
            log(f"SIGTERM to pid {pid} failed: {err}")
    deadline = time.time() + 10
    while time.time() < deadline and any(alive(pid) for pid, _ in victims):
        time.sleep(0.5)
    # workers started in the meantime (a Pool replaces workers that die) are caught here too
    left = [pid for pid, _ in victims if alive(pid)] + [pid for pid, _ in targets()]
    for pid in sorted(set(left)):
        try:
            os.kill(pid, signal.SIGKILL)
            log(f"KILL (SIGKILL) pid {pid}: still alive 10 s after SIGTERM, or started since")
        except OSError as err:
            log(f"SIGKILL to pid {pid} failed: {err}")
    log(f"killed {len(victims)} process(es) because {reason}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-ram-gb", type=float, default=20.0)
    ap.add_argument("--min-gpu0-free-gb", type=float, default=3.0)
    ap.add_argument("--max-gpu1-gb", type=float, default=16.0)
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between checks")
    ap.add_argument("--log-every", type=float, default=30.0, help="seconds between status lines")
    ap.add_argument("--dry-run", action="store_true", help="only log, never kill")
    args = ap.parse_args()
    log(f"watchdog started (pid {os.getpid()}){' DRY RUN' if args.dry_run else ''}: kill deep/.venv/bin/python processes if "
        f"free RAM < {args.min_ram_gb} GB, GPU 0 free < {args.min_gpu0_free_gb} GB or GPU 1 used > {args.max_gpu1_gb} GB")
    last_line = 0.0
    while True:
        try:
            ram, g = ram_available_gb(), gpus()
            reasons = []
            if ram is not None and ram < args.min_ram_gb:
                reasons.append(f"free RAM {ram:.1f} GB < {args.min_ram_gb} GB")
            if 0 in g and g[0][1] - g[0][0] < args.min_gpu0_free_gb:
                reasons.append(f"GPU 0 free memory {g[0][1] - g[0][0]:.1f} GB < {args.min_gpu0_free_gb} GB")
            if 1 in g and g[1][0] > args.max_gpu1_gb:
                reasons.append(f"GPU 1 used memory {g[1][0]:.1f} GB > {args.max_gpu1_gb} GB")
            if reasons or time.time() - last_line >= args.log_every:
                last_line = time.time()
                log(f"free RAM {'?' if ram is None else f'{ram:.1f}'} GB; "
                    + ("; ".join(f"GPU {i} {u:.1f}/{t:.1f} GB used" for i, (u, t) in sorted(g.items())) or "no GPU reading")
                    + f"; {len(targets())} deep process(es)")
            if reasons:
                kill_all(" and ".join(reasons), args.dry_run)
        except Exception as err:                                     # the watchdog itself must not die
            log(f"watchdog error: {type(err).__name__}: {err}")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
