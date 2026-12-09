#!/usr/bin/env python3
"""Check this host's kernel journal over a workload interval on Linux."""

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from mes_kernel_health import FAULT, hardware_faults


STATE = "mes-watch.json"
STOP = "HARDWARE_STOP.json"
READ_ERRORS = (OSError, KeyError, TypeError, ValueError, OverflowError)
LOSS = re.compile(
    r"\b\d+ (?:callbacks|messages) suppressed\b|\bmissed \d+ kernel messages\b|"
    r"\b(?:printk|kmsg)\b.*\b(?:dropped|lost|overrun)\b",
    re.I,
)


def current_boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip().replace("-", "")


def journal_rows(boot, *options, use_sudo=False):
    command = ["journalctl", "--system", "--boot=" + boot, "-k", "--no-pager",
               "--all", "-o", "json", *options]
    if use_sudo:
        command = ["sudo", "-n", "--", *command]
    # Drain stderr independently even when processing long journal windows.
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors,
                              env={**os.environ, "LC_ALL": "C"}) as process:
            try:
                for raw in process.stdout:
                    if raw.strip():
                        yield json.loads(raw)
            finally:
                process.stdout.close()
            status = process.wait()
            errors.seek(0)
            diagnostic = errors.read().decode(errors="replace").strip()
            if status or diagnostic:
                raise OSError(f"journalctl ({status}): {diagnostic or 'read failed'}")


def write_json(path, value):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def journal_line(row, boot):
    if (not isinstance(row, dict) or row.get("_BOOT_ID") != boot or
            not isinstance(row.get("__CURSOR"), str) or not row["__CURSOR"]):
        raise ValueError("Invalid kernel journal entry or boot ID")
    message = row.get("MESSAGE")
    if isinstance(message, list):
        message = bytes(message).decode("utf-8", errors="replace")
    if not isinstance(message, str):
        raise ValueError("Kernel message unavailable")
    timestamp = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(
        microseconds=int(row["__REALTIME_TIMESTAMP"]))
    return timestamp.isoformat(timespec="microseconds") + " " + message


def begin(folder, use_sudo):
    if any((folder / name).exists() for name in (STATE, STOP, "mes-retries.log")):
        raise ValueError("MES evidence already exists; use a new directory for a new run")
    boot = current_boot()
    rows = list(journal_rows(boot, "-n", "1", use_sudo=use_sudo))
    if len(rows) != 1:
        raise ValueError("No accessible kernel journal baseline")
    journal_line(rows[0], boot)
    cursor = rows[0]["__CURSOR"]
    write_json(folder / STATE, {"boot_id": boot, "start_cursor": cursor, "cursor": cursor})
    print("Kernel journal checkpoint recorded. Start the workload.")
    return 0


def check(folder, use_sudo):
    stop = folder / STOP
    if stop.exists():
        for line in json.loads(stop.read_text(encoding="utf-8")):
            print(line, file=sys.stderr)
        return 1

    state = json.loads((folder / STATE).read_text(encoding="utf-8"))
    boot = current_boot()
    if state["boot_id"] != boot:
        raise ValueError("Host rebooted after the checkpoint")
    cursor = state["cursor"]
    records = []
    loss = None
    try:
        with closing(journal_rows(boot, "--cursor", cursor, use_sudo=use_sudo)) as rows:
            anchor = next(rows, None)
            if not isinstance(anchor, dict) or anchor.get("__CURSOR") != cursor:
                raise ValueError("Checkpoint is no longer present in the kernel journal")
            journal_line(anchor, boot)
            for row in rows:
                line = journal_line(row, boot)
                if LOSS.search(line):
                    loss = f"Journal reports possible message loss: {line}"
                if FAULT.search(line):
                    records.append(line)
                cursor = row["__CURSOR"]
    except READ_ERRORS as error:
        loss = str(error)

    faults = hardware_faults("\n".join(records), folder)
    if faults:
        write_json(stop, faults)
        if loss is not None:
            print(f"Incomplete journal coverage: {loss}", file=sys.stderr)
        for line in faults:
            print(line, file=sys.stderr)
        return 1
    if loss is not None:
        raise ValueError(loss)

    if cursor != state["cursor"]:
        state["cursor"] = cursor
        write_json(folder / STATE, state)
    print(f"Scan complete. Successful retry records in this interval: {len(records)}.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sudo", action="store_true",
                        help="read the kernel journal with sudo -n; defaults to current access")
    parser.add_argument("action", choices=("begin", "check"))
    parser.add_argument("run_dir", type=Path, help="dedicated local evidence directory")
    args = parser.parse_args(argv)
    try:
        if args.action == "begin":
            args.run_dir.mkdir(parents=True, exist_ok=True)
        # Serialize monitor instances for this run, including initialization.
        directory = os.open(args.run_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            action = begin if args.action == "begin" else check
            return action(args.run_dir, args.sudo)
        finally:
            os.close(directory)
    except READ_ERRORS as error:
        print(f"Incomplete MES check: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
