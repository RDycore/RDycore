#!/usr/bin/env python3
"""PETSc-style output verification runner and floating-point diff tool for RDycore.

Modeled on PETSc's test harness (gmakegentest.py + petscdiff):
  1. Executes a test command in a specified working directory.
  2. Captures stdout/stderr, checks the exit code, and optionally filters stdout
     by regex (e.g., to keep only deterministic monitor/verification lines).
  3. Compares filtered stdout against a blessed reference file `output/<name>.out`:
     - Exact text match by default.
     - Token-level floating-point comparison when `--rtol` or `--atol` is non-zero.
  4. When `RDY_TEST_REPLACE=1` or `REPLACE=1` is set in the environment (or
     `--replace` is passed on the command line), overwrites the reference file
     with the new output, just like `make test REPLACE=1` in PETSc.
"""

import argparse
import difflib
import math
import os
import re
import subprocess
import sys

# Matches floating-point numbers (including scientific notation like 1.23e-04)
_FLOAT_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])"
)


def _filter_lines(text: str, keep_regex: str | None, drop_regex: str | None) -> list[str]:
    lines = text.splitlines()
    if keep_regex:
        pat = re.compile(keep_regex)
        lines = [ln for ln in lines if pat.search(ln)]
    if drop_regex:
        pat = re.compile(drop_regex)
        lines = [ln for ln in lines if not pat.search(ln)]
    return [ln.rstrip() for ln in lines]


def _lines_match_numeric(expected: str, actual: str, rtol: float, atol: float) -> tuple[bool, str]:
    if expected == actual:
        return True, ""
    if rtol == 0.0 and atol == 0.0:
        return False, "exact text mismatch"

    exp_parts = _FLOAT_RE.split(expected)
    act_parts = _FLOAT_RE.split(actual)
    if len(exp_parts) != len(act_parts):
        return False, "line structure mismatch"

    for idx, (ep, ap) in enumerate(zip(exp_parts, act_parts)):
        if idx % 2 == 0:
            # Non-numeric text segment
            if ep != ap:
                return False, f"text mismatch: {ep!r} != {ap!r}"
        else:
            # Numeric token: if both look like integers without '.' or 'e'/'E', compare exactly
            is_int_e = "." not in ep and "e" not in ep.lower()
            is_int_a = "." not in ap and "e" not in ap.lower()
            if is_int_e and is_int_a:
                if int(ep) != int(ap):
                    return False, f"integer mismatch: {ep} != {ap}"
            else:
                ve = float(ep)
                va = float(ap)
                diff = abs(va - ve)
                scale = max(abs(ve), abs(va))
                tol = atol + rtol * scale
                if math.isnan(ve) or math.isnan(va) or diff > tol:
                    rel = diff / scale if scale > 0.0 else diff
                    return (
                        False,
                        f"numeric mismatch: expected {ep}, got {ap} "
                        f"(|diff|={diff:.3e}, rel={rel:.3e}, tol={tol:.3e})",
                    )
    return True, ""


def compare_outputs(
    expected_lines: list[str],
    actual_lines: list[str],
    ref_path: str,
    rtol: float,
    atol: float,
) -> tuple[bool, str]:
    if len(expected_lines) != len(actual_lines):
        diff = "\n".join(
            difflib.unified_diff(
                expected_lines,
                actual_lines,
                fromfile=f"expected ({ref_path})",
                tofile="actual (stdout)",
                lineterm="",
            )
        )
        return (
            False,
            f"Line count mismatch (expected {len(expected_lines)}, got {len(actual_lines)}):\n{diff}",
        )

    mismatches = []
    for line_no, (exp, act) in enumerate(zip(expected_lines, actual_lines), start=1):
        ok, reason = _lines_match_numeric(exp, act, rtol, atol)
        if not ok:
            mismatches.append(
                f"Line {line_no} ({reason}):\n  expected: {exp}\n  actual  : {act}"
            )

    if mismatches:
        diff = "\n".join(
            difflib.unified_diff(
                expected_lines,
                actual_lines,
                fromfile=f"expected ({ref_path})",
                tofile="actual (stdout)",
                lineterm="",
            )
        )
        detail = "\n".join(mismatches[:10])
        return False, f"{detail}\n\nUnified diff:\n{diff}"

    return True, ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Path to reference .out file")
    parser.add_argument("--workdir", default=".", help="Working directory for the command")
    parser.add_argument("--rtol", type=float, default=0.0, help="Relative float tolerance")
    parser.add_argument("--atol", type=float, default=0.0, help="Absolute float tolerance")
    parser.add_argument("--keep-regex", default=None, help="Keep only stdout lines matching regex")
    parser.add_argument("--drop-regex", default=None, help="Drop stdout lines matching regex")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Overwrite reference .out file with actual output",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command and arguments to run")
    args = parser.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        sys.stderr.write("rdy_diff.py: error: no command specified after '--'\n")
        return 2

    os.makedirs(args.workdir, exist_ok=True)
    proc = subprocess.run(
        cmd,
        cwd=args.workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(
            f"rdy_diff.py: command failed with exit code {proc.returncode}:\n"
            f"  command: {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}\n"
        )
        return proc.returncode

    actual_lines = _filter_lines(proc.stdout, args.keep_regex, args.drop_regex)
    replace_env = os.environ.get("RDY_TEST_REPLACE", "0") == "1" or os.environ.get("REPLACE", "0") == "1"

    if args.replace or replace_env:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            for ln in actual_lines:
                f.write(ln + "\n")
        print(f"[REPLACED] {args.output} ({len(actual_lines)} lines)")
        return 0

    if not os.path.isfile(args.output):
        sys.stderr.write(
            f"rdy_diff.py: missing reference output file: {args.output}\n"
            f"  Run with RDY_TEST_REPLACE=1 (or REPLACE=1) to generate it.\n"
            f"--- actual filtered stdout ---\n" + "\n".join(actual_lines) + "\n"
        )
        return 1

    with open(args.output, "r", encoding="utf-8") as f:
        expected_lines = [ln.rstrip() for ln in f.read().splitlines()]

    ok, report = compare_outputs(expected_lines, actual_lines, args.output, args.rtol, args.atol)
    if not ok:
        sys.stderr.write(
            f"rdy_diff.py: output verification FAILED against {args.output}\n"
            f"  (run with RDY_TEST_REPLACE=1 to update reference output if intentional)\n"
            f"{report}\n"
        )
        return 1

    print(f"[OK] {os.path.basename(args.output)} ({len(actual_lines)} lines verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
