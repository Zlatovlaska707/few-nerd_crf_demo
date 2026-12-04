"""Command-line entry point for the Few-NERD demonstration."""

import runpy
import sys
from pathlib import Path


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "predict", "test"):
        raise SystemExit("Usage: python run.py {train|predict|test} [options]")

    command = sys.argv.pop(1)
    sys.dont_write_bytecode = True
    if command == "test":
        tests = Path(__file__).resolve().parent / "tests"
        sys.argv[1:] = ["discover", "-s", str(tests), "-v"]
        runpy.run_module("unittest", run_name="__main__")
    else:
        runpy.run_module(f"ner_course.{command}", run_name="__main__")


if __name__ == "__main__":
    main()
