"""Grade a pass with the benchmark's own grader and keep the judge's token usage with the pass.

    python runs/judge_with_usage.py <the arguments of python -m eval.runner>

Runs `python -m eval.runner` with the same arguments, in this process. The grader writes the judge's usage for the
sweep (the API's own token counts, per model) with token_usage.write_stage_usage, normally to token_usage/eval/ in
the working directory, where records of passes graded at the same time would mix. Here that record goes to
<--results-root>/judge_usage/eval/ instead. Nothing else changes; the grader reads its credentials with its own loader.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main(argv: list[str]) -> None:
    if "--results-root" not in argv:
        sys.exit("pass --results-root, as to python -m eval.runner")
    root = Path(argv[argv.index("--results-root") + 1])
    sys.path.insert(0, str(Path.cwd()))  # the benchmark checkout, as python -m does
    from abstention_factory.src.utils import token_usage

    token_usage.USAGE_DIR = root / "judge_usage"
    sys.argv = ["eval.runner", *argv]
    runpy.run_module("eval.runner", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main(sys.argv[1:])
