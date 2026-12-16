"""Agent evaluation.

  uv run python -m evals check                       check the task file (free)
  uv run python -m evals run --label baseline        run every task 3 times
  uv run python -m evals run --label try --limit 5 --trials 1
  uv run python -m evals judge --label baseline      add the groundedness score
  uv run python -m evals cache                       does the cache mix up questions?
  uv run python -m evals report                      rebuild evals/RESULTS.md

Local mode: stop the Streamlit app first. Only one program can open the
on-disk vector store.
"""

import argparse
import logging
import re
import sys
from collections import Counter

from evals import dataset, report, runner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    run = commands.add_parser("run")
    run.add_argument("--label", required=True, help="a name for this run, such as baseline")
    run.add_argument("--trials", type=int, default=3, help="runs per task (default 3)")
    run.add_argument("--limit", type=int, help="only the first N tasks")
    run.add_argument("--split", choices=("dev", "test"), help="only this half of the tasks")
    run.add_argument("--fresh", action="store_true", help="throw away an unfinished run with this label")
    judge = commands.add_parser("judge")
    judge.add_argument("--label", required=True)
    commands.add_parser("cache")
    commands.add_parser("report")
    args = parser.parse_args()

    if getattr(args, "label", None) and not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("--label can only use letters, digits, - and _")

    if args.command == "check":
        tasks = dataset.load()
        print(f"{len(tasks)} tasks are valid:", ", ".join(f"{n} {k}" for k, n in Counter(t["kind"] for t in tasks).items()))
    elif args.command == "run":
        logging.basicConfig(level=logging.WARNING)
        runner.use_eval_database()
        from evals.subject import Subject

        tasks = [t for t in dataset.load() if args.split in (None, t["split"])][: args.limit]
        try:
            path = runner.run(Subject(), args.label, args.trials, tasks, args.fresh)
        except runner.Stopped as stop:
            print(f"\nStopped: {stop}")
            return 1
        print(f"\nSaved {path.relative_to(runner.HERE.parent)}. Next: uv run python -m evals report")
    elif args.command == "judge":
        from evals.judge import add_groundedness

        print(f"Judged {add_groundedness(runner.RESULTS / f'{args.label}.json')} answers.")
    elif args.command == "cache":
        from evals import cache_check

        result = cache_check.main()
        print(f"Wrong hits: {len(result['wrong_hits'])} of {result['different_pairs']} different pairs")
        for score, first, second in result["wrong_hits"]:
            print(f"  {score:.3f}  {first}  /  {second}")
        print(f"Correct hits: {result['correct_hits']} of {result['same_pairs']} same-meaning pairs")
        print(f"By similarity alone: {len(result['wrong_hits_by_similarity_alone'])} wrong, "
              f"{result['correct_hits_by_similarity_alone']} correct")
        print(f"Threshold {result['threshold']}; the most alike different pair scores {result['most_alike_different_pair']}")
    else:
        print(f"Wrote {report.write().relative_to(runner.HERE.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
