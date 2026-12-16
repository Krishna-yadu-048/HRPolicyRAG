"""Run every task several times and save the result.

Each finished run is written to evals/.partial/ straight away. If a rate
limit stops you, run the same command again and it carries on.
"""

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from evals import checks, dataset

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PARTIAL = HERE / ".partial"
_WAITS = (20, 60, 120)  # seconds, after a rate limit


class Stopped(Exception):
    """The run can't go on now, but can be resumed."""


def use_eval_database() -> None:
    """Evals wipe the records before every task, so they always get a database
    of their own. Call before anything opens the HR database."""
    from hr_assistant import clock, config

    os.makedirs(config.LOCAL_DIR, exist_ok=True)
    path = os.path.abspath(os.path.join(config.LOCAL_DIR, "eval.db")).replace("\\", "/")
    os.environ["DATABASE_URL"] = f"sqlite:///{path}"
    os.environ["STATE_DB"] = os.path.join(config.LOCAL_DIR, "eval-state.db")
    os.environ["HR_TODAY"] = clock.DEMO_TODAY.isoformat()


def _git(*args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, cwd=HERE)
    return done.stdout.strip()


def settings() -> dict:
    """Everything that could change the numbers."""
    from hr_assistant import clock, config, prompts

    return {
        "commit": _git("rev-parse", "--short", "HEAD") or "unknown",
        "uncommitted_code": bool(_git("status", "--porcelain", "--", "../hr_assistant", "../data", "tasks.json")),
        "model": config.active_model_name(),
        "mode": config.APP_MODE,
        "guardrail": config.GUARDRAIL_PROVIDER,
        "prompt": prompts.VERSION,
        "tasks": dataset.fingerprint(),
        "today": clock.today().isoformat(),
    }


def _is_rate_limit(error: Exception) -> bool:
    text = f"{type(error).__name__} {error}".lower()
    return any(word in text for word in ("ratelimit", "rate limit", "429", "resource_exhausted", "no deployments available"))


def _run_once(subject, task: dict) -> dict:
    for wait in (*_WAITS, None):
        started = time.perf_counter()
        try:
            run = subject.run(task)
            return run | {"seconds": round(time.perf_counter() - started, 2)}
        except Exception as error:
            if not _is_rate_limit(error):
                raise
            if wait is None:
                raise Stopped(f"Still rate limited after {sum(_WAITS)} seconds.") from error
            print(f"    rate limited, waiting {wait} s")
            time.sleep(wait)


def run(subject, label: str, trials: int = 3, tasks: list[dict] | None = None, fresh: bool = False, info: dict | None = None) -> Path:
    """Returns the saved result file. `subject` needs run(task) -> dict."""
    tasks = tasks if tasks is not None else dataset.load()
    info = (info or settings()) | {"trials": trials, "task_count": len(tasks)}
    PARTIAL.mkdir(exist_ok=True)
    partial = PARTIAL / f"{label}.jsonl"
    if fresh:
        partial.unlink(missing_ok=True)

    done = []
    if partial.exists():
        first, *rest = partial.read_text(encoding="utf-8").splitlines()
        if json.loads(first) != info:
            raise ValueError(f"The unfinished run '{label}' used other settings or code. Add --fresh to start again.")
        done = [json.loads(line) for line in rest]
        print(f"Resuming '{label}': {len(done)} runs already done.")
    else:
        partial.write_text(json.dumps(info) + "\n", encoding="utf-8")

    finished = {(r["task"], r["trial"]) for r in done}
    total = len(tasks) * trials
    errors = 0
    for trial in range(1, trials + 1):
        for task in tasks:
            if (task["id"], trial) in finished:
                continue
            try:
                result = _run_once(subject, task)
                errors = 0
            except Stopped as stop:
                raise Stopped(f"{stop} {len(done)} of {total} runs are saved. Run the same command later to continue.") from stop
            except Exception as error:  # noqa: BLE001 — a crash is a failed run, not the end of the eval
                errors += 1
                if errors == 3:
                    raise Stopped(f"Three runs in a row crashed. Last error: {type(error).__name__}: {error}") from error
                result = {"answers": [], "calls": [], "evidence": [], "tokens_in": 0, "tokens_out": 0, "seconds": 0.0,
                          "crash": f"{type(error).__name__}: {error}"[:300]}
            if "crash" in result:
                scored = {"success": False, "tools_ok": False, "facts_ok": False, "leaked": False, "unapproved": False,
                          "problems": [f"crashed: {result['crash']}"]}
            else:
                scored = checks.score(task, result)
            record = {"task": task["id"], "kind": task["kind"], "split": task["split"], "trial": trial, **scored, **result}
            done.append(record)
            with partial.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            mark = "pass" if record["success"] else "FAIL"
            print(f"[{len(done)}/{total}] {mark} {task['id']}" + ("" if record["success"] else f"  ({'; '.join(record['problems'])[:110]})"))

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{label}.json"
    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.write_text(
        json.dumps({"label": label, "finished_at": finished_at, "settings": info, "runs": done}, indent=1, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    partial.unlink()
    return path
