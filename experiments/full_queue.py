"""Run the complete NQ training and evaluation pipeline in a single process."""

import os
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone

from experiments.full_nq import ROOT, train
from experiments.queue import queue_lock
from src.rag.natural_questions import write_json


def main():
    ROOT.mkdir(exist_ok=True, parents=True)

    def status(stage):
        write_json(
            ROOT / "status.json",
            dict(
                stage=stage, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat()
            ),
        )

    with (
        queue_lock(),
        (ROOT / "run.log").open("a", buffering=1, encoding="utf8") as log,
        redirect_stderr(log),
        redirect_stdout(log),
    ):
        try:
            status("training")
            if not (ROOT / "fit/weights.pt").exists():
                train()
            status("evaluation")
            from experiments.evaluate import evaluate

            evaluate("nq-full")
            status("verification")
            from experiments.full_results import summarize

            summarize()
            status("complete")
        except BaseException:
            traceback.print_exc()
            status("failed")
            raise
        finally:
            if os.name == "nt":
                import winsound

                winsound.MessageBeep()


if __name__ == "__main__":
    main()
