"""Run the experiment DAG sequentially and notify on process completion."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import urllib.request

from contextlib import contextmanager

from .data import ROOT
from src.rag.natural_questions import write_json


@contextmanager
def queue_lock():
    """Hold an OS lock that is released if the parent process exits."""
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "queue.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            if lock.read(1) == b"":
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stage(name, args, outputs):
    directory = ROOT / "queue"
    directory.mkdir(exist_ok=True, parents=True)
    marker = directory / f"{name}.json"
    if marker.exists() and all(Path(p).is_file() for p in outputs):
        return
    started = time.time()
    log = directory / f"{name}.log"
    with log.open("a", encoding="utf8") as stream:
        stream.write(f"\n{started} {args}\n")
        stream.flush()
        subprocess.run(
            [sys.executable, "-B", *args],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if not all(Path(p).is_file() for p in outputs):
        raise RuntimeError(f"{name} did not produce all expected files")
    write_json(
        marker,
        dict(
            command=args,
            started=started,
            elapsed=time.time() - started,
            log=str(log),
            outputs=list(map(str, outputs)),
        ),
    )


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    directory = ROOT / "queue"
    directory.mkdir(exist_ok=True)
    state = "failed"
    try:
        if not Path("data/nq/pilot.json").exists():
            stage("prepare-nq", ["prepare_nq_pilot.py"], ["data/nq/pilot.json"])
        if not Path("data/wiki/nq-100k/manifest.json").exists():
            stage(
                "index-nq",
                ["prepare_wiki_index.py"],
                ["data/wiki/nq-100k/manifest.json"],
            )
        smoke = Path("data/nq/overfit-convergence-p13.json")
        stage(
            "overfit-convergence",
            [
                "train_nq_smoke.py",
                "--epochs",
                "640",
                "--fixed-batch",
                "--context-format",
                "reference",
                "--selection",
                "configs/nq-overfit.json",
                "--output",
                str(smoke),
            ],
            [smoke],
        )
        evidence = json.loads(smoke.read_text(encoding="utf8"))
        if (
            evidence["after"]["metrics"]["exact_match_count"]
            != evidence["configuration"]["examples"]
            or evidence["after"]["metrics"]["mean_nll"] >= 0.1
        ):
            raise RuntimeError("Overfit check failed")
        stage("benchmark", ["-m", "experiments.benchmark"], [ROOT / "benchmark.json"])
        for split in ("train", "dev"):
            dest = Path(f"data/squad/{split}-v1.1.json")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                partial = dest.with_suffix(".download")
                urllib.request.urlretrieve(
                    f"https://rajpurkar.github.io/SQuAD-explorer/dataset/{dest.name}",
                    partial,
                )
                json.loads(partial.read_text(encoding="utf8"))
                os.replace(partial, dest)
        stage("index", ["-m", "experiments.data"], [ROOT / "squad/manifest.json"])
        for ds in ("nq", "squad"):
            fit = ROOT / ds / "fit"
            stride = json.loads((ROOT / "benchmark.json").read_text())["accumulation"]
            stage(
                ds + "-interrupt",
                ["-m", "experiments.train", ds, "--interrupt-after", str(stride)],
                [fit / "resume.pt"],
            )
            stage(
                ds + "-fit",
                ["-m", "experiments.train", ds],
                [fit / "weights.pt", fit / "curve.json"],
            )
            from .evaluate import VARIANTS

            stage(
                ds + "-eval",
                ["-m", "experiments.evaluate", ds],
                [ROOT / ds / f"{mode}.json" for mode in VARIANTS],
            )
        stage("aggregate", ["-m", "experiments.aggregate"], [ROOT / "results.csv"])
        stage(
            "internals",
            ["-m", "experiments.inspect_model"],
            [ROOT / "internals.png", ROOT / "internals.json", ROOT / "curves.png"],
        )
        stage("capacity", ["-m", "experiments.capacity"], [ROOT / "capacity.json"])
        stage("verify", ["-m", "experiments.verify"], [ROOT / "verification.json"])
        state = "complete"
    except Exception:
        (directory / "failure.log").write_text(traceback.format_exc(), encoding="utf8")
        raise
    finally:
        write_json(directory / "notification.json", dict(state=state, time=time.time()))
        print("P13 queue " + state, flush=True)
        if os.name == "nt":
            import winsound

            winsound.MessageBeep()


if __name__ == "__main__":
    with queue_lock():
        main()
