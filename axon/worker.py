import sys
import time
import traceback
from contextlib import ExitStack

from . import jobs, paths


def execute(job):
    kind = job.data["kind"]
    if kind == "merge":
        from .merge import execute as materialize

        materialize(job)
        return
    if kind == "download":
        from .hub import download

        download(job)
        return
    from .pipeline import compare_prompt, experiment

    if kind == "experiment":
        experiment(job)
    else:
        compare_prompt(job)


def run(run_id):
    root = jobs.directory(run_id)
    with jobs.lock(root / "lease"):
        job = jobs.Job(root)
        if job.data["status"] != "queued":
            return
        try:
            with ExitStack() as locks:
                while True:
                    job.check()
                    try:
                        locks.enter_context(jobs.lock(paths.HOME / "compute.lock", False))
                    except BlockingIOError:
                        time.sleep(0.25)
                    else:
                        break
                job.data.update(status="running", started=jobs.now())
                job.update("start", 0.01, "Starting local worker")
                execute(job)
                job.update("complete", 1.0, "Completed", status="completed")
        except jobs.Cancelled:
            job.data.update(status="cancelled", message="Cancelled. Checkpoints saved")
        except Exception as exc:
            traceback.print_exc()
            job.data.update(
                status="failed", message="Run failed", error=str(exc)[:800] or type(exc).__name__
            )
        finally:
            job.data["finished"] = jobs.now()
            jobs.persist(root, job.data)


if __name__ == "__main__":
    run(sys.argv[1])
