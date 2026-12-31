import signal
import sys
import traceback
from contextlib import ExitStack

from . import jobs


def execute(job):
    kind = job.data["kind"]
    if kind == "evaluation":
        from .evaluation import execute as evaluate

        evaluate(job)
        return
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


def wait_for_compute(job, locks):
    """Join the OS lock queue instead of racing other workers between polls."""

    # This runs only in the worker subprocess on POSIX. While flock blocks,
    # check for cancellation at the same cadence as the original polling loop.
    def check_request(*_):
        job.check()

    job.check()
    previous = signal.signal(signal.SIGALRM, check_request)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.25, 0.25)
        locks.enter_context(jobs.compute())
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    job.check()


def run(run_id):
    root = jobs.directory(run_id)
    with jobs.lock(root / "lease"):
        job = jobs.Job(root)
        if job.data["status"] != "queued":
            return
        try:
            with ExitStack() as locks:
                wait_for_compute(job, locks)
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
