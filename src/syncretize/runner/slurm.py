"""Submit the Runner's jobs to Slurm and ask Slurm which are running.

Every job runs one stage, ``python -m syncretize.runner <stage> run.yaml``,
from a script kept in ``<work_dir>/jobs`` with its log in ``<work_dir>/logs``.
"""

import os
import shlex
import subprocess
import sys
import time

from syncretize.runner.log import log

#: How long (s) to wait before each try at submitting a job: about 40
#: minutes in all (see stages.FINISH_WALLTIME)
SUBMIT_WAITS = (0, 60, 120, 300, 600, 1200)

#: Job states (sacct) in which a job may still be running
RUNNING_STATES = {
    "PENDING",
    "CONFIGURING",
    "RUNNING",
    "COMPLETING",
    "REQUEUED",
    "RESIZING",
    "SUSPENDED",
}


def submit(
    run,
    run_file,
    stage,
    name,
    walltime,
    cores=1,
    memory=None,
    array=None,
    after=None,
    args=(),
):
    """Write a job script running one stage and submit it.

    Args:
        run (dict)
            The run config's Run section.
        run_file (str)
            The run config.
        stage (str)
            The stage the job runs.
        name (str)
            The job's name, also naming its script (<work_dir>/jobs/<name>.sh)
            and log.
        walltime (str)
            The job's time limit.
        cores (int)
            Cores for the job (each array task).
        memory (str)
            The job's memory, or None for Slurm's default.
        array (int)
            Submit an array of this many tasks.
        after (str)
            A job ID to start after, however it ends.
        args (sequence of str)
            More arguments for the stage.

    Returns:
        str
            The job ID.
    """
    work_dir = run["work_dir"]
    for directory in ("jobs", "logs"):
        os.makedirs(os.path.join(work_dir, directory), exist_ok=True)
    log_name = "%x-%A_%a.out" if array else "%x-%j.out"
    options = {
        "job-name": name,
        "output": os.path.join(work_dir, "logs", log_name),
        "chdir": work_dir,
        "time": walltime,
        "cpus-per-task": cores,
        "mem": memory,
        "partition": run["slurm"]["partition"],
        "account": run["slurm"]["account"],
        "array": f"0-{array - 1}" if array else None,
        "dependency": f"afterany:{after}" if after else None,
    }
    command = [sys.executable, "-m", "syncretize.runner", stage, run_file]
    lines = ["#!/bin/bash -l"]
    lines += [
        f"#SBATCH --{key}={value}"
        for key, value in options.items()
        if value is not None
    ]
    lines += [run["environment"], shlex.join([*command, *args])]
    script = os.path.join(work_dir, "jobs", f"{name}.sh")
    with open(script, "w") as file:
        file.write("\n".join(lines) + "\n")

    # Slurm refuses submissions now and then (e.g. "allocation failure"
    # while its allocation check is down), and a finish job that can't
    # submit the next round stops its section, so it asks again for a while
    for n, wait in enumerate(SUBMIT_WAITS):
        time.sleep(wait)
        result = subprocess.run(
            ["sbatch", "--parsable", script], capture_output=True, text=True
        )
        if result.returncode == 0:
            break
        error = (result.stderr or result.stdout).strip()
        if n == len(SUBMIT_WAITS) - 1:
            raise RuntimeError(f"sbatch refused {script}: {error}")
        log.info(
            f"sbatch refused {os.path.basename(script)} ({error}); asking "
            f"again in {SUBMIT_WAITS[n + 1]} s"
        )
    # --parsable prints "<id>" or "<id>;<cluster>"
    job = result.stdout.strip().split(";")[0]
    log.debug(f"Submitted {script} as job {job}")
    return job


def is_running():
    """A function saying whether a queue claim's owner is still running.

    Owners are "<array job>_<task>.<slot>" (see ``Section.submit_round``);
    sacct is asked once per array job. Any other owner (e.g. "local.0") is
    taken to have stopped.

    Returns:
        callable
            Takes an owner and returns a bool.
    """
    running = {}

    def check(owner):
        """Whether an owner's array task is still queued or running.

        Args:
            owner (str)
                The claim's owner, e.g. "12_3.0".

        Returns:
            bool
                True if its task may still be running.
        """
        job = owner.rpartition(".")[0]
        array = job.partition("_")[0]
        if not array.isdigit():
            return False
        if array not in running:
            running[array] = _running_tasks(array)
        return job in running[array]

    return check


def job_running(job):
    """Whether a job (or any task of an array job) is queued or running.

    Args:
        job (str)
            The job's ID.

    Returns:
        bool
            True if sacct says any of its tasks may still be running.
    """
    return bool(_running_tasks(job))


def out_of_memory(owners):
    """The claims' owners whose array task Slurm killed for its memory.

    Args:
        owners (iterable of str)
            Claims' owners, e.g. "12_3.0"; any not in an array job (e.g.
            "local.0") is left out.

    Returns:
        set of str
            Those whose task ended OUT_OF_MEMORY.
    """
    states = {}
    out = set()
    for owner in owners:
        job = owner.rpartition(".")[0]
        array = job.partition("_")[0]
        if not array.isdigit():
            continue
        if array not in states:
            states[array] = _task_states(array)
        if states[array].get(job) == "OUT_OF_MEMORY":
            out.add(owner)
    return out


def _running_tasks(array):
    """The tasks of an array job that may still be running.

    Args:
        array (str)
            The (array) job's ID.

    Returns:
        set of str
            The IDs (e.g. "12_3") of its tasks that sacct says are queued
            or running.
    """
    return {
        job
        for job, state in _task_states(array).items()
        if state in RUNNING_STATES
    }


def _task_states(array):
    """The state of each task of an array job.

    Args:
        array (str)
            The (array) job's ID.

    Returns:
        dict
            Each task's state (e.g. {"12_3": "COMPLETED"}), as sacct gives it
            without who cancelled it.
    """
    result = subprocess.run(
        ["sacct", "-n", "-X", "-P", "-o", "JobID,State", "-j", array],
        capture_output=True,
        text=True,
        check=True,
    )
    states = {}
    for line in result.stdout.splitlines():
        if "|" not in line:
            continue
        job, state = line.split("|")[:2]
        # e.g. "CANCELLED by 123"
        states[job] = state.split(" ")[0]
    return states
