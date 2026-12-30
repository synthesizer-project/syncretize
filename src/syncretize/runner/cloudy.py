"""The Cloudy workers: claim models from the queue and run them.

A model ``<i>_<j>`` is the Cloudy input ``<cloudy_dir>/<i>/<j>.in``. A worker
runs a few models at once (Cloudy is single-threaded), each in its own loop
that claims models, runs them and records how they went, until the queue is
empty or the worker's time is nearly up.

Each worker appends a line to its record file (JSON lines) for every model
it runs; the finish stage gathers these into the run's models.json.
"""

import glob
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import yaml

from syncretize.runner.log import duration, log
from syncretize.runner.queue import Queue

#: libyaml's loader where PyYAML has it (ten times faster than its own)
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

#: The zone limit written for models with cosmic rays and an electron
#: fraction stop (see ``syncretize.cloudy.cloudy23.DEFAULT_NEND``); removing
#: it gives a model Cloudy's own limit of 1400 zones
DEFAULT_NEND_LINE = "set nend 600\n"

#: A worker claims a model only if, before it stops its runs, it has this
#: many times its longest run so far
CLAIM_TIME_FACTOR = 1.5


def work(
    queue_dir,
    cloudy_dir,
    executable,
    job,
    slots,
    claim,
    extensions,
    max_retries,
    record_file,
    deadline=None,
    stop_at=None,
):
    """Run models from the queue until it is empty or the deadline passes.

    No model is claimed after the deadline, nor when the time left before
    ``stop_at`` is under ``CLAIM_TIME_FACTOR`` times the longest run this
    worker has had, so models that likely won't finish aren't started (the
    rest of a claim of several are put back unrun then too). A
    model still running at ``stop_at`` is stopped and put back in the queue
    without counting an attempt: running out of time isn't a failure, the
    time limit is too short (see ``Section.finish``). A failed model goes
    straight back in the queue while it has retries left, so it can run
    again in this round. A model that couldn't be run (Python raised, or
    Cloudy was killed from outside, e.g. out of memory) isn't a failure of
    its physics either: it is put back without counting an attempt, and
    that loop stops, so a broken set-up doesn't churn through the queue.

    Args:
        queue_dir (str)
            The queue's directory.
        cloudy_dir (str)
            The directory holding the Cloudy inputs.
        executable (str)
            The Cloudy build directory, holding source/cloudy.exe and
            data/.
        job (str)
            This worker's name; loop n claims models as "<job>.<n>".
        slots (int)
            Models to run at once.
        claim (int)
            Models each loop takes from the queue at a time.
        extensions (list of str)
            The output files a model must write (see
            ``create_synthesizer_grid.required_extensions``).
        max_retries (int)
            How many times a failed model is run again.
        record_file (str)
            The JSON lines file this worker records its models in.
        deadline (float)
            The ``time.monotonic()`` after which no model is claimed, or
            None to run until the queue is empty.
        stop_at (float)
            The ``time.monotonic()`` at which running models are stopped, or
            None.

    Returns:
        list of dict
            The records of the models this worker ran.
    """
    queue = Queue(queue_dir)
    os.makedirs(os.path.dirname(record_file), exist_ok=True)
    lock = threading.Lock()
    records = []

    def time_to_claim():
        """Whether there is still time to claim and run another model.

        Not past the deadline, and (with a time limit) the time left is at
        least ``CLAIM_TIME_FACTOR`` times the longest run so far.

        Returns:
            bool
                True if another model may be claimed.
        """
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            return False
        longest = max((r["seconds"] for r in records), default=0)
        if stop_at is not None and stop_at - now < CLAIM_TIME_FACTOR * longest:
            log.debug(
                f"Not claiming: {duration(stop_at - now)} left, under "
                f"{CLAIM_TIME_FACTOR} x the longest run ({duration(longest)})"
            )
            return False
        return True

    def loop(slot):
        """Claim and run models, one at a time, until time or models run out.

        Each model's outcome goes back to the queue and is recorded in
        ``record_file`` and ``records``.

        Args:
            slot (int)
                This loop's number, which names its claims "<job>.<slot>".
        """
        owner = f"{job}.{slot}"
        while time_to_claim():
            models = queue.claim(owner, claim)
            if not models:
                return
            for n, model in enumerate(models):
                # A claim of several is checked once, so the time is checked
                # again before each of its models; those left go back unrun
                # rather than start too late to finish
                if n and not time_to_claim():
                    for left in models[n:]:
                        queue.release(left, owner)
                    return
                started = datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                )
                start = time.monotonic()
                try:
                    result, outcome, reason, reruns = run_model(
                        cloudy_dir, model, executable, extensions, stop_at
                    )
                except Exception as error:
                    # Not the model's failure: put back (not left claimed,
                    # which the finish job would take as out of time)
                    result, outcome, reruns = "error", None, []
                    reason = f"couldn't run it: {error!r}"
                attempts, requeued = None, False
                if result == "done":
                    queue.done(model, owner)
                elif result in ("stopped", "error"):
                    queue.release(model, owner)
                    requeued = True
                else:
                    attempts = queue.fail(model, owner, max_retries)
                    requeued = attempts <= max_retries
                record = {
                    "model": model,
                    "owner": owner,
                    "result": result,
                    "outcome": outcome,
                    "reason": reason,
                    "reruns": reruns,
                    "attempt": attempts,
                    "requeued": requeued,
                    "started": started,
                    "seconds": round(time.monotonic() - start, 1),
                    **model_details(cloudy_dir, model),
                }
                with lock:
                    with open(record_file, "a") as file:
                        file.write(json.dumps(record) + "\n")
                    records.append(record)
                    # The job log only: run.log gets the round's summary
                    log.debug(_describe(record))
                if result == "error":
                    log.warning(f"Stopping {owner}: {_describe(record)}")
                    for left in models[n + 1 :]:
                        queue.release(left, owner)
                    return

    with ThreadPoolExecutor(slots) as pool:
        # result() raises any loop's error here
        for future in [pool.submit(loop, slot) for slot in range(slots)]:
            future.result()
    return records


def model_details(cloudy_dir, model):
    """What a model's files say about it, for its record.

    Args:
        cloudy_dir (str)
            The directory holding the Cloudy inputs.
        model (str)
            The model, e.g. "3_12".

    Returns:
        dict
            "iterations" (how many Cloudy iterations it reached, or None)
            and "ionisation_parameter" (as written into its input, or None).
    """
    return {
        "iterations": iteration(model_path(cloudy_dir, model))[0],
        "ionisation_parameter": ionisation_parameter(cloudy_dir, model),
    }


def ionisation_parameter(cloudy_dir, model):
    """A model's ionisation parameter, as written into its input's .yaml.

    Args:
        cloudy_dir (str)
            The directory holding the Cloudy inputs.
        model (str)
            The model, e.g. "3_12".

    Returns:
        float
            Its ionisation parameter, or None if it can't be read.
    """
    try:
        with open(model_path(cloudy_dir, model) + ".yaml") as file:
            value = (yaml.load(file, Loader=YAML_LOADER) or {}).get(
                "ionisation_parameter"
            )
        return None if value is None else float(value)
    except (OSError, yaml.YAMLError, TypeError, ValueError):
        return None


def model_path(cloudy_dir, model):
    """A model's files, <cloudy_dir>/<i>/<j> (add .in, .out, ...).

    Args:
        cloudy_dir (str)
            The directory holding the Cloudy inputs.
        model (str)
            The model, e.g. "3_12".

    Returns:
        str
            The path of its files, without an extension.
    """
    incident_index, photoionisation_index = model.split("_")
    return os.path.join(cloudy_dir, incident_index, photoionisation_index)


#: Cloudy's iteration markers in its .out, e.g. "Start Iteration Number 3"
#: and "Iteration 2 of 10"
ITERATION = re.compile(rb"Iteration (?:Number )?(\d+)(?: of (\d+))?")


def read_tail(path, size=65536):
    """The end of a file, without reading the rest (a .out can be large).

    Args:
        path (str)
            The file.
        size (int)
            How much of its end to read (bytes).

    Returns:
        bytes
            Its last ``size`` bytes (all of it, if it is smaller); the first
            line may be cut short.
    """
    with open(path, "rb") as file:
        file.seek(0, os.SEEK_END)
        file.seek(max(0, file.tell() - size))
        return file.read()


def iteration(path, size=65536):
    """The iteration a Cloudy run (path without .out) has reached.

    Args:
        path (str)
            The run's files, without the .out.
        size (int)
            How much of the end of its .out to read (bytes).

    Returns:
        (int, int)
            The iteration and the most it may take, either None when the
            .out doesn't say (e.g. it has none yet).
    """
    try:
        matches = ITERATION.findall(read_tail(path + ".out", size))
    except OSError:
        return None, None
    if not matches:
        return None, None
    most = next((int(m[1]) for m in reversed(matches) if m[1]), None)
    return int(matches[-1][0]), most


def cosmic_ray_stop(floor, stop_efrac):
    """Get the electron fraction stop of a model with cosmic rays.

    Cosmic rays alone hold warm gas at the electron fraction ``floor``. A
    stop below that is never met: Cloudy runs on through the ambient gas
    beyond the nebula to its zone limit. So the stop is raised to the
    electron fraction at which the star ionises hydrogen as fast as the
    cosmic rays do, where the nebula gives way to the ambient gas. In
    ionisation balance x^2 / (1 - x) is proportional to the ionisation
    rate, so that is the x at twice the floor's x^2 / (1 - x).

    Args:
        floor (float)
            The electron fraction (n_e / n_H) cosmic rays alone sustain.
        stop_efrac (float)
            The model's own stop, as Cloudy's ``stop efrac`` reads it: a
            log when zero or below, linear otherwise.

    Returns:
        float
            The log10 electron fraction to stop at: the model's own stop,
            or the raised one when that is higher.
    """
    rate = 2 * floor**2 / (1 - floor)
    equal = (-rate + (rate * rate + 4 * rate) ** 0.5) / 2
    asked = 10**stop_efrac if stop_efrac <= 0 else stop_efrac
    return math.log10(max(asked, equal))


def last_electron_fraction(directory, name):
    """Read the electron fraction of the last zone of a Cloudy run.

    Args:
        directory (str)
            The directory holding the run.
        name (str)
            The run's input, without its extension.

    Returns:
        float
            The electron fraction (n_e / n_H), or None when the run wrote
            no overview.
    """
    # The overview's last zone: depth, Te, Htot, hden, eden, ...
    try:
        with open(os.path.join(directory, name + ".ovr")) as file:
            zone = file.read().split("\n")[-2].split("\t")
        return float(zone[4]) / float(zone[3])
    except (OSError, IndexError, ValueError):
        return None


def set_stop(directory, name, floor):
    """Rewrite a model's electron fraction stop above a floor.

    Args:
        directory (str)
            The directory holding the model's input.
        name (str)
            The model's input, without its extension.
        floor (float)
            The electron fraction (n_e / n_H) the gas beyond the nebula
            keeps (see ``cosmic_ray_stop``).
    """
    path = os.path.join(directory, name + ".in")
    with open(path) as file:
        lines = file.readlines()
    for i, line in enumerate(lines):
        if line.startswith("stop efrac"):
            stop = cosmic_ray_stop(floor, float(line.split()[2]))
            lines[i] = f"stop efrac {stop:.4f}\n"
    with open(path, "w") as file:
        file.writelines(lines)


def cosmic_ray_floor(directory, name, executable):
    """Measure the electron fraction cosmic rays alone give a model's gas.

    Runs the model's star-free twin (``<name>_floor.in``, written with the
    model's input when it has cosmic rays and an electron fraction stop)
    and reads the electron fraction it settles at. The twin takes seconds.

    Args:
        directory (str)
            The directory holding the model's input.
        name (str)
            The model's input, without its extension.
        executable (str)
            The Cloudy build directory, holding source/cloudy.exe and data/.

    Returns:
        float
            The electron fraction (n_e / n_H), or None when the twin did
            not finish.
    """
    twin = name + "_floor"

    # A Cloudy that cannot be started raises here, as it does for a model
    subprocess.run(
        [os.path.join(executable, "source", "cloudy.exe"), "-r", twin],
        cwd=directory,
        env={**os.environ, "CLOUDY_DATA_PATH": f"{executable}/data/:./"},
    )

    return last_electron_fraction(directory, twin)


def write_cosmic_ray_stop(directory, name, floor):
    """Rewrite a model's electron fraction stop for its cosmic ray floor.

    The model's ``stop efrac`` command is raised above the floor (see
    ``set_stop``) and its star-free twin's input removed, which marks the
    model as done.

    Args:
        directory (str)
            The directory holding the model's input.
        name (str)
            The model's input, without its extension.
        floor (float)
            The electron fraction (n_e / n_H) cosmic rays alone sustain.
    """
    set_stop(directory, name, floor)
    os.remove(os.path.join(directory, name + "_floor.in"))


def set_cosmic_ray_stops(cloudy_dir, executable):
    """Raise the stop of every model with cosmic rays above their floor.

    The floor only depends on the gas (its abundances, grains and density),
    not on the star, so models share it: each distinct star-free twin is
    run once (see ``cosmic_ray_floor``), as many at once as this process
    has cores, and kept in the lookup table
    ``<cloudy_dir>/cosmic_ray_floors.json``, keyed by the twin's input.
    Each model's ``stop efrac`` command is then rewritten (see
    ``cosmic_ray_stop``) and its twin's input removed, which marks it done.
    A twin can crash on its own star's spectrum, which Cloudy still reads:
    its model takes the floor another model's twin measured for the same
    gas. A model with no such twin keeps its own, and its worker tries
    again.

    Args:
        cloudy_dir (str)
            The directory holding the Cloudy inputs.
        executable (str)
            The Cloudy build directory, holding source/cloudy.exe and data/.

    Returns:
        (int, int)
            How many models had their stop set, and how many twins ran.
    """
    table_path = os.path.join(cloudy_dir, "cosmic_ray_floors.json")
    table = {}
    if os.path.exists(table_path):
        with open(table_path) as file:
            table = json.load(file)
    # Twins differ only in the file their overview is saved to, so the
    # rest of a twin's input says which gas its model has
    gases = {}
    for twin in sorted(glob.glob(os.path.join(cloudy_dir, "*", "*_floor.in"))):
        with open(twin) as file:
            text = "".join(ln for ln in file if not ln.startswith("save"))
        gases.setdefault(hashlib.sha1(text.encode()).hexdigest(), []).append(
            os.path.split(twin[: -len("_floor.in")])
        )

    def measure(models):
        """Measure the floor of one gas, from the first twin that finishes.

        Args:
            models (list of tuple)
                The directory and input name of each model with this gas.

        Returns:
            (float, int)
                The electron fraction (None when every twin crashed), and
                how many twins ran.
        """
        for n_run, (directory, name) in enumerate(models, 1):
            floor = cosmic_ray_floor(directory, name, executable)
            twin = os.path.join(directory, name + "_floor.in")

            # These runs are the slow part of setting up, so each is logged
            if floor is not None:
                log.info(
                    f"Star-free Cloudy run ({twin}): cosmic rays alone give "
                    f"an electron fraction of {floor:.4g}"
                )
                return floor, n_run
            log.info(f"Star-free Cloudy run ({twin}) crashed")
        return None, len(models)

    # Each gas not yet in the table is measured, as many at once as this
    # process has cores
    cores = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
    )
    with ThreadPoolExecutor(cores) as pool:
        futures = {
            key: pool.submit(measure, models)
            for key, models in gases.items()
            if key not in table
        }
    n_set = n_run = 0
    for key, future in futures.items():
        # A Cloudy that cannot be started here is left to the workers,
        # which measure the floor of any model still with its twin
        try:
            floor, n = future.result()
        except OSError:
            continue
        n_run += n
        if floor is not None:
            table[key] = floor

    # Every model of a measured gas has its stop set
    for key, models in gases.items():
        if key in table:
            for directory, name in models:
                write_cosmic_ray_stop(directory, name, table[key])
                n_set += 1
    with open(table_path, "w") as file:
        json.dump(table, file, indent=1)
    return n_set, n_run


def run_model(cloudy_dir, model, executable, extensions, stop_at=None):
    """Run one Cloudy model.

    Args:
        cloudy_dir (str)
            The directory holding the Cloudy inputs.
        model (str)
            The model, e.g. "3_12".
        executable (str)
            The Cloudy build directory, holding source/cloudy.exe and data/.
        extensions (list of str)
            The output files it must write to have succeeded.
        stop_at (float)
            The ``time.monotonic()`` at which it is stopped, or None.

    Returns:
        (str, str, str, list of str)
            "done", "failed", "stopped" (still running at ``stop_at``) or
            "error" (killed from outside, e.g. out of memory); how Cloudy's
            run went (see ``cloudy_outcome``: "crashed" when failed, "clean",
            "warnings" or "unintended" when done, None when stopped or
            killed); why (the crash, the unintended stop or the warnings;
            None when clean); and why it was run again after reaching the
            zone limit ("stop raised" and/or "zone limit lifted").
    """
    directory, photoionisation_index = os.path.split(
        model_path(cloudy_dir, model)
    )
    # A model that still has its star-free twin never had its stop raised
    # above what cosmic rays alone ionise (see set_cosmic_ray_stops): that
    # is done first, and without it the run cannot be trusted
    if os.path.exists(
        os.path.join(directory, photoionisation_index + "_floor.in")
    ):
        floor = cosmic_ray_floor(directory, photoionisation_index, executable)
        if floor is None:
            return "failed", "crashed", "its cosmic ray floor run failed", []
        write_cosmic_ray_stop(directory, photoionisation_index, floor)
    # Imported here: it imports synthesizer, which the watcher (using this
    # module's iteration) shouldn't wait for
    from syncretize.cloudy.create_synthesizer_grid import (
        MAX_IONISING_LEFT,
        cloudy_outcome,
        ionising_photons_left,
    )

    # A model stopped by the zone limit is run again: once with its stop
    # raised if it ran past the nebula's edge, and once with the limit
    # lifted if it had not reached the edge
    path = os.path.join(directory, photoionisation_index)
    raised = lifted = False
    reruns = []
    while True:
        process = subprocess.Popen(
            [
                os.path.join(executable, "source", "cloudy.exe"),
                "-r",
                photoionisation_index,
            ],
            cwd=directory,
            env={**os.environ, "CLOUDY_DATA_PATH": f"{executable}/data/:./"},
        )
        try:
            process.wait(
                None if stop_at is None else max(0, stop_at - time.monotonic())
            )
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            return "stopped", None, "stopped at the time limit", reruns
        outcome, reason = cloudy_outcome(path, extensions)
        if (
            outcome != "unintended"
            or "zones reached" not in reason
            or process.returncode != 0
        ):
            break
        left = ionising_photons_left(path)
        floor = last_electron_fraction(directory, photoionisation_index)
        if left is None or floor is None:
            break

        # No ionising photons left: it ran past the edge, so its stop was
        # under what the gas beyond keeps, which its own last zone gives
        if left <= MAX_IONISING_LEFT and not raised:
            set_stop(directory, photoionisation_index, floor)
            raised = True
            reruns.append("stop raised")

        # Photons left: the nebula is deeper than the default zone limit
        elif left > MAX_IONISING_LEFT and not lifted:
            with open(path + ".in") as file:
                lines = file.readlines()
            if DEFAULT_NEND_LINE not in lines:
                break
            lines.remove(DEFAULT_NEND_LINE)
            with open(path + ".in", "w") as file:
                file.writelines(lines)
            lifted = True
            reruns.append("zone limit lifted")
        else:
            break
    # Killed from outside (SIGKILL: e.g. out of memory): not its physics
    if process.returncode == -signal.SIGKILL:
        return "error", None, "killed by SIGKILL (e.g. out of memory)", reruns
    # Crashed on a signal of its own (e.g. a segfault), whatever it left
    if process.returncode < 0:
        outcome, reason = "crashed", f"killed by signal {-process.returncode}"
    result = "failed" if outcome == "crashed" else "done"
    return result, outcome, reason, reruns


def _describe(record):
    """A log line for a worker's record of one model.

    Args:
        record (dict)
            The record, as written by ``work``.

    Returns:
        str
            e.g. "12_3.0 3_12 failed (attempt 1): <why>, requeued in 2.0 min".
    """
    text = f"{record['owner']} {record['model']} {record['result']}"
    if record["attempt"] is not None:
        text += f" (attempt {record['attempt']})"
    if record["reason"]:
        text += f": {record['reason']}"
    if record.get("reruns"):
        text += f", run again with its {' and '.join(record['reruns'])}"
    if record["requeued"]:
        text += ", requeued"
    return f"{text} in {duration(record['seconds'])}"
