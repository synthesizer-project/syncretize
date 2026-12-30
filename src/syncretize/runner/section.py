"""One Cloudy section of a run: its Cloudy inputs, rounds and final grid.

A run config may have several Cloudy sections (``Cloudy`` or ``Cloudy1``,
``Cloudy2``, ...), each running Cloudy on the run's incident grid with its
own set-up. Once the start job has made the incident grid, every section
goes its own way at once: it writes its Cloudy inputs, runs rounds of
workers, each ended by a finish job that submits the next round, perturbs
the models that failed every attempt (if asked to), and assembles its final
grid. A section keeps everything in ``<work_dir>/<name>``:

    state.yaml     what it has done and runs next (``next``), its jobs and
                   rounds, and the models that failed
    models.json    every Cloudy model's state and attempts
    queue/         the models waiting, running, done and failed
    state/         each worker's records, gathered into models.json by the
                   finish stage
    cloudy/        the Cloudy inputs and outputs

Only one stage of a section at a time writes its state.yaml and models.json
(its start, finish and assembly jobs follow each other); its workers, which
run together, each write their own file in state/.
"""

import functools
import glob
import json
import os
import socket
import statistics
import subprocess
import time

import h5py
import numpy as np

from syncretize.cloudy.create_cloudy_input_grid import (
    create_cloudy_inputs,
    write_perturbed_input,
)
from syncretize.cloudy.create_synthesizer_grid import (
    QUALITY,
    _interpolations,
    cloudy_outcome,
    create_synthesizer_grid,
    required_extensions,
)
from syncretize.cloudy.utils import get_cloudy_params, resolve_param_file
from syncretize.grid_io import write_cloudy_build, write_run_config
from syncretize.runner import perturb, remedy, slurm
from syncretize.runner.cloudy import model_path, set_cosmic_ray_stops
from syncretize.runner.cloudy import work as run_models
from syncretize.runner.config import (
    STOP_BEFORE,
    seconds,
    section_name,
    slurm_time,
)
from syncretize.runner.log import (
    ROUND_COLUMNS,
    duration,
    log,
    quiet,
    round_row,
    table,
    took,
)
from syncretize.runner.queue import Queue
from syncretize.runner.stages import (
    FINISH_WALLTIME,
    JOB_KINDS,
    PERTURB_KIND,
    Stages,
    _clock,
    _count,
    _dump,
    _elapsed,
    _load,
    _now,
    _save,
    _shape,
)

#: The most given-up models run.log lists after a round or the assembly
LIST_FAILURES = 20

#: How long a finish job waits (s, before each look) for sacct to see the
#: round's workers stop: it can lag the array ending under load
SACCT_WAITS = (0, 30, 60, 120, 240)

#: The file a finish job records lost claims in, beside the workers' own
LOST_RECORDS = "lost.jsonl"


class Section(Stages):
    """Drive one Cloudy section of a run.

    Attributes:
        runner (Runner)
            The run this section belongs to.
        cloudy (dict)
            Its Cloudy section of the run config.
        name (str)
            Its name (see ``section_name``), naming its directory.
    """

    def __init__(self, runner, index):
        """Find a section of the run.

        Args:
            runner (Runner)
                The run.
            index (int)
                The section's number (1 for Cloudy or Cloudy1).
        """
        self.runner = runner
        self.cloudy = runner.config.sections[index]
        self.name = section_name(self.cloudy)
        super().__init__(
            runner.config,
            os.path.join(runner.config.run["work_dir"], self.name),
            index,
        )

    @property
    def label(self):
        """The section's short label, e.g. "C2" (in job names and logs).

        Returns:
            str
                "C" and the section's index.
        """
        return f"C{self.index}"

    @functools.cached_property
    def queue(self):
        """The section's model queue, in <directory>/queue (made once).

        Returns:
            Queue
                The queue.
        """
        return Queue(self._path("queue"))

    def setup(self, incident_grid):
        """Write the Cloudy inputs and put every Cloudy model in the queue.

        The inputs go in ``<directory>/cloudy/<grid name>/<i>/<j>.in`` and
        the queue holds one ``<i>_<j>`` per model. Repeating this keeps the
        models' states, so a section can be set up again after a crash.

        Args:
            incident_grid (str)
                The path of the incident grid.

        Returns:
            str
                The directory holding the Cloudy inputs.
        """
        cloudy = self.cloudy
        start = time.monotonic()
        with quiet(self._details("start")):
            name, n_incident, n_photoionisation = create_cloudy_inputs(
                os.path.splitext(os.path.basename(incident_grid))[0],
                os.path.dirname(incident_grid),
                self._path("cloudy"),
                cloudy["config"],
                cloudy["extra_config"],
            )
        cloudy_dir = self._path("cloudy", name)
        self._set_cosmic_ray_stops(cloudy_dir)
        # Incident points below the ionising luminosity threshold get no
        # Cloudy runs
        with open(os.path.join(cloudy_dir, "grid_points.json")) as file:
            below = set(json.load(file).get("below_threshold", []))
        models = [
            f"{i}_{j}"
            for i in range(n_incident)
            if i not in below
            for j in range(n_photoionisation)
        ]
        self.queue.add(models)
        records = self._load_models()
        for model in models:
            records.setdefault(model, {"state": "todo", "attempts": []})
        self._save_models(records)
        counts = self.queue.counts()
        self._save_state(
            name=self.name,
            index=self.index,
            # A plain int, as the count may be numpy's (which YAML can't save)
            below_threshold=int(len(below) * n_photoionisation),
            cloudy_dir=cloudy_dir,
            round=self._load_state().get("round", 1),
            models=counts,
        )
        log.info(
            f"Wrote {len(models)} Cloudy inputs ({n_incident} incident "
            f"points x {n_photoionisation} photoionisation models) to "
            f"{cloudy_dir} in {took(start)}"
        )
        if below:
            log.info(
                f"{_count(len(below), 'incident point')} "
                f"({len(below) * n_photoionisation} models) are below the "
                "ionising luminosity threshold, so aren't run"
            )
        if counts["todo"] < len(models):
            log.info(
                f"Kept the earlier state of {len(models) - counts['todo']}"
                " models ("
                + ", ".join(
                    f"{n} {state}"
                    for state, n in counts.items()
                    if n and state != "todo"
                )
                + ")"
            )
        return cloudy_dir

    def work(self, job, walltime=None):
        """Run Cloudy models from the queue, as one worker.

        Args:
            job (str)
                The worker's name, e.g. its Slurm job ID.
            walltime (str)
                The worker's time limit. It claims no model within
                ``Run.cloudy.margin`` of it, and stops the models still
                running shortly before it. None runs until the queue is
                empty.
        """
        settings = self.config.run["cloudy"]
        deadline = stop_at = None
        start = time.monotonic()
        log.info(
            f"Worker {job} of {self.name} on {socket.gethostname()}: "
            f"{_count(settings['cores_per_worker'], 'Cloudy run')} at once, "
            f"{_count(settings['claim'], 'model')} per claim, up to "
            f"{_count(settings['max_retries'], 'retry', 'retries')}"
        )
        # A missing build would fail every model (and spend their attempts),
        # so the worker stops before claiming any
        cloudy_exe = os.path.join(
            self.cloudy["executable"], "source", "cloudy.exe"
        )
        if not os.access(cloudy_exe, os.X_OK):
            raise FileNotFoundError(f"There is no Cloudy to run: {cloudy_exe}")
        if walltime is not None:
            end = start + seconds(walltime)
            # Slurm's end time counts the time Python took to start too
            # (slow on Lustre with many workers starting at once)
            job_end = os.environ.get("SLURM_JOB_END_TIME", "")
            if job_end.isdigit():
                end = min(end, start + int(job_end) - time.time())
            deadline = end - seconds(settings["margin"])
            stop_at = end - seconds(STOP_BEFORE)
            log.info(
                f"Time limit {walltime}: claiming models until "
                f"{_clock(deadline)} and stopping Cloudy runs at "
                f"{_clock(stop_at)} (UTC)"
            )
        records = run_models(
            self.queue.root,
            self._load_state()["cloudy_dir"],
            self.cloudy["executable"],
            job,
            slots=settings["cores_per_worker"],
            claim=settings["claim"],
            extensions=self._required_extensions(),
            max_retries=settings["max_retries"],
            record_file=self._path("state", f"{job}.jsonl"),
            deadline=deadline,
            stop_at=stop_at,
        )
        results = [r["result"] for r in records]
        busy = sum(r["seconds"] for r in records)
        log.info(
            f"Worker {job} ran {len(records)} models in {took(start)} ("
            + ", ".join(
                f"{results.count(x)} {x}"
                for x in ("done", "failed", "stopped", "error")
                if results.count(x)
            )
            + f"); Cloudy ran for {duration(busy)} in all"
        )

    def finish(self, is_running):
        """Tidy the queue after a round of workers and say what comes next.

        Gathers the workers' records into models.json and the round's
        totals into the state file. Models claimed by workers that died
        without stopping them (lost) are put back without counting an
        attempt, like those the workers stopped at the time limit. When any
        were stopped or lost, the next round's time limit grows by
        ``walltime_growth``, up to ``max_walltime``. Running out of time
        isn't a failure (the run's time limits are too short), so when the
        limit can't grow the section stops (``next`` is "walltime") until
        ``max_walltime`` is raised and the run resumed.

        Args:
            is_running (callable)
                Takes a claim's owner ("<job>.<slot>") and returns whether
                its worker is still running.

        Returns:
            str
                "work" when models are left for another round, whose time
                limit is ``walltime`` in the state file, "walltime" when
                some ran out of time at ``max_walltime``, "stalled" when the
                round ran no models, or "assemble".
        """
        state = self._load_state()
        longer = self._longer_walltime()
        lost = self.queue.requeue_claims(is_running)
        self._record_lost(lost)
        claimed = self.queue.counts()["claimed"]
        if claimed:
            raise RuntimeError(
                f"{claimed} models are still claimed by running workers; "
                "finish runs once every worker has stopped"
            )
        # Failed models with retries left (their worker stopped before
        # retrying them, or max_retries has been raised)
        self.queue.requeue_failed(self.config.run["cloudy"]["max_retries"])
        records = self._gather_records()
        round_ = state.get("round", 1)
        counts = self.queue.counts()
        rounds, summary = self._add_round(state, records)
        self._log_round(rounds, records)
        walltime = self._walltime()
        # A round that ran nothing (its workers died before claiming, or
        # couldn't run Cloudy) would only be the same again: stop
        ran = sum(summary[r] for r in ("done", "failed", "stopped", "lost"))
        if not ran and counts["todo"]:
            errors = sorted({r["reason"] for r in records if r["reason"]})
            why = (
                f"round {round_} ran no models ("
                + ("; ".join(errors) or "no worker claimed one")
                + ")"
            )
            log.error(
                f"{self.name}'s {why}, so it stops here: fix that and resume "
                "the run"
            )
            self._save_state(
                rounds=rounds,
                models=counts,
                round=round_ + 1,
                walltime=slurm_time(walltime),
                next="stalled",
                stalled=why,
            )
            self._remove_records()
            return "stalled"
        out_of_time = summary["stopped"] + summary["lost"]
        if out_of_time and longer is None:
            # Running them again at the same limit would only stop them
            # again, so the run waits for a longer max_walltime
            log.warning(
                f"{_count(out_of_time, 'model')} ran out of time at the "
                f"longest time limit (max_walltime, {slurm_time(walltime)}), "
                "so this grid stops here: raise Run.cloudy.max_walltime "
                "and resume the run"
            )
            self._save_state(
                rounds=rounds, models=counts, round=round_ + 1, next="walltime"
            )
            self._remove_records()
            return "walltime"
        if out_of_time:
            walltime = longer
            log.info(
                f"{_count(out_of_time, 'model')} ran out of time, so the "
                f"next round's time limit grows to {slurm_time(walltime)}"
            )
        what = self._carry_on(rounds, round_, walltime)
        self._remove_records()
        return what

    def _add_round(self, state, records):
        """Add a round's totals, from its records, to the rounds so far.

        Args:
            state (dict)
                The state file.
            records (list of dict)
                The round's records (see ``_gather_records``).

        Returns:
            (list of dict, dict)
                Every round so far (not yet saved), and this round's totals.
        """
        summary = {
            "round": state.get("round", 1),
            "walltime": slurm_time(self._walltime()),
            "finished": _now(),
        }
        if state.get("perturbing"):
            summary["perturb"] = True
        for result in ("done", "failed", "stopped", "lost", "error"):
            summary[result] = sum(r["result"] == result for r in records)
        # The models this round ran that are left failed (not the change in
        # failed/, which falls when a larger max_retries requeues some)
        failed = set(self.queue.names("failed"))
        summary["given_up"] = len({r["model"] for r in records} & failed)
        summary["queue"] = self.queue.counts()
        rounds = state.get("rounds", [])
        if rounds and rounds[-1]["round"] == summary["round"]:
            rounds[-1].update(summary)
        else:
            rounds.append(summary)
        return rounds, summary

    def _carry_on(self, rounds, round_, walltime):
        """After a round (or a recheck or review): what the section does next.

        Crashed grid points are run again with their next remedy. Then,
        unless the section has been reviewed, it pauses (``next`` is
        "review") when too many failed with no remedy left. With every model
        run, those that failed every attempt are perturbed (if asked to),
        and with nothing left to run the section is assembled.

        Args:
            rounds (list of dict)
                Every round so far.
            round_ (int)
                The round just finished.
            walltime (int)
                The next round's worker time limit (s).

        Returns:
            str
                "work" for another round, "review" or "assemble".
        """
        self._remedy()
        counts = self.queue.counts()
        why = self._review()
        if why:
            log.warning(
                f"Pausing {self.name} for a review: {why[0]}. If they can be "
                "fixed numerically, add a remedy (Cloudy.remedies) or change "
                "the Cloudy config, then resume the run; resuming carries on "
                "(trying any new remedy first) and won't pause again" + why[1]
            )
            self._save_state(
                rounds=rounds,
                models=counts,
                walltime=slurm_time(walltime),
                next="review",
            )
            return "review"
        # With every model run, those that failed every attempt are run again
        # either side of their parameters, to be interpolated
        if not counts["todo"] and self._perturb():
            counts = self.queue.counts()
        if not counts["todo"]:
            self._save_state(rounds=rounds, models=counts, next="assemble")
            return "assemble"
        self._save_state(
            rounds=rounds,
            models=counts,
            round=round_ + 1,
            walltime=slurm_time(walltime),
            next="finish",
        )
        return "work"

    def _set_cosmic_ray_stops(self, cloudy_dir):
        """Raise the stops of newly written models above cosmic rays.

        Models with cosmic rays and an electron fraction stop are written
        with a star-free twin; this runs the distinct ones and sets every
        such model's stop (see ``cloudy.set_cosmic_ray_stops``).

        Args:
            cloudy_dir (str)
                The directory holding the Cloudy inputs.
        """
        start = time.monotonic()
        if glob.glob(os.path.join(cloudy_dir, "*", "*_floor.in")):
            log.info(
                "Measuring the cosmic ray floor of each distinct gas with a "
                "star-free Cloudy run (logged as each finishes)"
            )
        n_set, n_run = set_cosmic_ray_stops(
            cloudy_dir, self.cloudy["executable"]
        )
        if n_set or n_run:
            log.info(
                f"Set the electron fraction stop of {n_set} models above "
                f"their cosmic ray floor, from {n_run} star-free Cloudy "
                f"runs, in {took(start)}"
            )

    def _remedy(self):
        """Fill grid points from remedied runs that worked, and queue the
        next remedy of those that crashed (see ``syncretize.runner.remedy``).

        Returns:
            list of str
                The remedied runs queued.
        """
        cloudy_dir = self._load_state()["cloudy_dir"]
        states = self.queue.states()
        models = self._load_models()
        filled = {
            model: run
            for model, run in remedy.filled(cloudy_dir, states).items()
            if states.get(model) == "failed"
        }
        for model, run in filled.items():
            self.queue.resolve(model)
            states[model] = "done"
            models[model]["state"] = "done"
            models[model]["remedied_by"] = run
        # Why each failed model last crashed (as a recheck read it, for
        # runs checked by older rules)
        reasons = {
            model: (entry.get("recheck") or entry["attempts"][-1]).get(
                "reason"
            )
            for model, entry in models.items()
            if states.get(model) == "failed"
            and (entry["attempts"] or entry.get("recheck"))
        }
        runs = remedy.advance(
            cloudy_dir,
            states,
            reasons,
            self.cloudy["remedies"],
            write_perturbed_input,
        )
        if runs:
            self._set_cosmic_ray_stops(cloudy_dir)
            self.queue.add(runs)
            for run in runs:
                models.setdefault(run, {"state": "todo", "attempts": []})
        if filled or runs:
            self._save_models(models)
            failures = self._load_state().get("failures") or {}
            self._save_state(
                failures={
                    m: why for m, why in failures.items() if m not in filled
                }
            )
        if filled:
            log.info(
                f"Filled {_count(len(filled), 'crashed grid point')} from "
                "runs with a remedy"
            )
        if runs:
            log.info(
                f"Running {_count(len(runs), 'crashed grid point')} again "
                "with a remedy (Cloudy.remedies)"
            )
        return runs

    def _review(self):
        """Why the section should pause for a look at its failures, if so.

        Counts the grid points that have run (leaving out those waiting for
        a remedy) and those failed with no remedy left, over every grid
        point and at each value of each axis (Cloudy.review).

        Returns:
            (str, str)
                What failed, and the axis values where most failed (lines,
                or ""); None to carry on.
        """
        settings = self.cloudy["review"]
        state = self._load_state()
        if settings is None or state.get("reviewed"):
            return None
        states = self.queue.states()
        waiting = remedy.pending(state["cloudy_dir"], states)
        ran = {
            model: state_ == "failed"
            for model, state_ in states.items()
            if remedy.is_grid_point(model)
            and state_ in ("done", "failed")
            and model not in waiting
        }
        if len(ran) < settings["min_models"]:
            return None
        with open(
            os.path.join(state["cloudy_dir"], "grid_points.json")
        ) as file:
            points = json.load(file)
        axes = [
            (name, part)
            for part in ("incident", "photoionisation")
            for name in points[part]["axes"]
        ]
        slices = {}
        for model, failed in ran.items():
            i, j = (int(n) for n in model.split("_"))
            place = (
                points["incident"]["indices"][i]
                + points["photoionisation"]["indices"][j]
            )
            for (name, part), index in zip(axes, place):
                tally = slices.setdefault((name, part, index), [0, 0])
                tally[0] += 1
                tally[1] += failed
        bad = sorted(
            (
                (failed / n, name, part, index, n, failed)
                for (name, part, index), (n, failed) in slices.items()
                if n >= settings["min_models"]
                and failed / n >= settings["slice_fraction"]
            ),
            reverse=True,
        )
        failed = sum(ran.values())
        if failed / len(ran) < settings["fraction"] and not bad:
            return None

        def value(name, part, index):
            values = points[part].get("values")
            if part == "photoionisation" and values:
                where = points[part]["axes"].index(name)
                return sorted({v[where] for v in values})[index]
            return f"index {index}"

        lines = [
            f"{name} = {value(name, part, index)}: {f} of {n} failed "
            f"({fraction:.0%})"
            for fraction, name, part, index, n, f in bad[:LIST_FAILURES]
        ]
        return (
            f"{failed} of {len(ran)} grid points run have failed with no "
            f"remedy left ({failed / len(ran):.0%})",
            "".join(
                ["\nThe axis values where most of them failed:"]
                + [f"\n  {line}" for line in lines]
            )
            if lines
            else "",
        )

    def _perturb(self):
        """Queue runs either side of the models that failed every attempt.

        See ``syncretize.runner.perturb``. A side that failed is tried again
        further out, until ``Cloudy.perturb.max_steps``.

        Returns:
            list of str
                The runs queued.
        """
        if self.cloudy["perturb"] is None:
            return []

        states = self.queue.states()
        failed = [
            model for model, state in states.items() if state == "failed"
        ]
        cloudy_dir = self._load_state()["cloudy_dir"]
        planned = set(perturb.load(cloudy_dir))
        runs = perturb.advance(
            cloudy_dir,
            failed,
            states,
            self.cloudy["perturb"],
            write_perturbed_input,
        )
        if runs:
            self._set_cosmic_ray_stops(cloudy_dir)
            self.queue.add(runs)
            models = self._load_models()
            for run in runs:
                models.setdefault(run, {"state": "todo", "attempts": []})
            self._save_models(models)
            # Its rounds (until the assembly) are the PerturbCloudy phase
            self._save_state(perturbing=True)
            # A run's level ends its name (e.g. 1_3p0-2): level 1 is a model
            # just perturbed, a higher one a failed side tried further out
            new = [run for run in runs if run.endswith(("-1", "+1"))]
            points = {run.partition("p")[0] for run in new}
            if new:
                log.info(
                    f"Perturbing {_count(len(points), 'failed model')}: "
                    f"queued {_count(len(new), 'run')} either side of their "
                    "Cloudy parameters, to interpolate them from"
                )
            if len(runs) > len(new):
                log.info(
                    f"Retrying {_count(len(runs) - len(new), 'perturbed run')}"
                    " that failed, twice as far out"
                )
        # Those not perturbed, as every point next to them failed too
        left = [
            model
            for model, parameters in perturb.load(cloudy_dir).items()
            if not parameters and model not in planned
        ]
        if left:
            log.info(
                f"Leaving {_count(len(left), 'failed model')} failed without "
                "perturbing them: every point next to them failed too"
            )
        return runs

    def assemble(self):
        """Make the section's final grid from its Cloudy outputs, here.

        Models that failed every try are marked in its failures dataset.
        Once every section of the run is done, so is the run.

        Returns:
            str
                The path of the final grid.
        """
        state, cloudy = self._load_state(), self.cloudy
        incident_grid = self.runner._load_state()["incident_grid"]
        os.makedirs(self.config.run["grid_dir"], exist_ok=True)
        start = time.monotonic()
        log.info("Assembling the final grid from the Cloudy outputs")
        with quiet(self._details("assemble")):
            grid = create_synthesizer_grid(
                grid_dir=self.config.run["grid_dir"],
                cloudy_dir=os.path.dirname(state["cloudy_dir"]),
                incident_grid_name=os.path.basename(incident_grid),
                cloudy_param_file=cloudy["config"],
                extra_cloudy_param_file=cloudy["extra_config"],
                include_spectra=cloudy["include_spectra"],
                include_intrinsic_lines=cloudy["include_intrinsic_lines"],
                incident_grid_dir=os.path.dirname(incident_grid),
            )
        write_run_config(
            grid,
            self.config.path,
            {
                "Run": self.config.run,
                "Incident": self.config.incident,
                "Cloudy": cloudy,
            },
        )
        write_cloudy_build(grid, build=cloudy["executable"])

        # The failed models interpolated from perturbed runs haven't failed
        interpolated = sorted(
            _interpolations(
                os.path.dirname(state["cloudy_dir"]),
                os.path.basename(state["cloudy_dir"]),
                self._required_extensions(),
            )
        )
        failures = {
            model: why
            for model, why in (state.get("failures") or {}).items()
            if model not in interpolated
        }
        # Points Cloudy made with a caveat, or that were remedied or
        # interpolated (see the grid's quality dataset), but didn't fail
        with h5py.File(grid, "r") as hdf:
            quality = hdf["quality"][()] if "quality" in hdf else None
        flagged = (
            int(np.count_nonzero(quality & ~QUALITY["failed"]))
            if quality is not None
            else None
        )
        self._save_state(
            grid=grid,
            next="done",
            failures=failures,
            interpolated=interpolated,
            flagged=flagged,
        )
        # The section is done once saved, so the run is marked done even if
        # its summary can't be logged (e.g. the grid locked on Lustre)
        try:
            log.info(
                f"Wrote {grid} ({_shape(grid)}, "
                f"{os.path.getsize(grid) / 1e6:.0f} MB) in {took(start)}"
            )
            if interpolated:
                log.info(
                    f"Interpolated {_count(len(interpolated), 'failed model')}"
                    " from runs perturbed either side of them: "
                    + ", ".join(interpolated[:LIST_FAILURES])
                    + (" …" if len(interpolated) > LIST_FAILURES else "")
                )
            self._log_failures(failures)
            self._log_done()
        finally:
            self.runner.section_done()
        return grid

    def submit_round(self):
        """Submit a round of workers and the finish job that follows them.

        The round has ``Run.cloudy.workers`` workers (fewer when fewer models
        are left), each with the round's time limit.

        Returns:
            str
                The finish job's ID.
        """
        settings = self.config.run["cloudy"]
        state = self._load_state()
        round_ = state.get("round", 1)
        walltime = slurm_time(self._walltime())
        todo = self.queue.counts()["todo"]
        # An empty queue still gets one, so its finish job runs
        workers = max(
            1,
            min(settings["workers"], -(-todo // settings["cores_per_worker"])),
        )
        array = self._submit(
            "work",
            walltime,
            cores=settings["cores_per_worker"],
            array=workers,
            args=["--walltime", walltime],
        )
        rounds = self._load_state().get("rounds", [])
        rounds.append(
            {
                "round": round_,
                "walltime": walltime,
                "workers": workers,
                "array_job": array,
            }
        )
        self._save_state(rounds=rounds)
        finish = self._submit_next("finish", self._resources("finish"), array)
        phase = " (perturbing)" if state.get("perturbing") else ""
        log.info(
            f"Round {round_}{phase}: submitted {_count(workers, 'worker')} ("
            f"{settings['cores_per_worker']} cores each, time limit "
            f"{walltime}) as job {array}, then finish job {finish}; "
            f"{_count(todo, 'model')} to run"
        )
        return finish

    def continue_run(self):
        """Finish a round and submit what comes next.

        This is the finish job: another round when models are left, else
        the assembly job (or nothing, when models ran out of time at
        ``max_walltime``, the section paused for a review or the round ran
        no models).

        Returns:
            str
                The ID of the next finish job or of the assembly job, or
                None.
        """
        what = self.finish(self._stopped_workers())
        return self._submit_after(what)

    def _submit_after(self, what):
        """Submit what comes next.

        Args:
            what (str)
                "work", "assemble", or "walltime", "review" or "stalled"
                (nothing).

        Returns:
            str
                The ID of the next finish job or of the assembly job, or
                None.
        """
        if what == "work":
            return self.submit_round()
        if what in ("walltime", "review", "stalled"):
            return None
        job = self._submit_next("assemble", self._resources("assemble"))
        log.info(f"Every model has run: submitted the assembly job {job}")
        return job

    def resume(self):
        """Submit the job carrying the section on from where it stopped.

        Nothing is done while the job running its next stage is still
        queued or running.

        Returns:
            str
                The submitted job's ID, or None when there is nothing to do.
        """
        state = self._load_state()
        stage = state.get("next")
        if stage == "done":
            return None
        # Models ran out of time at max_walltime: carry on once it's longer
        if stage == "walltime":
            longer = self._longer_walltime()
            if longer is None:
                log.warning(
                    f"Not resuming {self.name}: its models ran out of time "
                    f"at max_walltime ({slurm_time(self._walltime())}); "
                    "raise Run.cloudy.max_walltime first"
                )
                return None
            self._save_state(walltime=slurm_time(longer), next="finish")
            new = self.submit_round()
            log.info(
                "Resuming with a longer time limit "
                f"({slurm_time(longer)}): submitted the round's workers, "
                f"then the finish job {new}"
            )
            return new
        # A round ran no models: run it again, once its cause is fixed
        if stage == "stalled":
            self._save_state(next="finish")
            new = self.submit_round()
            log.info(
                f"Resuming {self.name}'s stalled round: submitted its "
                f"workers, then the finish job {new}"
            )
            return new
        # Paused for a review: carry on with its failures, once
        if stage == "review":
            log.info(f"Carrying on {self.name} after its review")
            return self._submit_after(self._reviewed())
        job = state.get("next_job")
        if job is not None and slurm.job_running(job):
            log.info(
                f"Nothing to resume: the {stage} job {job} is still "
                "queued or running"
            )
            return None
        # A job that died between starting a round and submitting its
        # workers: submit them (and the finish after them) now
        if stage == "finish" and not self._round_submitted():
            new = self.submit_round()
            log.info(
                "Resuming the round its job hadn't submitted: submitted "
                f"its workers, then the finish job {new}"
            )
            return new
        # A round whose workers are still going is finished after them
        after = None
        if stage == "finish" and state.get("rounds"):
            array = state["rounds"][-1].get("array_job")
            if array is not None and slurm.job_running(array):
                after = array
        new = self._submit_next(stage, self._resources(stage), after)
        log.info(
            f"Resuming from the {stage} stage"
            + (f" (job {job} had stopped)" if job is not None else "")
            + f": submitted the {stage} job {new}"
            + (f" to run after the workers ({after})" if after else "")
        )
        return new

    def run_here(self):
        """Run the section's remaining stages in this process.

        Returns:
            str
                The path of its final grid.
        """
        while True:
            stage = self._load_state()["next"]
            # Here there's no time limit to run out of (lost claims of a
            # local run that died count as out of time), so carry on
            if stage == "walltime":
                self._save_state(next="finish")
                stage = "finish"
            # Here there's no one to look, so it carries on (its next round
            # is run here, then finished)
            if stage == "review":
                if self._reviewed() == "work":
                    self.work("local")
                continue
            # Resumed after a round that ran nothing: run it again
            if stage == "stalled":
                self._save_state(next="finish")
                self.runner.set_stage("work", self)
                self.work("local")
                self.runner.set_stage("finish", self)
                continue
            if stage == "finish":
                # Every local worker has stopped once work returns
                what = self.finish(lambda owner: False)
                if what == "stalled":
                    raise RuntimeError(
                        f"{self.name} ran no models (see run.log); fix that "
                        "and resume the run"
                    )
                if what == "work":
                    perturbing = self._load_state().get("perturbing")
                    self.runner.set_stage(
                        "perturb" if perturbing else "work", self
                    )
                    self.work("local")
                    self.runner.set_stage("finish", self)
            elif stage == "assemble":
                self.runner.set_stage("assemble", self)
                self.assemble()
            else:
                return self._load_state()["grid"]

    def describe(self):
        """The section's Cloudy parameters, for run.log.

        Returns:
            str
                The lines describing it.
        """
        fixed, varied = self._cloudy_params()
        n_models = int(np.prod([len(v) for v in varied.values()]))
        files = [self.cloudy["config"], self.cloudy["extra_config"]]
        return "\n".join(
            [
                f"Cloudy section {self.label}, {self.name} ("
                + " + ".join(str(f) for f in files if f is not None)
                + "):",
                "  fixed:",
                _dump(fixed, 4),
                f"  varied ({n_models} photoionisation models per incident "
                "point):",
                _dump(varied, 4) if varied else "    (none)",
                "  A model succeeds when Cloudy finished (warnings and "
                "unintended stops are flagged in the grid) and wrote "
                + ", ".join(f".{e}" for e in self._required_extensions())
                + " (at least 100 bytes each)",
                "  Crashed models are run again with these remedies first: "
                + (
                    "; ".join(
                        f"{r['match']!r}: {r['changes']}"
                        for r in self.cloudy["remedies"]
                    )
                    or "none"
                ),
            ]
        )

    def _reviewed(self):
        """Carry on after a review, accepting the failures (once).

        Returns:
            str
                What comes next: "work" or "assemble" (see _carry_on).
        """
        self._save_state(reviewed=True)
        state = self._load_state()
        return self._carry_on(
            state.get("rounds", []), state.get("round", 1), self._walltime()
        )

    def recheck(self):
        """Sort the section's Cloudy outputs again under the current rules.

        A stopped round's records and claims are tidied first, as its finish
        job would. Failed runs that Cloudy finished (with warnings, or
        stopped for an unintended reason) are done, and crashed grid points
        get their remedies; queued perturbed or remedied runs of grid points
        no longer failed are dropped, and so are the perturbed runs of those
        waiting for a remedy (perturbed again if it fails). Then the section
        carries on as after a round (review, perturbation, assembly), but
        only when something changed, so a done section stays done. Its jobs
        must have stopped: resume the run after.

        Returns:
            str
                What comes next ("work", "review" or "assemble"), or None
                when nothing changed.
        """
        state = self._load_state()
        if state.get("next") in (None, "start"):
            return None
        if self.queue.counts()["claimed"]:
            self._record_lost(self.queue.requeue_claims(slurm.is_running()))
            if self.queue.counts()["claimed"]:
                raise RuntimeError(
                    f"{self.name} has models claimed by running workers; "
                    "recheck once its jobs have stopped"
                )
        # A stopped round's records: its totals join the rounds, and it is
        # carried on from below however the recheck goes (resuming it would
        # finish a round with no records left)
        records = self._gather_records()
        if records:
            rounds, _ = self._add_round(self._load_state(), records)
            self._save_state(rounds=rounds)
            self._remove_records()
            state = self._load_state()
        cloudy_dir = state["cloudy_dir"]
        extensions = self._required_extensions()
        models = self._load_models()
        states = self.queue.states()
        finished = {}
        for model, state_ in states.items():
            if state_ != "failed":
                continue
            outcome, reason = cloudy_outcome(
                model_path(cloudy_dir, model), extensions
            )
            # Why it crashed, as read now (remedies match on it)
            entry = models.setdefault(model, {"attempts": []})
            entry["recheck"] = {"outcome": outcome, "reason": reason}
            if outcome != "crashed":
                self.queue.resolve(model)
                states[model] = "done"
                finished[outcome] = finished.get(outcome, 0) + 1
                entry["state"] = "done"
        self._save_models(models)
        queued = self._remedy()
        models = self._load_models()
        states = self.queue.states()
        waiting = remedy.pending(cloudy_dir, states)
        # The extra runs of grid points no longer failed aren't needed, nor
        # (yet) the perturbed runs of those waiting for a remedy
        dropped = 0
        plan = perturb.load(cloudy_dir)
        remedies = remedy.load(cloudy_dir)
        for model in sorted(set(plan) | set(remedies)):
            failed = states.get(model) == "failed"
            if failed and model not in waiting:
                continue
            i = model.partition("_")[0]
            runs = [
                side["name"]
                for parameter in plan.pop(model, {}).values()
                for side in (parameter["minus"], parameter["plus"])
            ]
            if not failed:
                runs += [run["name"] for run in remedies.get(model, [])]
            for name in runs:
                if states.get(f"{i}_{name}") == "todo":
                    self.queue.drop(f"{i}_{name}")
                    models.pop(f"{i}_{name}", None)
                    dropped += 1
        if finished or dropped:
            perturb.save(cloudy_dir, plan)
            self._save_models(models)
            self._save_state(
                failures={
                    model: why
                    for model, why in (state.get("failures") or {}).items()
                    if states.get(model) == "failed"
                }
            )
        hows = {
            "clean": "finished cleanly",
            "warnings": "finished with warnings",
            "unintended": "stopped for an unintended reason",
        }
        message = ", ".join(
            f"{_count(finished[outcome], 'failed run')} {how}"
            for outcome, how in hows.items()
            if finished.get(outcome)
        )
        message = message or "every failed run crashed"
        if dropped:
            runs = _count(dropped, "queued run")
            message += f"; dropped {runs} they no longer need"
        log.info(f"Rechecked {self.name}: {message}")
        if not (finished or dropped or queued or records):
            return None
        return self._carry_on(
            state.get("rounds", []), state.get("round", 1), self._walltime()
        )

    def _resources(self, stage):
        """The Slurm resources of a finish or assembly job.

        Args:
            stage (str)
                "finish" or "assemble".

        Returns:
            dict
                The job's walltime, cores and memory.
        """
        if stage == "assemble":
            return self.config.run["assemble"]
        return {"walltime": FINISH_WALLTIME, "cores": 1}

    def _gather_records(self):
        """Add the workers' records (and lost claims) to models.json.

        The state file's ``failures`` lists the models given up on with why
        they last failed. The record files are left until the round's
        totals are saved (``_remove_records``), so a finish job that dies
        before then gathers them again.

        Returns:
            list of dict
                The records gathered.
        """
        records_dir = self._path("state")
        files = []
        if os.path.isdir(records_dir):
            files = sorted(
                os.path.join(records_dir, name)
                for name in os.listdir(records_dir)
                if name.endswith(".jsonl")
            )
        records = []
        for path in files:
            with open(path) as file:
                for line in file:
                    # A worker killed mid-write leaves a partial last line
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        models = self._load_models()
        for record in records:
            entry = models.setdefault(
                record["model"], {"state": "todo", "attempts": []}
            )
            # A finish stage that died after saving models.json gathers the
            # same records again
            if record not in entry["attempts"]:
                entry["attempts"].append(record)
        for model, state in self.queue.states().items():
            models.setdefault(model, {"attempts": []})["state"] = state
        self._save_models(models)

        # The grid points that failed (perturbed runs that failed are in
        # models.json and perturb.json)
        failures = {
            model: entry["attempts"][-1]["reason"]
            if entry["attempts"]
            else None
            for model, entry in models.items()
            if entry["state"] == "failed" and remedy.is_grid_point(model)
        }
        self._save_state(failures=failures)
        return records

    def _record_lost(self, lost):
        """Record lost claims beside the workers' records, as they're found.

        Their claims are already back in the queue, so a finish job that
        died before saving the round would otherwise forget them. Those
        whose worker Slurm killed for its memory are recorded as errors,
        not lost: a longer time limit wouldn't help them.

        Args:
            lost (dict)
                Each dead worker's models, from ``Queue.requeue_claims``.
        """
        if not lost:
            return
        # Killed for its memory isn't out of time: an error (see cloudy.work)
        try:
            out_of_memory = slurm.out_of_memory(lost)
        except (OSError, subprocess.CalledProcessError) as error:
            log.info(f"Couldn't ask sacct which ran out of memory: {error}")
            out_of_memory = set()
        os.makedirs(self._path("state"), exist_ok=True)
        found = _now()
        with open(self._path("state", LOST_RECORDS), "a") as file:
            for owner, models in lost.items():
                oom = owner in out_of_memory
                for model in models:
                    record = {
                        "model": model,
                        "owner": owner,
                        "result": "error" if oom else "lost",
                        "reason": "its job ran out of memory"
                        if oom
                        else "its job ended without stopping it",
                        "found": found,
                    }
                    file.write(json.dumps(record) + "\n")

    def _remove_records(self):
        """Remove the round's record files, once its totals are saved."""
        records_dir = self._path("state")
        if os.path.isdir(records_dir):
            for name in os.listdir(records_dir):
                if name.endswith(".jsonl"):
                    os.remove(os.path.join(records_dir, name))

    def _round_submitted(self):
        """Whether this round's workers have been submitted.

        Returns:
            bool
                False when a job died after starting the round (saving it
                in the state file) but before submitting its workers.
        """
        state = self._load_state()
        round_ = state.get("round", 1)
        return any(
            r["round"] == round_ and "array_job" in r
            for r in state.get("rounds", [])
        )

    def _stopped_workers(self):
        """``slurm.is_running``, once sacct sees every claim's worker stop.

        The finish job starts as the round's array ends, but sacct can
        still show its tasks running for a while under load, so it is asked
        again (SACCT_WAITS) before the finish takes them as running.

        Returns:
            callable
                Takes a claim's owner and returns whether it is running.
        """
        for n, wait in enumerate(SACCT_WAITS):
            time.sleep(wait)
            try:
                is_running = slurm.is_running()
                owners = {
                    name.rpartition("@")[2]
                    for name in self.queue.names("claimed")
                }
                if not any(map(is_running, owners)):
                    return is_running
            except subprocess.CalledProcessError as error:
                if n == len(SACCT_WAITS) - 1:
                    raise
                log.info(
                    f"sacct failed ({error.stderr.strip()}); asking again"
                )
                continue
            log.info("sacct still shows workers running; asking again")
        return is_running

    def _walltime(self):
        """This round's worker time limit, in seconds.

        Returns:
            int
                The state file's (grown) time limit, at most
                ``max_walltime`` (which may have been lowered since).
        """
        settings = self.config.run["cloudy"]
        return min(
            seconds(self._load_state().get("walltime", settings["walltime"])),
            seconds(settings["max_walltime"]),
        )

    def _longer_walltime(self):
        """The next round's longer time limit (s), or None if it can't grow.

        Returns:
            int
                This round's limit times ``walltime_growth``, at most
                ``max_walltime``; None if that is no longer than this one.
        """
        settings = self.config.run["cloudy"]
        walltime = self._walltime()
        longer = min(
            round(walltime * settings["walltime_growth"]),
            seconds(settings["max_walltime"]),
        )
        return longer if longer > walltime else None

    def _cloudy_params(self):
        """The Cloudy parameters: (fixed, varied), extra_config's winning.

        Returns:
            (dict, dict)
                The fixed and the varied parameters of config and
                extra_config together.
        """
        fixed, varied = {}, {}
        for key in ("config", "extra_config"):
            if self.cloudy[key] is not None:
                fixed_, varied_ = get_cloudy_params(
                    resolve_param_file(self.cloudy[key])
                )
                fixed |= fixed_
                varied |= varied_
        return fixed, varied

    def _required_extensions(self):
        """The Cloudy output files a model must write to succeed.

        Returns:
            list of str
                Their extensions (see ``required_extensions``).
        """
        return required_extensions(
            self.cloudy["include_spectra"],
            self.cloudy["include_intrinsic_lines"],
            self._cloudy_params()[0].get("geometry"),
        )

    def _log_round(self, rounds, records):
        """Log a round's table, run times and given-up models to run.log.

        Args:
            rounds (list of dict)
                Every round so far, the one just finished last.
            records (list of dict)
                The round's worker records.
        """
        rows = [round_row(r) for r in rounds if "queue" in r]
        log.info(
            f"Round {rounds[-1]['round']} has finished. The rounds so far:\n"
            + table(ROUND_COLUMNS, rows)
        )
        runs = [r for r in records if r["result"] in ("done", "failed")]
        if runs:
            times = sorted(r["seconds"] for r in runs)
            longest = max(runs, key=lambda r: r["seconds"])
            log.info(
                f"Cloudy run times this round: median "
                f"{duration(statistics.median(times))}, 95% under "
                f"{duration(times[int(0.95 * (len(times) - 1))])}, longest "
                f"{duration(longest['seconds'])} ({longest['model']})"
            )

        # Models that reached the zone limit and were run again in place
        for why in ("stop raised", "zone limit lifted"):
            again = sorted(
                r["model"] for r in runs if why in r.get("reruns", [])
            )
            if again:
                log.info(
                    f"{len(again)} models reached the zone limit and were "
                    f"run again with their {why}: {', '.join(again)}"
                )
        failures = self._load_state().get("failures", {})
        models = {r["model"] for r in records}
        self._log_failures(
            {m: why for m, why in failures.items() if m in models},
            "this round",
        )
        counts = rounds[-1]["queue"]
        log.info(
            f"{counts['done']} of {sum(counts.values())} models done, "
            f"{counts['failed']} failed, {counts['todo']} left to run; "
            f"{self._cpu_hours():.1f} CPU-hours of Cloudy so far"
        )

    def _log_failures(self, failures, when=""):
        """List (some of) the models that failed every attempt, with why.

        Args:
            failures (dict)
                Each model's reason for its last failure.
            when (str)
                Ends the line, e.g. "this round".
        """
        if not failures:
            return
        lines = [
            f"  {model}: {why}"
            for model, why in list(failures.items())[:LIST_FAILURES]
        ]
        if len(failures) > LIST_FAILURES:
            lines.append(
                f"  and {len(failures) - LIST_FAILURES} more (see state.yaml)"
            )
        models = _count(len(failures), "model")
        log.info(
            f"{models} failed every attempt {when}".rstrip()
            + " (with why the last failed):\n"
            + "\n".join(lines)
        )

    def _log_done(self):
        """Log the section's totals once its final grid is made."""
        state = self._load_state()
        counts = state.get("models", {})
        rounds = len([r for r in state.get("rounds", []) if "queue" in r])
        started = self.runner._load_state().get("started")
        since = f" over {duration(_elapsed(started))}" if started else ""
        # What the grid's points hold: Cloudy's results, interpolations
        # from perturbed runs, failures, or no Cloudy (below the threshold)
        with h5py.File(state["grid"], "r") as hdf:
            total = int(hdf["failures"].size)
            filled = {
                key: int(hdf[key][()].sum())
                for key in ("failures", "interpolated", "below_threshold")
                if key in hdf
            }
        ran = total - sum(filled.values())
        runs = sum(counts.values())
        log.info(
            f"Done: {ran} of {total} grid points from Cloudy, "
            f"{filled.get('interpolated', 0)} interpolated from perturbed "
            f"runs, {filled.get('failures', 0)} failed, "
            f"{filled.get('below_threshold', 0)} below the ionising "
            "threshold; "
            f"{_count(runs, 'Cloudy run')} in "
            f"{_count(rounds, 'round')}{since}, "
            f"{self._cpu_hours():.1f} CPU-hours. The grid is {state['grid']}"
        )

    def _cpu_hours(self):
        """The Cloudy run time recorded in models.json, in hours.

        Returns:
            float
                Every attempt's run time added up (h).
        """
        return (
            sum(
                attempt.get("seconds", 0)
                for entry in self._load_models().values()
                for attempt in entry["attempts"]
            )
            / 3600
        )

    def _job_name(self, stage):
        """A stage's job name, e.g. "R2-bc03-C1-Cloudy" (setup is round 0).

        Args:
            stage (str)
                The stage.

        Returns:
            str
                The job's name.
        """
        if stage == "start":
            # The section's setup runs in the run's start job
            return self.runner._job_name("start")
        state = self._load_state()
        kind = JOB_KINDS[stage]
        if stage == "work" and state.get("perturbing"):
            kind = PERTURB_KIND
        return (
            f"R{state.get('round', 1)}-{self.config.run['name']}-"
            f"{self.label}-{kind}"
        )

    def _load_models(self):
        """Every Cloudy model's state and attempts, from models.json.

        Returns:
            dict
                Each model's entry (empty when there's no models.json).
        """
        return _load(self._path("models.json"), json.load)

    def _save_models(self, models):
        """Write models.json.

        Args:
            models (dict)
                Every model's state and attempts.
        """
        _save(
            self._path("models.json"),
            # One line, as indenting takes the json module's slow encoder
            # (five times slower, with 1e5 models)
            lambda file: file.write(json.dumps(models)),
        )
