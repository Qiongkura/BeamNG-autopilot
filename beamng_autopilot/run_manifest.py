"""Per-run provenance manifest (plan P0-1 / P0-2).

Every closed-loop run must be reproducible from its own record.  Until
now a run left a telemetry JSON and a scorecard, and nothing said WHICH
code, WHICH switch values, WHICH model and WHICH process produced them -
so "same configuration" was an assumption, and a difference between two
runs could not be attributed to the variable under test.

The manifest is that record:

* **code** - commit, branch, and the dirty working-tree paths (a run from
  a dirty tree is not reproducible from the commit alone).
* **switches** - every ``BEAMNG_*`` variable's RESOLVED value, including
  the ones declared in the code but not set (reported as ``None``, i.e.
  "the module default is in force", which is not the same as an explicit
  ``0``).
* **artifacts** - model/weight files by size, mtime and a short digest.
* **process** - pid, creation time and command line of the controller.
* **exclusivity** - any OTHER process that looks like a controller.  The
  game API accepts one client per port, so two controllers silently
  interleave two teleports on one vehicle; that contamination was found
  once already by comparing log mtimes, which only works when the runs
  happen to overlap to the second.  This asks the OS instead.

Pure logic, no game: every function takes its inputs (root, env, process
list) as arguments so it can be tested without a running BeamNG.
"""
from __future__ import annotations

import errno
import hashlib
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

# Every switch the code declares, so one that is merely UNSET still
# appears in the manifest instead of vanishing.  Grouped for readability;
# both groups are recorded identically.
BEHAVIOUR_SWITCHES = (
    "BEAMNG_ASYNC_HEADS",
    "BEAMNG_BODY_COVERAGE_GATE",
    "BEAMNG_CENTRE_HOLD",
    "BEAMNG_CONTROL_SUBSTEP",
    "BEAMNG_DASHED_RECOVERY",
    "BEAMNG_DRIVE_MODES",
    "BEAMNG_HOLD_OBS_WINDOW",
    "BEAMNG_LANE_GEOM",
    "BEAMNG_LANE_PAVEMENT_GATE_NO_OCC",
    "BEAMNG_LANE_HOLD_NONE_FRAMES",
    "BEAMNG_LANE_REF_SLEW",
    "BEAMNG_LATERAL_RL",
    "BEAMNG_LONG_PLAN",
    "BEAMNG_MARK_CLASS",
    "BEAMNG_NEARFIELD_CAM",
    "BEAMNG_NEARFIELD_EVERY_N",
    "BEAMNG_PAVED_LANE",
    "BEAMNG_PLC_ON_SENSOR_LANE",
    "BEAMNG_REF_STABILITY",
    "BEAMNG_ROAD_SURFACE_GATE",
    "BEAMNG_SCHED_KEEPALIVE",
    "BEAMNG_SEG_PROB_GATE",
    "BEAMNG_SEG_ZONES",
    "BEAMNG_STATIONARY_RECENTRE",
    "BEAMNG_STEER_BLEND",
    "BEAMNG_YELLOW_FUSION",
)
ENVIRONMENT_VARS = (
    "BEAMNG_HOME",
    "BEAMNG_PORT",
    "BEAMNG_PROCESS_NAMES",
    "BEAMNG_PROCS",
    "BEAMNG_RUNTIME",
    "BEAMNG_TECH_HOME",
    "BEAMNG_TECH_PORT",
    "BEAMNG_TECH_USER",
    "BEAMNG_USER",
)
DECLARED_SWITCHES = BEHAVIOUR_SWITCHES + ENVIRONMENT_VARS

# Known entry points able to write controls, teleport or start vehicle AI.
# Presence is a potential conflict, not proof of an input being applied.
CONTROLLER_MARKERS = (
    "m5_fsd_drive",
    "m5_cq_fsd_drive",
    "m5_fsd_benchmark",
    "m5_drive_test",
    "m5_e2e_test",
    "m5_shadow_drive",
    "m5_autopilot",
    "m5_launcher",
    "fsd_drive",
    "m5_collect_seg", "m5_collect_seg_ring",
    "m5_native536_p1_pilot_collect", "m5_native536_p1_pilot_collect_v2",
    "m5_native536_p1_scaleup_collect", "m5_native536_p1_scaleup_collect_v2",
    "m5_native536_p1_prescreen", "m5_native536_p1_scaleup_prescreen_v2",
    "m5_controlled_scenes", "m5_ctrl_probe", "m5_emergency_stop",
    "m5_gearbox_diag", "m5_handover_test", "m5_live_planner_diag",
    "m5_live_route_probe", "m5_loop_probe", "m5_map_frame_dump",
    "m5_map_photo_tour", "m5_natural_lane_probe", "m5_obstacle_test",
    "m5_steer_sign_probe", "m5_twitch_verify", "m5_wall_route_probe",
    "m5_watchdog_probe",
)


class ExclusivityUnavailable(RuntimeError):
    """The process list could not be read; absence of rivals is unverified."""


# Files whose identity must be part of the record.  Missing entries are
# reported as absent, not skipped silently.
DEFAULT_ARTIFACTS = (
    "weights/tech_smallgrid.pt",
    "logs/m4_dqn/dqn_decision.zip",
)

# Digesting a multi-hundred-MB checkpoint on every run start is not worth
# it; above this the manifest records size + mtime and says the digest was
# skipped rather than pretending it was verified.
HASH_MAX_BYTES = 32 * 1024 * 1024


def switch_state(env: dict | None = None) -> dict:
    """Resolved value of every switch: ``None`` means "not set".

    ``None`` is the honest reading of "the module default is in force",
    and it is deliberately distinct from an explicit ``"0"``.
    """
    e = os.environ if env is None else env
    seen = {k: v for k, v in e.items() if str(k).startswith("BEAMNG_")}
    names = sorted(set(DECLARED_SWITCHES) | set(seen))
    return {name: seen.get(name) for name in names}


def _git(root: Path, *args: str) -> str | None:
    try:
        p = subprocess.run(("git",) + args, cwd=str(root),
                           capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    return p.stdout if p.returncode == 0 else None


def git_state(root) -> dict:
    """Commit / branch / dirty paths for the working tree at ``root``.

    ``dirty`` lists the paths git reports as modified or untracked: a run
    whose code does not match its commit cannot be reproduced from that
    commit, so the paths are part of the record.  An untracked
    ``.workbuddy-ai/`` is expected and harmless, but it is still listed
    rather than filtered - a filter would need a judgement this layer
    should not make.
    """
    root = Path(root)
    out: dict = {"root": str(root)}
    commit = _git(root, "rev-parse", "HEAD")
    out["commit"] = commit.strip() if commit else None
    out["commit_short"] = out["commit"][:7] if out["commit"] else None
    subject = _git(root, "log", "-1", "--pretty=%s")
    out["head_subject"] = subject.strip() if subject else None
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    out["branch"] = branch.strip() if branch else None
    status = _git(root, "status", "--porcelain")
    dirty: list[str] = []
    if status:
        for line in status.splitlines():
            if len(line) > 3:
                dirty.append(line[3:].strip())
    out["dirty"] = dirty
    out["dirty_count"] = len(dirty)
    # Ahead/behind needs an upstream; a local-only branch has none.
    counts = _git(root, "rev-list", "--left-right", "--count",
                  "@{u}...HEAD")
    if counts:
        parts = counts.split()
        if len(parts) == 2:
            out["behind"] = int(parts[0])
            out["ahead"] = int(parts[1])
    return out


def artifact_identity(paths=DEFAULT_ARTIFACTS, root=None) -> dict:
    """Size / mtime / short digest for each artifact that exists."""
    base = Path(root) if root is not None else Path(".")
    out: dict = {}
    for rel in paths:
        p = base / rel
        rec: dict = {"path": str(rel), "present": p.is_file()}
        if not rec["present"]:
            out[str(rel)] = rec
            continue
        try:
            st = p.stat()
            rec["size"] = int(st.st_size)
            rec["mtime"] = round(float(st.st_mtime), 3)
            if st.st_size <= HASH_MAX_BYTES:
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                rec["sha256"] = h.hexdigest()[:16]
            else:
                rec["sha256"] = None
                rec["hash_skipped"] = f"size > {HASH_MAX_BYTES} bytes"
        except Exception as exc:
            rec["error"] = str(exc)
        out[str(rel)] = rec
    return out


def process_identity(pid: int | None = None) -> dict:
    """pid / creation time / command line of this controller."""
    pid = os.getpid() if pid is None else int(pid)
    rec: dict = {"pid": pid, "wall_time": round(time.time(), 3)}
    try:
        import psutil
    except Exception:
        rec["error"] = "psutil unavailable"
        return rec
    try:
        p = psutil.Process(pid)
        rec["create_time"] = round(float(p.create_time()), 3)
        rec["name"] = p.name()
        rec["cmdline"] = list(p.cmdline())
    except Exception as exc:
        rec["error"] = str(exc)
    return rec


def own_process_lineage(pid: int | None = None) -> set:
    r"""This process and its ancestors.

    On Windows ``.venv\Scripts\python.exe`` is a shim: it spawns the real
    interpreter as a CHILD, so the shim is this process's parent and
    carries the same command line.  Excluding only ``os.getpid()``
    therefore reports your own launcher as a second controller and every
    run refuses to start - which is what happened on the first live
    attempt (pid 36168 was this process's own parent).

    Only the ancestors are excluded.  A second controller started from the
    same shell is a SIBLING and must still be reported.
    """
    me = os.getpid() if pid is None else int(pid)
    kin = {me}
    try:
        import psutil
    except ImportError:                        # 没装 psutil：只保护自己
        return kin
    try:
        for parent in psutil.Process(me).parents():
            kin.add(parent.pid)
    except psutil.Error:
        # 父链读不到是**预期内**的（权限受限 / 进程已退出 / 注入的假 pid）。
        # 这里只收窄到 psutil 自己的异常：别的错误说明这段代码坏了，
        # 应当冒出去，而不是被静默当成"没有父进程"。
        pass
    return kin


def _entrypoint(argv) -> str:
    """Match the invoked script/module, never a test path or output name."""
    def leaf(arg):
        return str(arg).strip('"').replace("\\", "/").rsplit("/", 1)[-1].casefold()

    exe = leaf(argv[0]).removesuffix(".exe")
    if not re.fullmatch(r"(?:py|pythonw?)(?:[0-9.]+)?", exe):
        return exe.removesuffix(".py")
    args = iter(argv[1:])
    for arg in args:
        if arg in ("-c", "-"):
            return ""
        if arg in ("-W", "-X", "--check-hash-based-pycs"):
            next(args, None)
        elif arg == "-m":
            return str(next(args, "")).rsplit(".", 1)[-1].casefold()
        elif not str(arg).startswith("-"):
            return leaf(arg).removesuffix(".py").removesuffix(".pyw")
    return ""


class ControlLease:
    """Non-blocking process lock for one local BeamNG control port.

    Reserve the port before a map load or attach can change the active
    vehicle. A reader does not need a lease. Retain the file in the OS
    temp directory: unlinking it would let another opener lock a new inode
    while the old one is still held. Process exit releases the kernel lock.
    """

    def __init__(self, port: int):
        if type(port) is not int or not 0 < port <= 65535:
            raise ValueError("invalid simulator port")
        self.port = port
        self._file = None

    def acquire(self) -> dict:
        if self._file is not None:
            raise RuntimeError("controller already owns this lease")
        result = {"port": self.port, "pid": os.getpid(), "acquired": False}
        try:
            path = Path(tempfile.gettempdir()) / f"beamng-autopilot-{self.port}.lock"
            self._file = path.open("a+b")
            self._file.seek(0)
            self._try_lock(self._file.fileno())
        except (OSError, ImportError) as exc:
            busy = self._file is not None and getattr(exc, "errno", None) in (
                errno.EAGAIN, errno.EACCES, errno.EDEADLK)
            self.close()
            return dict(result, status="conflict" if busy else "unknown", reason=str(exc))
        return dict(result, acquired=True, status="ok")

    @staticmethod
    def _try_lock(fd):
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None


def _process_snapshot() -> list:
    try:
        import psutil
    except ImportError as exc:
        raise ExclusivityUnavailable(
            "psutil missing; controller exclusivity is UNKNOWN") from exc
    try:
        return list(psutil.process_iter(
            attrs=["pid", "name", "cmdline", "create_time"]))
    except psutil.Error as exc:
        raise ExclusivityUnavailable(
            f"process enumeration failed: {exc}") from exc


def other_controller_processes(pid: int | None = None,
                               procs=None, kin: set | None = None
                               ) -> list[dict]:
    """Other processes that look like a controller on this machine.

    The exclusivity evidence P0-2 asks for.  Two controllers on one port
    drive the same vehicle through two teleports, and the resulting run
    belongs to neither experiment - the earlier detection method compared
    log mtimes, which only fires when the two runs overlap to the second.
    ``procs`` injects a fake process list; ``kin`` is the self-pid set.
    """
    kin = own_process_lineage(pid) if kin is None else set(kin)
    found: list[dict] = []
    unreadable = []
    if procs is None:
        procs = _process_snapshot()
    for p in procs or ():
        try:
            info = p.info if hasattr(p, "info") else dict(p)
        except (AttributeError, TypeError, ValueError):
            # 注入的假进程可能不是映射；故意跳过，别的异常不吞。
            continue
        try:
            ppid = int(info.get("pid"))
        except (TypeError, ValueError):
            continue
        if ppid in kin:
            continue
        cmd = info.get("cmdline") or []
        if not cmd or not isinstance(cmd, (list, tuple)):
            # OS services regularly hide their arguments. An unreadable
            # Python process may be the competing controller itself.
            if re.fullmatch(r"(?:py|pythonw?)(?:[0-9.]+)?(?:\.exe)?",
                            str(info.get("name") or "").casefold()):
                unreadable.append(ppid)
            continue
        if _entrypoint(cmd) not in CONTROLLER_MARKERS:
            continue
        rec = {"pid": ppid, "cmdline": [str(c) for c in cmd]}
        ct = info.get("create_time")
        if isinstance(ct, (int, float)):
            rec["create_time"] = round(float(ct), 3)
        found.append(rec)
    if unreadable and not found:
        raise ExclusivityUnavailable(f"unreadable Python command line: {unreadable}")
    return sorted(found, key=lambda r: r["pid"])


def exclusivity(pid: int | None = None, procs=None) -> dict:
    """Is this the only controller?  Unreadable process state is NOT "alone".

    ``status`` is one of ``ok`` / ``conflict`` / ``unknown``.  A missing
    psutil or a failed process enumeration previously returned an empty list,
    which downstream read as ``ok=True`` - exactly the fail-open this gate
    exists to prevent.
    """
    try:
        others = other_controller_processes(pid=pid, procs=procs)
    except ExclusivityUnavailable as exc:
        return {"ok": False, "status": "unknown", "reason": str(exc),
                "others": []}
    return {"ok": not others,
            "status": "ok" if not others else "conflict",
            "others": others}


def tech_version(home) -> str | None:
    """BeamNG.tech version, read off the install directory name.

    There is no version API on the connector, so the install path is the only
    place the version is written down - the default is
    ``G:\\BeamNG.tech.v0.38.5.0``.  A run from a different Tech build is a
    different experiment, and nothing in the telemetry said which build it
    was.  Returns ``None`` rather than guessing when the path carries no
    version.
    """
    if home is None:
        return None
    text = str(home)
    m = re.search(r"[vV](\d+(?:\.\d+)+)", text)
    return f"v{m.group(1)}" if m else None


def build_manifest(root=None, *, run: dict | None = None,
                   artifacts=DEFAULT_ARTIFACTS,
                   env: dict | None = None,
                   procs=None, pid: int | None = None,
                   tech_home=None) -> dict:
    """The whole record for one run.

    ``run`` carries what only the caller knows: scenario, spawn pose,
    goal, traffic/seed, warmup, vehicle id, session state.
    """
    base = Path(root) if root is not None else Path(".")
    home = tech_home
    if home is None and env:
        home = env.get("BEAMNG_TECH_HOME")
    return {
        "manifest_version": 1,
        "created_wall": round(time.time(), 3),
        "git": git_state(base),
        "switches": switch_state(env),
        "artifacts": artifact_identity(artifacts, root=base),
        "process": process_identity(pid),
        "exclusivity": exclusivity(pid=pid, procs=procs),
        "tech": {"home": str(home) if home is not None else None,
                 "version": tech_version(home)},
        "run": dict(run or {}),
    }
