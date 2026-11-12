# -*- coding: utf-8 -*-
"""试车场静止条件实验 runner：格名/门限/环境读回（fail-closed）。"""
import importlib.util
import json
from pathlib import Path


def _mod():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "mpc_test", str(root / "scripts" / "m5_proving_conditions.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _report(ticks=12, true_n=12, cert=1.0):
    return {"summary": {
        "ticks": ticks, "true_pairs": true_n, "phantom_pairs": 0,
        "ambiguous_pairs": 0, "modes": {"pair": ticks},
        "cert_line_recall": {"both_hit_rate": cert},
    }}


def test_cell_names_and_grid_size():
    m = _mod()
    cells = list(m._cells())
    assert len(cells) == 12
    assert m._cell_name("night", "rain") == "gridmap_night_rain"


def _log(tmp_path, tod="12:00", tod_after="12:00:00", weather="-",
         weather_after="clear", readback_ok="1"):
    log = tmp_path / "x.run.log"
    log.write_text(f"[fsd-drive] environment -> tod={tod} weather={weather} "
                   f"applied_tod={tod_after} weather_after={weather_after} "
                   f"weather_readback_ok={readback_ok}\n",
                   encoding="utf-8")
    return log


def test_cell_cmd_is_static_12_ticks_without_goal(tmp_path):
    """预注册 §2：12 tick、静止、无 goal。

    探针的 --no-goal 是 BooleanOptionalAction 且 default=True；显式传
    --no-goal 会把它设成 False（反而生成 goal），所以命令里必须没有它。
    """
    m = _mod()
    cmd = m._cell_cmd("06:30", None, tmp_path / "x.json")
    assert "--no-goal" not in cmd
    assert cmd[cmd.index("--drive-seconds") + 1] == "12.0"
    assert cmd[cmd.index("--frames") + 1] == "12"


def test_score_pass(tmp_path):
    m = _mod()
    row = m._score_cell(_report(), _log(tmp_path))
    assert row["status"] == "PASS", row
    assert row["tod_after"] == "12:00:00"
    assert row["tod_matches"] is True
    assert row["weather_matches"] is True


def test_score_fail_on_true_rate(tmp_path):
    m = _mod()
    log = _log(tmp_path, weather="rainy", weather_after="rainy")
    row = m._score_cell(_report(ticks=12, true_n=5, cert=1.0), log)
    assert row["status"] == "FAIL", row


def test_score_unknown_without_readback(tmp_path):
    m = _mod()
    log = tmp_path / "x.run.log"
    log.write_text("[fsd-drive] no environment line\n", encoding="utf-8")
    row = m._score_cell(_report(), log)
    assert row["status"] == "UNKNOWN", row
    assert "tod_request_missing" in row["reasons"]
    assert "weather_readback_missing" in row["reasons"]


def test_score_unknown_without_weather_readback(tmp_path):
    """旧日志只有天气请求回声——不能当独立读回，必须 UNKNOWN（§6.4）。"""
    m = _mod()
    log = tmp_path / "x.run.log"
    log.write_text("[fsd-drive] environment -> tod=12:00 weather=rainy "
                   "applied_tod=12:00:00\n", encoding="utf-8")
    row = m._score_cell(_report(), log)
    assert row["status"] == "UNKNOWN", row
    assert "weather_readback_missing" in row["reasons"]


def test_score_unknown_on_tod_readback_mismatch(tmp_path):
    m = _mod()
    row = m._score_cell(_report(), _log(tmp_path, tod_after="12:01:30"))
    assert row["status"] == "UNKNOWN", row
    assert "tod_readback_mismatch" in row["reasons"]


def test_score_accepts_tod_within_one_minute(tmp_path):
    m = _mod()
    row = m._score_cell(_report(), _log(tmp_path, tod_after="12:00:59"))
    assert row["status"] == "PASS", row


def test_score_unknown_on_weather_mismatch(tmp_path):
    m = _mod()
    log = _log(tmp_path, weather="rainy", weather_after="foggy_morning")
    row = m._score_cell(_report(), log)
    assert row["status"] == "UNKNOWN", row
    assert "weather_readback_mismatch" in row["reasons"]


def test_score_clear_cell_rejects_rain_readback(tmp_path):
    m = _mod()
    row = m._score_cell(_report(), _log(tmp_path, weather_after="rainy"))
    assert row["status"] == "UNKNOWN", row
    assert "weather_readback_mismatch" in row["reasons"]


def test_score_clear_cell_accepts_checked_nil_readback(tmp_path):
    """clear 的引擎状态可以是 nil；查询成功即算有效读回。"""
    m = _mod()
    row = m._score_cell(_report(), _log(tmp_path, weather_after="?",
                                        readback_ok="1"))
    assert row["status"] == "PASS", row
    assert row["weather_readback_ok"] is True


def test_score_clear_cell_rejects_unchecked_nil_readback(tmp_path):
    m = _mod()
    row = m._score_cell(_report(), _log(tmp_path, weather_after="?",
                                        readback_ok="0"))
    assert row["status"] == "UNKNOWN", row
    assert "weather_readback_missing" in row["reasons"]


def test_score_rain_cell_rejects_nil_readback(tmp_path):
    m = _mod()
    row = m._score_cell(_report(), _log(
        tmp_path, weather="rainy", weather_after="?", readback_ok="1"))
    assert row["status"] == "UNKNOWN", row
    assert "weather_readback_mismatch" in row["reasons"]


def test_score_unknown_on_too_few_ticks(tmp_path):
    m = _mod()
    row = m._score_cell(_report(ticks=3, true_n=3), _log(tmp_path))
    assert row["status"] == "UNKNOWN", row


def test_runner_keeps_drive_log_for_env_readback():
    """runner 的 stdout 必须写 .probe.log；.run.log 是探针保存的 drive 输出。"""
    src = (Path(__file__).resolve().parents[1]
           / "scripts" / "m5_proving_conditions.py").read_text("utf-8")
    assert '".probe.log"' in src
    assert '".run.log").write_text' not in src


def test_run_handles_cell_timeout_and_continues(tmp_path, monkeypatch, capsys):
    """单格挂死→整树清理、写 .probe.log、rc=-9，并继续下一格。"""
    import json

    m = _mod()
    monkeypatch.setattr(m, "OUT_DIR", tmp_path)
    calls = []

    def fake_cell(cmd, *, timeout_s, log_path):
        calls.append((cmd, timeout_s))
        if len(calls) == 1:
            log_path.write_text("partial stdout\n--- stderr ---\n"
                                "partial stderr\n--- timeout (12.5s) ---\n",
                                encoding="utf-8")
            return -9, "", "", True
        log_path.write_text("ok out\n", encoding="utf-8")
        return 0, "", "", False

    monkeypatch.setattr(m, "_run_cell_process", fake_cell)
    assert m.run("clear", cell_timeout_s=12.5) == 0
    assert len(calls) == 4  # dawn/noon/dusk/night × clear 全部跑完，未被第 1 格卡死
    assert all(t == 12.5 for _, t in calls)

    probe_log = (tmp_path / "gridmap_dawn_clear.probe.log").read_text("utf-8")
    assert "partial stdout" in probe_log
    assert "timeout (12.5s)" in probe_log

    out_lines = capsys.readouterr().out
    rows = json.loads(out_lines[out_lines.index("[\n"):])
    assert rows[0]["cell"] == "gridmap_dawn_clear"
    assert rows[0]["rc"] == -9 and rows[0]["timeout"] is True
    assert rows[1]["rc"] == 0


def test_run_writes_to_explicit_out_dir_without_touching_default(
        tmp_path, monkeypatch):
    """§6.4 重核写新目录：旧格产物与 sentinel 都不能被碰。"""
    m = _mod()
    default = tmp_path / "old"
    default.mkdir()
    sentinel = default / "keep.json"
    sentinel.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(m, "OUT_DIR", default)

    def fake_cell(cmd, *, timeout_s, log_path):
        log_path.write_text("ok out\n", encoding="utf-8")
        return 0, "", "", False

    monkeypatch.setattr(m, "_run_cell_process", fake_cell)
    new = tmp_path / "recheck"
    assert m.run("clear", cell_timeout_s=1.0, out_dir=new) == 0
    assert (new / "gridmap_dawn_clear.probe.log").exists()
    assert not (default / "gridmap_dawn_clear.probe.log").exists()
    assert sentinel.read_text(encoding="utf-8") == "{}"


def test_score_writes_table_to_explicit_out_dir(tmp_path):
    m = _mod()
    assert m.score(out_dir=tmp_path) == 0
    table = json.loads((tmp_path / "conditions_table.json").read_text("utf-8"))
    assert table["counts"]["UNKNOWN"] == 12


def test_timeout_path_kills_whole_process_tree(tmp_path, monkeypatch):
    """超时必须杀进程树（taskkill /T），否则 drive/引擎残留占端口。"""
    import subprocess

    m = _mod()
    killed = []

    class FakeProc:
        pid = 4242
        returncode = None
        timed_out = False

        def wait(self, timeout=None):
            if timeout is not None and not self.timed_out:
                self.timed_out = True
                raise subprocess.TimeoutExpired(cmd="x", timeout=timeout)
            self.returncode = -9 if self.timed_out else 0
            return self.returncode

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(m.subprocess, "Popen", lambda *a, **k: FakeProc())
    monkeypatch.setattr(m, "_game_pids", lambda: set())
    monkeypatch.setattr(m, "_kill_tree", lambda pid: killed.append(pid))
    monkeypatch.setattr(m, "_kill_new_game_pids", lambda before: None)
    rc, _out, _err, timed_out = m._run_cell_process(
        ["x"], timeout_s=0.01, log_path=tmp_path / "x.log")
    assert timed_out is True and rc == -9
    assert killed == [4242]


def test_success_path_kills_new_game_processes(tmp_path, monkeypatch):
    """attach 模式下 drive 不拥有引擎；成功格也必须由 runner 清掉。"""
    m = _mod()
    killed = []

    class FakeProc:
        pid = 4243
        returncode = 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(m.subprocess, "Popen", lambda *a, **k: FakeProc())
    monkeypatch.setattr(m, "_game_pids", lambda: {4243})
    monkeypatch.setattr(m, "_kill_new_game_pids",
                        lambda before: killed.append(before))
    rc, _out, _err, timed_out = m._run_cell_process(
        ["x"], timeout_s=1.0, log_path=tmp_path / "x.log")
    assert rc == 0 and timed_out is False
    assert killed == [{4243}]




def test_kill_tree_decodes_native_taskkill_output(monkeypatch):
    """taskkill 的 GBK 输出必须 replace 解码，不能抛 UnicodeDecodeError。"""
    m = _mod()
    calls = []
    monkeypatch.setattr(m.os, "name", "nt")
    monkeypatch.setattr(m.subprocess, "run",
                        lambda *a, **k: calls.append((a, k)))
    m._kill_tree(1234)
    assert calls and calls[0][1].get("encoding") == "utf-8"
    assert calls[0][1].get("errors") == "replace"


def test_wait_engine_gone_returns_when_clean(monkeypatch):
    m = _mod()
    monkeypatch.setattr(m, "_game_pids", lambda: set())
    assert m._wait_engine_gone(0.1) is True


def test_wait_engine_gone_times_out(monkeypatch):
    m = _mod()
    monkeypatch.setattr(m, "_game_pids", lambda: {1})
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    t = [0.0]

    def _fake_time():
        t[0] += 1.0
        return t[0]

    monkeypatch.setattr(m.time, "time", _fake_time)
    assert m._wait_engine_gone(3.0) is False
