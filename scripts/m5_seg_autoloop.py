"""T14 阶段 D 的离线入口：审计 → 提议 → 成对评估 → 硬门槛判定 → 重放。

薄入口：只解析参数、调用 ``beamng_autopilot.experiments`` 里的库件，并把每一步
写进事件流（``logs/experiments/<run_id>/events.jsonl``）。

子命令：

* ``audit``    —— 建不可变数据版本 + 逐通道覆盖；**没有可靠漆线真值时进复核队列**
  （``needs_review``）而不是硬着头皮训练；
* ``propose``  —— 从评估产物分桶错误，给出**一次只改一个因子**的有限提议；
* ``evaluate`` —— 成对 seed 比较 + 事前冻结的硬门槛 → ``rejected`` /
  ``needs_evidence`` / ``shadow_candidate``（绝不覆盖生产模型）；
* ``replay``   —— 用同一批输入重算决策，验证"相同输入 → 相同决策与理由"；
* ``run --once --dry-run`` —— 资源门 + 单实例锁 + 命令清单，**不执行**。

为什么 dry-run 是默认：方案规定"先 ``--once --dry-run`` 验证将执行的命令与
数据流，再允许常驻"，且在两个运行参数（是否允许无人值守启动游戏、空闲窗口/
每日 GPU 上限）确定前不起常驻任务。
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot import config  # noqa: E402
from beamng_autopilot.experiments.controller import (  # noqa: E402
    InstanceLock, LoopConfig, RoundRecord, plan_once, probe_resources,
    resource_gate, should_stop,
)
from beamng_autopilot.experiments.events import Event, EventLog, metric  # noqa: E402
from beamng_autopilot.experiments.gates import (  # noqa: E402
    Thresholds, decide, paired_compare, threshold_violations,
)
from beamng_autopilot.experiments.manifest import DatasetManifest  # noqa: E402
from beamng_autopilot.experiments.proposer import (  # noqa: E402
    bucket_errors, load_eval_artifacts, needs_review, propose,
)

THRESHOLDS_DIR = ROOT / "docs"


def newest_thresholds_file() -> Path | None:
    """取版本号最高的冻结阈值文件（`t14_thresholds[_vN].json`）。"""
    import re
    best, best_v = None, -1
    for f in THRESHOLDS_DIR.glob("t14_thresholds*.json"):
        m = re.search(r"_v(\d+)", f.name)
        v = int(m.group(1)) if m else 1
        if v > best_v:
            best, best_v = f, v
    return best


def exp_dir(run_id: str) -> Path:
    return Path(config.LOGS_DIR) / "experiments" / run_id


def _log(run_id: str) -> EventLog:
    return EventLog(exp_dir(run_id))


def _ev(run_id: str, phase: str, status: str, *, candidate: str = "loop",
        seed: int = 0, dataset: str = "", note: str = "", **kw) -> Event:
    return Event(run_id=run_id, candidate_id=candidate, dataset_id=dataset,
                 config_hash=Thresholds().config_hash, seed=seed, phase=phase,
                 status=status, note=note, **kw)


def thresholds(path: Path | None = None) -> Thresholds:
    """读冻结阈值（默认取版本最高的那份），并**校验文件里的 config_hash**。

    冻结的意义在于"搜到一半不能改阈值"；如果只读值不校验，手改一个数字
    也不会被发现。哈希不符时直接拒绝，让人去开新版本。
    """
    p = Path(path) if path else newest_thresholds_file()
    if p is not None and p.exists():
        blob = json.loads(p.read_text(encoding="utf-8"))
        t = Thresholds(**{k: v for k, v in blob.get("thresholds", {}).items()
                          if k in Thresholds.__dataclass_fields__})
        stored = blob.get("config_hash")
        if stored and stored != t.config_hash:
            raise ValueError(
                f"{p} 里的 config_hash={stored} 与内容算出的 "
                f"{t.config_hash} 不符：阈值文件被改过。冻结协议要求**开一个新"
                f"版本文件**（docs/t14_thresholds_vN.json，N 递增），不能原地改。")
        return t
    return Thresholds()


# ---------------------------------------------------------------------------
def cmd_audit(args) -> int:
    mf = DatasetManifest.build([Path(r) for r in args.runs], root=ROOT,
                               dev_groups=args.dev_group,
                               final_groups=args.final_group)
    audit, coverage = mf.audit(), mf.coverage()
    out = exp_dir(args.run_id)
    out.mkdir(parents=True, exist_ok=True)
    mf.save(out / "dataset.json", force=True)
    (out / "coverage.json").write_text(
        json.dumps({"audit": audit, "coverage": coverage, "groups": mf.groups},
                   indent=1, ensure_ascii=False), encoding="utf-8")
    log = _log(args.run_id)
    log.append(_ev(args.run_id, "queued", "start", dataset=mf.dataset_id,
                   note=f"runs={len(args.runs)}"))
    log.append(_ev(args.run_id, "auditing", "started", dataset=mf.dataset_id,
                   note="逐通道覆盖 + 泄漏 + 身份检查"))
    trainable = coverage.get("train", {}).get("trainable_frames", 0)
    paint_ok = coverage.get("train", {}).get("paint_valid_frames", 0)
    if not trainable:
        log.append(_ev(args.run_id, "auditing", "no_trainable_data",
                       dataset=mf.dataset_id,
                       note="没有任何通道有可用真值：停止，不训练"))
        print("[autoloop] 审计失败：没有可用真值，停止")
        return 2
    if not paint_ok and not args.allow_road_only:
        # 方案的准入门：有 Tech annotation 但无可靠标线真值 -> 进复核队列
        log.append(_ev(args.run_id, "needs_review", "paint_truth_missing",
                       dataset=mf.dataset_id,
                       note=("有 Tech annotation 但无可靠标线真值：标线通道被屏蔽，"
                             "需人工修订或单独验证的模拟器真值；"
                             "用 --allow-road-only 可只做路面通道实验")))
        print("[autoloop] 审计：标线真值不可用 -> needs_review（未训练）")
        return 3
    log.append(_ev(args.run_id, "training", "ready", dataset=mf.dataset_id,
                   note=f"trainable={trainable} paint_ok={paint_ok}"))
    print(f"[autoloop] 审计通过：dataset_id={mf.dataset_id[:16]} "
          f"trainable={trainable} paint_ok={paint_ok} "
          f"rejected={audit['n_rejected']}")
    return 0


def cmd_propose(args) -> int:
    artifacts = load_eval_artifacts(args.eval_dir)
    buckets = bucket_errors(pixel=artifacts.get("pixel"),
                            identity=artifacts.get("identity"))
    review = needs_review(buckets)
    history = []
    log = _log(args.run_id)
    for e in log.replay()["events"]:
        if e.phase == "training" and e.status == "ready":
            pass
    dataset = {"n_train_frames": args.n_train_frames}
    champ = {"steps": args.champion_steps, "epochs": args.champion_epochs}
    props = propose(buckets=buckets, dataset=dataset, champion=champ,
                    max_proposals=args.max_proposals, history=history)
    out = exp_dir(args.run_id)
    out.mkdir(parents=True, exist_ok=True)
    blob = {"buckets": [b.as_dict() for b in buckets],
            "needs_review": review,
            "proposals": [p.as_dict() for p in props],
            "champion": champ, "dataset": dataset,
            "inputs": {"eval_dir": str(args.eval_dir)}}
    (out / "proposals.json").write_text(
        json.dumps(blob, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[autoloop] 错误桶 {len(buckets)} 个，其中 {len(review)} 类"
          f"缺可信真值 -> 复核队列")
    for b in buckets:
        print(f"  {b.name:26s} n={b.count:6d} rate={b.rate}")
    for p in props:
        print(f"  提议 {p.candidate_id} 族={p.family} 因子={p.factor}")
    if review:
        print("[autoloop] 复核队列（不得直接当负例训练）：")
        for r in review:
            print(f"  {r['name']}: {r['count']} -> {r['why'][:70]}")
    (exp_dir(args.run_id) / "proposals.json").write_text(
        json.dumps(blob, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


def cmd_evaluate(args) -> int:
    """成对 seed 比较 + 冻结硬门槛 -> 判定（不覆盖生产模型）。"""
    pairings = json.loads(Path(args.pairings).read_text(encoding="utf-8"))
    hard = (json.loads(Path(args.hard_gate).read_text(encoding="utf-8"))
            if args.hard_gate else {})
    t = thresholds(Path(args.thresholds) if args.thresholds else None)
    compared = {}
    for name, spec in pairings.items():
        compared[name] = paired_compare(
            name, spec.get("champion", []), spec.get("candidate", []),
            lower_is_better=bool(spec.get("lower_is_better", False)))
    violations = threshold_violations(hard, t)
    missing = [k for k, v in compared.items() if not v.get("n")]
    decision = decide(pairings=compared, thresholds=t,
                      missing_metrics=missing,
                      production_mismatch=bool(args.production_mismatch),
                      definition_drift=bool(args.definition_drift),
                      hard_gate_violations=violations)
    out = exp_dir(args.run_id)
    out.mkdir(parents=True, exist_ok=True)
    blob = {"candidate_id": args.candidate_id, "thresholds": {
        "config_hash": t.config_hash,
        "source": str(Path(args.thresholds) if args.thresholds
                      else newest_thresholds_file() or "code defaults")},
        "pairings": compared, "hard_gate_violations": violations,
        "decision": decision}
    # 事件先落、判定后落：反过来一旦状态机拒绝迁移，就会出现"有判定文件
    # 却没有对应事件"的分叉（实测踩到过）。
    log = _log(args.run_id)
    last = log.last()
    try:
        if last is None:
            # 新 run：按状态机的合法路径走到 evaluating
            for phase, status, note in (
                    ("queued", "start", "候选评估"),
                    ("auditing", "started", "输入与硬门槛检查"),
                    ("training", "done", "候选权重已产出（由训练侧记录）"),
                    ("evaluating", "evaluated", "")):
                log.append(_ev(args.run_id, phase, status,
                               candidate=args.candidate_id, note=note))
        else:
            log.append(_ev(args.run_id, "evaluating", "evaluated",
                           candidate=args.candidate_id,
                           metrics={k: metric(v.get("mean_delta"), "delta",
                                              missing="" if v.get("n")
                                              else "未测")
                                    for k, v in compared.items()},
                           note="; ".join(decision["reasons"])[:200]))
        log.append(_ev(args.run_id, decision["decision"], "decided",
                       candidate=args.candidate_id,
                       note="; ".join(decision["reasons"])[:200]))
    except ValueError as exc:
        print(f"[autoloop] 状态机拒绝本次判定：{exc}")
        print("  该 run 处于待复核/终态时不能再评估：先补真值重新审计"
              "（needs_review -> auditing），或换一个 run-id。")
        return 2
    dec_path = out / f"decision_{args.candidate_id}.json"
    dec_path.write_text(json.dumps(blob, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(f"[autoloop] {args.candidate_id} -> {decision['decision']}")
    for r in decision["reasons"]:
        print(f"  - {r}")
    if violations:
        print(f"  硬门槛违反 {len(violations)} 项：{violations}")
    print(f"[autoloop] 判定 -> {dec_path}")
    # 退出码要让控制器能分辨："证据不足"不是成功也不是淘汰
    return {"shadow_candidate": 0, "rejected": 1,
            "needs_evidence": 3}.get(decision["decision"], 1)


def cmd_replay(args) -> int:
    """同一批输入重算决策：必须逐字相同，否则说明判定里混进了不确定量。"""
    log = _log(args.run_id)
    decs = sorted(exp_dir(args.run_id).glob("decision_*.json"))
    if not decs:
        print("[autoloop] 没有可重放的判定（先跑 evaluate）")
        return 2
    same, diff = 0, []
    for p in decs:
        blob = json.loads(p.read_text(encoding="utf-8"))
        t = thresholds(
            Path(blob["thresholds"]["source"])
            if Path(blob["thresholds"]["source"]).exists() else None)
        compared = {name: spec for name, spec in blob["pairings"].items()}
        again = decide(pairings=compared, thresholds=t,
                       missing_metrics=[k for k, v in compared.items()
                                        if not v.get("n")],
                       hard_gate_violations=blob["hard_gate_violations"])
        if again == blob["decision"]:
            same += 1
        else:
            diff.append({"file": p.name, "was": blob["decision"],
                         "now": again})
    print(f"[autoloop] 重放 {len(decs)} 个判定：相同 {same}，不同 {len(diff)}")
    for d in diff:
        print(f"  {d['file']}: 决策或理由不一致 -> 判定不可复现")
    return 0 if not diff else 1


def cmd_run(args) -> int:
    cfg_path = Path(args.config)
    cfg = (LoopConfig.load(cfg_path) if cfg_path.exists()
           else LoopConfig(dry_run=True))
    if args.dry_run:
        cfg = LoopConfig(**{**cfg.__dict__, "dry_run": True})
    st = probe_resources(disk_path=ROOT,
                         gpu_minutes_today=args.gpu_minutes_today,
                         user_active=args.user_active)
    gate = resource_gate(cfg, st)
    print(f"[autoloop] 资源门：allowed={gate['allowed']}")
    for r in gate["reasons"]:
        print(f"  - 阻止：{r}")
    for w in gate["warnings"]:
        print(f"  - 提示：{w}")
    lock = InstanceLock(exp_dir(args.run_id) / "controller.lock")
    held = lock.acquire()
    if not held["acquired"]:
        print(f"[autoloop] 单实例锁：{held['reason']}")
        return 4
    try:
        plan = plan_once(cfg, run_id=args.run_id,
                         candidate_id=args.candidate_id or "candidate",
                         dataset_id=args.dataset_id or "unversioned",
                         python=sys.executable,
                         script_dir=ROOT / "scripts", seed=cfg.seeds[0],
                         extra_train_args=shlex.split(args.train_args or ""))
        print(f"[autoloop] dry_run={cfg.dry_run} collect={cfg.collect} "
              f"config_hash={plan.config_hash}")
        for a in plan.actions:
            tag = "（需授权）" if a.optional else ""
            print(f"  [{a.phase}] {a.name}{tag}: {' '.join(a.cmd)}")
            print(f"     理由：{a.reason}")
        hist = []
        for p in sorted(exp_dir(args.run_id).glob("decision_*.json")):
            blob = json.loads(p.read_text(encoding="utf-8"))
            hist.append(RoundRecord(
                round_index=len(hist), candidate_id=blob["candidate_id"],
                decision=blob["decision"]["decision"],
                reasons=blob["decision"]["reasons"]))
        stop = should_stop(cfg, hist, gpu_minutes_today=args.gpu_minutes_today,
                           candidates_used=len(hist))
        print(f"[autoloop] 停止条件：stop={stop['stop']} "
              f"连续无收益={stop['no_gain_streak']}")
        for r in stop["reasons"]:
            print(f"  - {r}")
        if not gate["allowed"]:
            print("[autoloop] 资源门未通过：本轮不执行（dry-run 只打印计划）")
        if cfg.dry_run:
            print("[autoloop] dry-run：未执行任何训练/采集命令")
            return 0
        print("[autoloop] 非 dry-run 模式本版本不自动执行：常驻运行需要用户"
              "先确定是否允许无人值守启动游戏采集与空闲窗口/GPU 预算")
        return 5
    finally:
        lock.release()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="T14 阶段 D 离线循环：审计/提议/评估/重放/dry-run")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("audit", help="建数据版本并过准入门")
    s.add_argument("--run-id", required=True)
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--dev-group", action="append", default=[])
    s.add_argument("--final-group", action="append", default=[])
    s.add_argument("--allow-road-only", action="store_true",
                   help="允许只有路面真值的实验（标线通道屏蔽）")
    s.set_defaults(func=cmd_audit)

    s = sub.add_parser("propose", help="错误分桶 + 有限提议")
    s.add_argument("--run-id", required=True)
    s.add_argument("--eval-dir", required=True)
    s.add_argument("--n-train-frames", type=int, default=0)
    s.add_argument("--champion-steps", type=int, default=None)
    s.add_argument("--champion-epochs", type=int, default=3)
    s.add_argument("--max-proposals", type=int, default=3)
    s.set_defaults(func=cmd_propose)

    s = sub.add_parser("evaluate", help="成对 seed + 硬门槛 -> 判定")
    s.add_argument("--run-id", required=True)
    s.add_argument("--candidate-id", required=True)
    s.add_argument("--pairings", required=True,
                   help="JSON：{metric: {champion:[...], candidate:[...], "
                        "lower_is_better:bool}}")
    s.add_argument("--hard-gate", default=None,
                   help="JSON：{metric: value}，缺测项按 UNKNOWN 处理（不算通过）")
    s.add_argument("--thresholds", default=None)
    s.add_argument("--production-mismatch", action="store_true")
    s.add_argument("--definition-drift", action="store_true")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("replay", help="重放判定：相同输入必须相同决策")
    s.add_argument("--run-id", required=True)
    s.set_defaults(func=cmd_replay)

    s = sub.add_parser("run", help="一轮：资源门 + 锁 + 命令清单（默认 dry-run）")
    s.add_argument("--run-id", required=True)
    s.add_argument("--candidate-id", default="")
    s.add_argument("--dataset-id", default="")
    s.add_argument("--config", default=str(exp_dir("")/"loop_config.json"))
    s.add_argument("--dry-run", action="store_true", default=True)
    s.add_argument("--no-dry-run", dest="dry_run", action="store_false")
    s.add_argument("--gpu-minutes-today", type=float, default=0.0)
    s.add_argument("--user-active", action="store_true")
    s.add_argument("--train-args", default="")
    s.set_defaults(func=cmd_run)

    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
