"""挂载 CQ-RoadNet（或实时蒸馏轻量版 CQ-Fast-KD）的 BeamNG.tech FSD 闭环驾驶入口。

完全继承 ``m5_fsd_drive.py`` 的安全监控、看门狗、严格感知（``--lane-mode sensor --strict``）
与遥测审计，仅在 ``FSDriveSession._setup_runtime`` 中将 HydraNet 的 ``semantic`` 头
无侵入升级为原生 :class:`road_perception.CQRoadSemanticHead`。

用法示例（启动或连接已运行的 BeamNG.tech 实例）：
  .venv\\Scripts\\python.exe scripts\\m5_cq_fsd_drive.py --runtime tech --attach \\
      --goal X Y --speed 7 --seconds 60
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.fsd_drive import FSDriveSession
from beamng_autopilot.fsd_realism import lane_mode_is_fsd_compliant
from road_perception import CQRoadSemanticHead, RoadPerceptionConfig
from scripts.m5_fsd_drive import build_parser

DEFAULT_FAST_CKPT = ROOT / "data" / "road_perception_models" / "cq_fast_s42" / "best.pt"
DEFAULT_JOINT_CKPT = ROOT / "data" / "road_perception_models" / "cq_joint" / "best.pt"


class CQRoadFSDriveSession(FSDriveSession):
    """注入 CQRoadSemanticHead 的 FSD 闭环驾驶会话（零修改 fsd_drive.py 主体）。"""

    def _setup_runtime(self, conn, args):
        # 避免父类白加载一次旧默认 SegUNet
        saved_seg = getattr(args, "seg_model", None)
        args.seg_model = "__disabled_for_cq_upgrade__"
        try:
            rule_planner, stack, e2e_rt, bc_rt, dqn_rt = super()._setup_runtime(conn, args)
        finally:
            args.seg_model = saved_seg

        ckpt_path = Path(args.cq_model)
        cfg = None
        if args.cq_long_side > 0:
            cfg = RoadPerceptionConfig(infer_long_side=int(args.cq_long_side))
        cq_head = CQRoadSemanticHead(checkpoint_path=ckpt_path, config=cfg)
        stack.hydra.add(cq_head)
        stack.heads = [cq_head if getattr(h, "name", "") == "semantic" else h for h in stack.heads]
        print(
            f"[cq-fsd-drive] HydraNet 语义感知已切换至 CQRoadSemanticHead: "
            f"{ckpt_path} (backbone={cq_head.adapter.recognizer.model.backbone_name}, "
            f"long_side={cq_head.adapter.recognizer.config.infer_long_side})",
            flush=True,
        )
        return rule_planner, stack, e2e_rt, bc_rt, dqn_rt


def build_cq_parser():
    ap = build_parser()
    default_ckpt = DEFAULT_FAST_CKPT if DEFAULT_FAST_CKPT.is_file() else DEFAULT_JOINT_CKPT
    ap.add_argument(
        "--cq-model",
        type=str,
        default=str(default_ckpt),
        help="CQ-RoadNet 权重路径（默认优先选用 <15ms 实时蒸馏轻量版 cq_fast_s42）",
    )
    ap.add_argument(
        "--cq-long-side",
        type=int,
        default=0,
        help="覆盖推理长边分辨率（0=使用 checkpoint 内置配置，如实时版 512）",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_cq_parser()
    args = ap.parse_args(argv)
    if not lane_mode_is_fsd_compliant(args.lane_mode, args.strict):
        if not args.allow_legacy_map_lane:
            ap.error(
                f"--lane-mode {args.lane_mode} / --strict={args.strict} 违反 AGENTS.md 铁律；"
                "默认已是 sensor+strict。"
            )
    if not Path(args.cq_model).is_file():
        ap.error(f"未找到 CQ-RoadNet 模型权重: {args.cq_model}")
    return CQRoadFSDriveSession(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
