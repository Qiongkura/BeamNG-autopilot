"""最终确认程序：封存最终集、登记访问（方案 §7/§10.3）。

只有本程序（`purpose=final_confirm`）被允许读最终集；搜索/训练入口读到带封存文件的
目录会**拒训**（见 `m5_seg_autoloop._rounds_audit` 的 final-set 检查）。

用法::

    # 封存（冻结候选前做一次；此后内容不可变）
    .venv\\Scripts\\python.exe scripts\\m5_final_set.py seal --name <名字> \\
        --dataset-id <数据集哈希> --protocol-hash <协议哈希> --out <封存目录> \\
        --frame <帧路径> [--frame ...] [--group <组键> ...]

    # 状态（封存内容是否仍然一致 + 消费账）
    .venv\\Scripts\\python.exe scripts\\m5_final_set.py status --out <封存目录>

    # 确认访问（一次即消费；被拒也留痕）
    .venv\\Scripts\\python.exe scripts\\m5_final_set.py access --out <封存目录> \\
        --protocol-hash <协议哈希> --candidate-id <候选> --caller <调用方> \\
        [--result <结果>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.experiments.final_set import (  # noqa: E402
    access, consumption, read_seal, seal, verify_seal,
)
from beamng_autopilot.experiments.protocol import protocol_hash  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("seal", help="封存最终集（内容此后不可变）")
    s.add_argument("--name", required=True)
    s.add_argument("--dataset-id", required=True)
    s.add_argument("--protocol-hash", default=None,
                   help="缺省用当前协议的哈希（冻结口径）")
    s.add_argument("--out", required=True)
    s.add_argument("--frame", action="append", default=[])
    s.add_argument("--group", action="append", default=[])
    s.add_argument("--sealed-by", default="")

    s = sub.add_parser("status", help="封存一致性与消费账")
    s.add_argument("--out", required=True)

    s = sub.add_parser("access", help="登记一次确认访问")
    s.add_argument("--out", required=True)
    s.add_argument("--protocol-hash", default=None)
    s.add_argument("--candidate-id", required=True)
    s.add_argument("--caller", required=True)
    s.add_argument("--purpose", default="final_confirm")
    s.add_argument("--result", default="")
    args = ap.parse_args(argv)

    if args.cmd == "seal":
        rec = seal(args.frame, name=args.name, dataset_id=args.dataset_id,
                   protocol_hash=(args.protocol_hash or protocol_hash()),
                   out_dir=args.out, sealed_by=args.sealed_by,
                   groups=args.group)
        print(f"[final-set] 已封存 {rec['n_frames']} 帧 -> {args.out} "
              f"(digest {rec['digest']}, 协议 {rec['protocol_hash']})")
        return 0
    if args.cmd == "status":
        ver = verify_seal(args.out)
        cons = consumption(args.out)
        seal_rec = read_seal(args.out)
        if seal_rec is None:
            print(f"[final-set] {args.out} 未封存：这不是最终集")
            return 3
        print(f"[final-set] {seal_rec['name']} 帧={seal_rec['n_frames']} "
              f"digest={seal_rec['digest']} 内容一致={ver['ok']} "
              f"协议={seal_rec['protocol_hash']}")
        if not ver["ok"]:
            print(f"[final-set] 不一致：{ver['reasons']} 变更={ver['changed']}")
        print(f"[final-set] 消费账：确认 {cons['confirmed']} / 被拒 "
              f"{cons['refused']} / 已消费 {cons['consumed']}")
        return 0 if ver["ok"] else 1
    got = access(args.out, protocol_hash=(args.protocol_hash or protocol_hash()),
                 candidate_id=args.candidate_id, caller=args.caller,
                 purpose=args.purpose, result=args.result)
    print(json.dumps(got, ensure_ascii=False, indent=1))
    return 0 if got["allowed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
