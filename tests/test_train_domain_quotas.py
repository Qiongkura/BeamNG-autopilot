"""``--domain-quotas`` 的接线与约束（CN-Road-V2 预注册）。

V2 要求配额恰好是 ``real_comma 0.45 / real_bdd 0.35 / real_rlmd 0.20``。
在加这个 flag 之前，``_build_fast_cache_datasets`` 把 ``real_only`` 的配额
写死成 ``0.48/0.30/0.22``，调用方没有任何办法改——"按方案推进"在代码层面
做不到。这里把这个能力固定下来。

三条硬约束单独测：

1. 未知域名必须报错，不能静默忽略。拼错 ``real_comma`` 会悄悄退回默认值，
   实验臂就不是预注册的那一臂了，而日志里看不出来。
2. ``compliant_only`` 与 ``real_rlmd > 0`` 互斥。RLMD 没有权利人许可文书，
   可发布模型不得使用它；如果覆盖能盖掉这条，许可边界就被代码绕开了。
3. 归一化只按实际存在的域做。少一个域时若仍按原比例分配，剩下的域会分到
   不足的采样量。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_ALL3 = {"real_comma", "real_bdd", "real_rlmd"}


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_road_perception_quotas", ROOT / "scripts" / "train_road_perception.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v2_quotas_override_the_hardcoded_real_only_default() -> None:
    """预注册 V2 配额必须能盖掉 0.48/0.30/0.22，且归一化后仍是 0.45/0.35/0.20。"""
    mod = _load_train_module()
    q = mod._resolve_domain_quotas(
        "real_only", False,
        {"real_comma": 0.45, "real_bdd": 0.35, "real_rlmd": 0.20},
        _ALL3,
    )
    assert q["real_comma"] == pytest.approx(0.45)
    assert q["real_bdd"] == pytest.approx(0.35)
    assert q["real_rlmd"] == pytest.approx(0.20)
    assert sum(q.values()) == pytest.approx(1.0)


def test_default_real_only_quota_is_unchanged_without_override() -> None:
    """不传覆盖时必须保持历史臂的 0.48/0.30/0.22，逐位不变。"""
    mod = _load_train_module()
    q = mod._resolve_domain_quotas("real_only", False, None, _ALL3)
    assert q == {"real_rlmd": 0.48, "real_comma": 0.30, "real_bdd": 0.22}


def test_unknown_domain_name_is_rejected() -> None:
    """拼错的域名必须炸，不能静默退回默认配额。"""
    mod = _load_train_module()
    with pytest.raises(ValueError, match="未知域"):
        mod._resolve_domain_quotas(
            "real_only", False, {"real_comma_typo": 0.5}, _ALL3)


def test_compliant_only_refuses_rlmd_mass() -> None:
    """``compliant_only`` 下 ``real_rlmd > 0`` 必须被拒（许可硬约束）。"""
    mod = _load_train_module()
    with pytest.raises(ValueError, match="RLMD"):
        mod._resolve_domain_quotas(
            "real_only", True, {"real_rlmd": 0.20}, _ALL3)


def test_compliant_only_wins_over_override_for_the_other_domains() -> None:
    """覆盖只能改 comma/bdd 的比例，不能把 rlmd 加回来。"""
    mod = _load_train_module()
    q = mod._resolve_domain_quotas(
        "real_only", True, {"real_comma": 0.5, "real_bdd": 0.5}, _ALL3)
    assert q.get("real_rlmd", 0.0) == 0.0
    assert q["real_comma"] == pytest.approx(0.5)
    assert q["real_bdd"] == pytest.approx(0.5)


def test_quotas_are_renormalized_over_present_domains_only() -> None:
    """缺 rlmd 时按剩下的两域归一化，而不是留 20% 的采样预算空转。"""
    mod = _load_train_module()
    q = mod._resolve_domain_quotas(
        "real_only", False,
        {"real_comma": 0.45, "real_bdd": 0.35, "real_rlmd": 0.20},
        {"real_comma", "real_bdd"},
    )
    assert q["real_rlmd"] == pytest.approx(0.0) if "real_rlmd" in q else True
    assert "real_rlmd" not in q
    assert q["real_comma"] == pytest.approx(0.45 / 0.80)
    assert q["real_bdd"] == pytest.approx(0.35 / 0.80)


def test_domain_quotas_requires_fast_cache() -> None:
    """``--domain-quotas`` 不给 ``--fast-cache`` 时必须被 argparse 拒绝。"""
    mod = _load_train_module()
    old = sys.argv
    sys.argv = [
        "train_road_perception.py", "--mode", "real_only", "--out", "x",
        "--domain-quotas", "real_comma=0.45",
    ]
    try:
        with pytest.raises(SystemExit) as exc:
            mod.main()
    finally:
        sys.argv = old
    assert exc.value.code == 2


def test_fast_cache_max_subsets_still_get_split() -> None:
    """``--fast-cache-max`` 把数据集包成 Subset 后，切分仍须按真实样本数做。

    回归：``_split`` 曾在内部 ``getattr(ds_all, "samples", [])``，而 Subset
    没有 ``samples``，于是 n=0，每个域都被判成"样本不足"而跳过，最后抛
    ``快速缓存里没有任何可用域``。这条自检路径曾 100% 走不通，且错误信息
    自相矛盾（打印 "only 200 samples, skipped (need >= 16)"）。
    """
    from pathlib import Path

    src = (ROOT / "scripts" / "train_road_perception.py").read_text(encoding="utf-8")
    # 签名必须显式接收 samples，不能在函数内部从 ds_all 上取。
    assert "def _split(ds_all, ds_val, domain: str, samples)" in src

    mod = _load_train_module()
    # 端到端：真实缓存 + 小上限，三域都必须建出 train/val。
    cache = ROOT / "data" / "fast_cache_768_v2"
    if not cache.is_dir():
        pytest.skip("v2 缓存不存在")

    ds, vals, q = mod.build_datasets_for_mode(
        "real_only", ROOT / "data" / "real_datasets", Path("x"), "C",
        64, 64, 42, group_split=True, cache_in_ram=False, num_workers=0,
        fast_cache=cache, fast_cache_max=64,
        domain_quotas={"real_comma": 0.45, "real_bdd": 0.35, "real_rlmd": 0.20},
    )
    assert len(vals) == 3, f"应有三个域的内部验证集，实际 {[n for n, _ in vals]}"
    assert len(ds) > 0
