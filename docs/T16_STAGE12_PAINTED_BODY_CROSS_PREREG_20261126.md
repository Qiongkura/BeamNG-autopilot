# T16 阶段 12 预注册：`painted_body_cross` 死锁脱困

**日期**：2026-11-26
**状态**：预注册草案（**未实现**，等审查通过后再动代码）
**前置**：`docs/T16_STAGE10_CLOSED_LOOP_FIRST_DRIVE_20261125.md` §11、§12

---

## 0. 一句话

xy6 上的 `painted_body_cross` 是**真实压线**（车体中心到线 0.001 m），
`force_stop` 拦住它是对的；问题不在阈值，而在**拦住之后车没有脱困路径**，
于是永久锁死。本阶段只解决"锁死"，**不放宽任何阈值**。

---

## 1. 根因

### 1.1 靶子确认

| 闸 | 位置 | 对照 B 帧数 |
| --- | --- | ---: |
| `FSD_PLANNED_CROSS_HARD_M` | `safety_monitor.py` | **0** |
| `painted_body_cross` | `fsd_drive.py:2909-2938` | 14 / 32 |

`painted_body_cross == 1` 的帧索引集合与 `speed_cap == "body_cross"` 完全
相同。**本阶段不动 `FSD_PLANNED_CROSS_HARD_M`。**

### 1.2 触发是真的

`scripts/m5_painted_body_cross_diag.py` 用 shadow episode 逐帧复算（照生产
代码的 first-hit `break` 语义）：

- `off=-0.328`：生效触发线到车体中心 **0.001–0.088 m**
- `off=0.0`：同一条线到车体中心 0.848–0.902 m

外参平移 0.33 m 把车从"离线 0.85 m"推到"压在线心"。**触发正确。**

### 1.3 死锁机制

```python
force_stop = bool(painted_body_cross or verd.level == "minimal_risk")
if force_stop:
    target = _SpeedCap(0.0, "body_cross" if painted_body_cross else "minimal")
```

`target = 0` → `target_sm = 0.0`（跳过 ramp）→ 刹车到底。
**转向不受 `force_stop` 约束**，但车停住后 `pure_pursuit` 的横向修正无法
产生位移（阿克曼车辆静止时打方向盘不改变位置）。

对照 B 实测：

- `off=0.0`：车在 0.85 m 处被按住，**还有 0.85 m 的修正余量**，但同样起不来；
- `off=-0.328`：车在 0.001 m 处被按住，**没有余量**。

两臂都锁死 → 说明死锁**不是外参造成的**，外参只是让它更严重。

---

## 2. 最小改动方案

**方向**：被 `painted_body_cross` 按住时，允许**极低速的纯内向修正**，
而不是完全静止。

### 2.1 候选方案 A（首选）：脱困蠕动

在 `force_stop` 分支里，当且仅当**同时满足**下列全部条件时，把
`target` 从 `0.0` 提升到一个极低值（`RECOVERY_CREEP_MPS`，沿用现有
`MODE_RECOVERY.max_speed_mps = 1.5` 或更低）：

1. `painted_body_cross` 为真（不是 `minimal_risk`）；
2. 感知的 `lane_dev_m` 符号明确指向车道内侧（`abs(lane_dev_m) > 0.15`）；
3. `lane_paired` 为真，且 `pair_conf >= LANE_MIN_CONF`；
4. 规划路径的**内侧方向**与 `lane_dev_m` 符号一致；
5. 连续满足 ≥ `N` 帧（避免抖动）。

蠕动速度上限、`N`、以及是否允许倒车**全部待定**，需审查确认。

### 2.2 候选方案 B（备选）：静止时允许原地转向

不移动，只允许前轮打向内。**问题**：阿克曼车辆原地转向无实际横向位移，
对脱困无帮助，大概率无效。

### 2.3 明确排除

- ❌ 放宽 `painted_body_cross` 的 `_clat > 0.05` 阈值
- ❌ 放宽 `_mlat > 0.1` 的左线判定
- ❌ 把 `force_stop` 从"刹车到底"改成"减速通过"
- ❌ 修改 `FSD_PLANNED_CROSS_HARD_M`
- ❌ 修改任何 `LANE_PAIR_*` / `LANE_*_SPAN_*` 门限

---

## 3. 不可突破的安全红线

1. **真压线帧不得上升**：改动后 `painted_body_cross` 的实际压线帧数
   （用 §12.2 的诊断脚本判定 `physically_on_line=True`）**不得比基线多**。
2. **严禁跨实线**：脱困蠕动期间，规划路径**不得**包含任何朝线外侧的位移；
   一旦内侧不可行，必须回到 `force_stop`。
3. **严禁倒车**（`AGENTS.md` 铁律：strict FSD 绝不倒车）。方案 A 只允许
   前进蠕动。
4. **感知不可用时不动**：`lane_paired=False` 或 `perception-unavailable`
   时必须保持 `force_stop`，不得蠕动。

---

## 4. 验收口径

### 4.1 主验收（自然路段 xy6）

| 指标 | 门槛 |
| --- | --- |
| `placed` | `True` |
| 连续巡航 | **≥ 20 s** 且 `lane=sensor/P` |
| 停车帧（`speed < 0.2`） | **0** |
| `painted_body_cross` 真压线帧 | **不得高于基线** |

### 4.2 回归（受控 known_line 140 m）

- `painted_body_cross` 帧数：**0**（基线就是 0）
- 压线帧：**0**
- `lane_paired`：不得低于基线 54/54
- `|lane_dev|` 均值：≤ 0.05 m

### 4.3 全局

- 全量 `pytest tests/ --ignore=tests/test_seg_autoloop.py -p no:randomly`：0 FAILED
- `m5_debt_meter.py --check`：OK
- `check_commit_scope.py`：每个提交单模块

---

## 5. 与 `cam_dx_off` 的关系

**本阶段不启用 `--cam-dx-off`。** 它默认仍是 `0.0`。

理由（§11、§12 实证）：

- 对照 A：外参让配对退化成单边参考（54→37 稳定配对），横向精度恶化 17 倍；
- 对照 B：外参让配对变好（22/43→41/42）、宽度更接近真值（4.367→3.500 m），
  但把车从"离线 0.85 m"推到"压线 0.001 m"。

**两个场景方向相反**，说明配对门限、`body_cross`、压线判定都按旧几何标定，
必须一起重标。这是阶段 13 的事，不在本阶段。

---

## 6. 复现

```bash
# 诊断（不需要游戏）
.venv\Scripts\python.exe scripts\m5_painted_body_cross_diag.py ^
  --episode logs\m5_e2e\shadow_fsd_1795620633_20261125_233131.npz ^
  --telemetry logs\ab_cam_dx\B_off328.json ^
  --cam-dx-off -0.327857 --limit 5

# 对照 B 两臂
.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech ^
  --map east_coast_usa --teleport -163.23 920.46 168.45 ^
  --lane-mode sensor --strict --speed 7 --seconds 30 ^
  --out logs\ab_cam_dx\B_off0.json
```

---

## 7. 待审查确认的问题

1. 蠕动速度上限取 `MODE_RECOVERY.max_speed_mps = 1.5` 是否过高速？建议 0.5。
2. 是否允许在**完全静止**时用"打方向 + 极低速前进"脱困，还是必须原地不动？
3. `N`（连续帧数）取多少？建议 3。
4. 若内外侧都不可行（例如窄路 + 两侧均压线），是否应直接进入
   `MODE_CONTROLLED_STOP` 并上报？
