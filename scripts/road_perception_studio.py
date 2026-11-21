"""CQ-RoadNet 虚实跨域道路标线识别本地交互式工作台（FastAPI + 现代化单页 Web UI）。

功能亮点（专为学术汇报演示与简历作品展示设计）：
1. 支持拖拽上传任意真实道路照片（手机抓拍、街景、竖屏/横屏、路口）或一键加载内置 BeamNG / RLMD / BDD100K 样例；
2. 实时并排对比旧版 ``Legacy SegUNet`` 与新版 ``CQ-RoadNet`` 的识别效果；
3. 展示四联科研诊断图（实例折线矢量化、7 类细粒度语义着色、铺装路面与路缘轮廓、不确定度与显式 UNKNOWN 掩码）；
4. 实时调节标线阈值、推理分辨率与 TTA 开关，查看每条标线实例的属性表与推理耗时分解。

启动方式：
  .venv\\Scripts\\python.exe scripts\\road_perception_studio.py --port 7866
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
import numpy as np
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.vision.segmentation import Segmenter
from road_perception import (
    RoadPerceptionConfig,
    RoadRecognizer,
    render_diagnostic_quad,
    render_perception_overlay,
)

DEFAULT_STAGE8_CKPT = (
    ROOT / "data" / "road_perception_models" / "stage8_realfull_s43" / "best.pt"
)
DEFAULT_CQ_CKPT = ROOT / "data" / "road_perception_models" / "cq_joint" / "best.pt"
DEFAULT_FAST_CKPT = ROOT / "data" / "road_perception_models" / "cq_fast_s42" / "best.pt"
DEFAULT_LEGACY_CKPT = ROOT / "logs" / "m5_seg" / "seg_model_v28_sslC" / "best.pt"


def default_flagship_ckpt() -> Path:
    """Flagship weights: the Stage 8 compliant model, with a documented fallback.

    Stage 8 is the only arm whose training pool is 100% licence-clear
    (MIT comma10k + official BDD100K, RLMD removed), and it scores highest on
    the sealed holdout. `cq_joint` is kept as the fallback because it is the
    previous best and is still useful for side-by-side demos -- but it was
    trained on RLMD, which has no rights-holder instrument, so it must not be
    the default presented as the flagship.
    """
    if DEFAULT_STAGE8_CKPT.is_file():
        return DEFAULT_STAGE8_CKPT
    return DEFAULT_CQ_CKPT


def _encode_png_b64(rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _discover_builtin_samples() -> list[dict]:
    samples: list[dict] = []
    comma_val = ROOT / "data" / "real_datasets" / "comma10k" / "images" / "val"
    if comma_val.is_dir():
        c_all = sorted(comma_val.glob("*.png"))
        night_c = [
            p for p in c_all
            if any(f"--{h:02d}-" in p.name for h in (19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5))
        ]
        for p in night_c[:4]:
            samples.append({"id": f"comma_night:{p.name}", "label": f"真实夜拍街景 (Comma10K) - {p.stem[-16:]}", "path": str(p), "kind": "img"})
        day_c = [p for p in c_all if p not in set(night_c)]
        for p in day_c[:2]:
            samples.append({"id": f"comma_day:{p.name}", "label": f"真实日间道路 (Comma10K) - {p.stem[-16:]}", "path": str(p), "kind": "img"})

    rlmd_val = ROOT / "data" / "real_datasets" / "rlmd" / "images" / "val"
    if rlmd_val.is_dir():
        for p in sorted(rlmd_val.glob("*.*"))[:5]:
            samples.append({"id": f"rlmd:{p.name}", "label": f"真实道路 (RLMD) - {p.stem}", "path": str(p), "kind": "img"})

    bdd_val = ROOT / "data" / "real_datasets" / "bdd100k_seg" / "images" / "val"
    if bdd_val.is_dir():
        for p in sorted(bdd_val.glob("*.jpg"))[:4]:
            samples.append({"id": f"bdd:{p.name}", "label": f"真实街景 (BDD100K) - {p.stem[:12]}", "path": str(p), "kind": "img"})

    cond_dawn = ROOT / "logs" / "m5_seg" / "proving_conditions_recheck_final_20261112" / "gridmap_dawn_clear.frames" / "frame_00001.npz"
    if cond_dawn.is_file():
        samples.append({"id": "sim:dawn", "label": "BeamNG 试车场 - 黎明低照度", "path": str(cond_dawn), "kind": "npz"})

    folds_p = Path(r"I:\projects\tmp_stage3p\out_final71_groups.json")
    if folds_p.is_file():
        blob = json.loads(folds_p.read_text(encoding="utf-8"))
        for g in ("west", "east", "italy"):
            rels = blob.get("groups", {}).get(g, [])
            if rels:
                f0 = ROOT / rels[0] / "frame_00001.npz"
                if f0.is_file():
                    samples.append({"id": f"sim:{g}", "label": f"BeamNG 留出场景 - {g.upper()}", "path": str(f0), "kind": "npz"})
    return samples


_HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CQ-RoadNet | 虚实跨域道路标线识别工作台</title>
<style>
  :root {
    --bg: #0b0f17; --card: #131a27; --border: #233047;
    --text: #e6edf7; --muted: #8ea0be; --accent: #22d3ee; --accent2: #818cf8;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 18px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: rgba(19,26,39,0.85); backdrop-filter: blur(8px); }
  header h1 { margin: 0; font-size: 20px; letter-spacing: 0.4px; }
  .badge { background: rgba(34,211,238,0.14); color: var(--accent); border: 1px solid rgba(34,211,238,0.35); padding: 4px 10px; border-radius: 999px; font-size: 12px; }
  main { max-width: 1480px; margin: 0 auto; padding: 20px 24px 48px; display: grid; grid-template-columns: 340px 1fr; gap: 20px; }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
  h2 { margin: 0 0 12px; font-size: 15px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.6px; }
  .dropzone { border: 2px dashed #334669; border-radius: 10px; padding: 22px 14px; text-align: center; cursor: pointer; transition: 0.2s; margin-bottom: 14px; }
  .dropzone:hover { border-color: var(--accent); background: rgba(34,211,238,0.05); }
  label { display: block; font-size: 13px; color: var(--muted); margin: 10px 0 4px; }
  select, input[type="range"] { width: 100%; accent-color: var(--accent); }
  select { background: #0d1320; color: var(--text); border: 1px solid var(--border); padding: 8px 10px; border-radius: 8px; }
  button { width: 100%; margin-top: 14px; padding: 10px 14px; border: none; border-radius: 8px; background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #081018; font-weight: 700; cursor: pointer; font-size: 14px; }
  button:disabled { opacity: 0.5; cursor: wait; }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
  .tab { padding: 7px 14px; border-radius: 8px; background: #0d1320; border: 1px solid var(--border); color: var(--muted); cursor: pointer; font-size: 13px; width: auto; margin: 0; font-weight: 600; }
  .tab.active { background: rgba(34,211,238,0.16); color: var(--accent); border-color: var(--accent); }
  .viewer img { width: 100%; border-radius: 10px; border: 1px solid var(--border); display: block; }
  .compare-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 14px 0; }
  .metric-box { background: #0d1320; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .metric-box .val { font-size: 20px; font-weight: 700; color: var(--text); }
  .metric-box .lbl { font-size: 12px; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--muted); margin-top: 10px; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
</style>
</head>
<body>
<header>
  <div>
    <h1>CQ-RoadNet 虚实跨域道路标线与可行驶面识别工作台</h1>
    <div style="font-size:12px;color:var(--muted);margin-top:3px;">适配任意角度真实道路照片 &amp; BeamNG 模拟器 | 通道资格屏蔽多任务学习</div>
  </div>
  <span class="badge" id="modelStatus">Model Ready</span>
</header>
<main>
  <section class="panel">
    <h2>1. 图像输入源</h2>
    <div class="dropzone" onclick="document.getElementById('fileIn').click()">
      <input type="file" id="fileIn" accept="image/*" style="display:none" onchange="onFilePicked()" />
      <div style="font-weight:600;margin-bottom:4px;">点击或拖拽任意道路照片</div>
      <div style="font-size:12px;color:var(--muted);">支持手机街拍 / 行车记录仪 / 竖屏 / 路口 / 游戏截图</div>
      <div id="pickedName" style="font-size:12px;color:var(--accent);margin-top:6px;"></div>
    </div>
    <label>或选择内置真实/模拟测试样本：</label>
    <select id="sampleSel" onchange="onSampleSelected()">
      <option value="">-- 请选择内置样例 --</option>
    </select>

    <h2 style="margin-top:20px;">2. 推理参数与引擎控制</h2>
    <label>选择模型档位：</label>
    <select id="modelVariant" onchange="runInference()">
      <option value="stage8">Stage8-RealFull (合规旗舰 s43)</option>
      <option value="joint">CQ-Joint (旧参考)</option>
      <option value="fast">CQ-Fast (64 FPS 实时)</option>
    </select>
    <label>可见标线概率阈值：<span id="thVal">0.54</span></label>
    <input type="range" id="lineThresh" min="0.25" max="0.85" step="0.02" value="0.54" oninput="document.getElementById('thVal').innerText=this.value" />
    <label>推理长边分辨率：<span id="resVal">768</span> px</label>
    <input type="range" id="longSide" min="448" max="1024" step="64" value="768" oninput="document.getElementById('resVal').innerText=this.value" />
    <label style="display:flex;align-items:center;gap:8px;margin-top:12px;cursor:pointer;">
      <input type="checkbox" id="paintChk" checked /> 显示半透明像素级油漆底色（关闭则仅显矢量线）
    </label>
    <label style="display:flex;align-items:center;gap:8px;margin-top:8px;cursor:pointer;">
      <input type="checkbox" id="dashGrpChk" checked /> 共线虚线段自动串联为整条车道线
    </label>
    <label style="display:flex;align-items:center;gap:8px;margin-top:8px;cursor:pointer;">
      <input type="checkbox" id="ttaChk" /> 启用水平翻转 TTA（高精度增强）
    </label>
    <label style="display:flex;align-items:center;gap:8px;margin-top:8px;cursor:pointer;">
      <input type="checkbox" id="labelsChk" /> 图上叠加文字标签（稀疏防重叠）
    </label>
    <button id="runBtn" onclick="runInference()">执行跨域标线识别</button>

    <div class="legend">
      <span><i class="dot" style="background:#00e6ff"></i>白实线</span>
      <span><i class="dot" style="background:#50ff64"></i>白虚线</span>
      <span><i class="dot" style="background:#ffd200"></i>黄实线</span>
      <span><i class="dot" style="background:#ff821e"></i>黄虚线</span>
      <span><i class="dot" style="background:#ff3cbe"></i>斑马线/停止线</span>
      <span><i class="dot" style="background:#af6eff"></i>导向箭头/符号</span>
    </div>
  </section>

  <section class="panel viewer">
    <div class="tabs">
      <button class="tab active" onclick="switchView('overlay', this)">结构化实例叠加图</button>
      <button class="tab" onclick="switchView('quad', this)">四联科研诊断面板</button>
      <button class="tab" onclick="switchView('compare', this)">新旧模型并排对比 (Legacy vs CQ-RoadNet)</button>
    </div>

    <div id="view_overlay"><img id="imgOverlay" alt="等待运行识别..." style="min-height:360px;background:#0d1320;" /></div>
    <div id="view_quad" style="display:none"><img id="imgQuad" alt="四联诊断图" /></div>
    <div id="view_compare" style="display:none" class="compare-grid">
      <div><div style="font-size:13px;color:var(--muted);margin-bottom:6px;">旧版 Legacy SegUNet (214帧合成训练 + HSV门)</div><img id="imgLegacy" /></div>
      <div><div style="font-size:13px;color:var(--accent);margin-bottom:6px;">新版 CQ-RoadNet (通道资格跨域联合训练)</div><img id="imgCQCompare" /></div>
    </div>

    <div class="metrics">
      <div class="metric-box"><div class="val" id="mInst">-</div><div class="lbl">检出标线实例 (纵向车道线)</div></div>
      <div class="metric-box"><div class="val" id="mRoad">-</div><div class="lbl">铺装可行驶面占比</div></div>
      <div class="metric-box"><div class="val" id="mUnk">-</div><div class="lbl">显式 UNKNOWN 盲区占比</div></div>
      <div class="metric-box"><div class="val" id="mTime">-</div><div class="lbl">端到端推理耗时</div></div>
    </div>

    <h2>矢量化标线实例明细表 (Layer 1 零标定图像输出)</h2>
    <table>
      <thead><tr><th>ID</th><th>细粒度语义</th><th>颜色</th><th>线型</th><th>车道边界</th><th>置信度</th><th>折线弧长(px)</th></tr></thead>
      <tbody id="instBody"><tr><td colspan="7" style="color:var(--muted);">选择左侧样例或上传道路照片后点击「执行跨域标线识别」</td></tr></tbody>
    </table>
  </section>
</main>
<script>
let currentMode = 'sample';
async function initSamples() {
  const r = await fetch('/api/samples');
  const d = await r.json();
  document.getElementById('modelStatus').innerText = d.model_info;
  const sel = document.getElementById('sampleSel');
  d.samples.forEach(s => {
    const o = document.createElement('option');
    o.value = s.id; o.innerText = s.label;
    sel.appendChild(o);
  });
  if (d.samples.length > 0) {
    sel.value = d.samples[0].id;
    runInference();
  }
}
function onFilePicked() {
  const f = document.getElementById('fileIn').files[0];
  if (f) {
    currentMode = 'upload';
    document.getElementById('pickedName').innerText = '已选本地图片: ' + f.name;
    document.getElementById('sampleSel').value = '';
    runInference();
  }
}
function onSampleSelected() {
  if (document.getElementById('sampleSel').value) {
    currentMode = 'sample';
    document.getElementById('pickedName').innerText = '';
    runInference();
  }
}
function switchView(name, btn) {
  ['overlay', 'quad', 'compare'].forEach(v => {
    document.getElementById('view_' + v).style.display = (v === name) ? (v === 'compare' ? 'grid' : 'block') : 'none';
  });
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  btn.classList.add('active');
}
async function runInference() {
  const btn = document.getElementById('runBtn');
  btn.disabled = true; btn.innerText = '正在推理...';
  try {
    const fd = new FormData();
    fd.append('model_variant', document.getElementById('modelVariant').value);
    fd.append('line_thresh', document.getElementById('lineThresh').value);
    fd.append('long_side', document.getElementById('longSide').value);
    fd.append('tta', document.getElementById('ttaChk').checked ? '1' : '0');
    fd.append('show_paint', document.getElementById('paintChk').checked ? '1' : '0');
    fd.append('group_dashed', document.getElementById('dashGrpChk').checked ? '1' : '0');
    fd.append('show_labels', document.getElementById('labelsChk').checked ? '1' : '0');
    if (currentMode === 'upload' && document.getElementById('fileIn').files[0]) {
      fd.append('file', document.getElementById('fileIn').files[0]);
    } else {
      fd.append('sample_id', document.getElementById('sampleSel').value);
    }
    const r = await fetch('/api/recognize', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || '推理请求失败');
    document.getElementById('imgOverlay').src = d.overlay_b64;
    document.getElementById('imgQuad').src = d.quad_b64;
    document.getElementById('imgLegacy').src = d.legacy_b64;
    document.getElementById('imgCQCompare').src = d.overlay_b64;
    const p = d.perception;
    document.getElementById('mInst').innerText = `${p.n_instances} (${p.n_lane_instances})`;
    document.getElementById('mRoad').innerText = (p.road_frac * 100).toFixed(1) + '%';
    document.getElementById('mUnk').innerText = (p.unknown_frac * 100).toFixed(1) + '%';
    document.getElementById('mTime').innerText = p.timing_ms.total.toFixed(1) + ' ms';
    const tb = document.getElementById('instBody');
    tb.innerHTML = p.instances.length ? p.instances.map(i =>
      `<tr><td>#${i.id}</td><td><b>${i.subclass}</b></td><td>${i.color}</td><td>${i.style}</td><td>${i.is_lane_boundary ? '是' : '否(横向/符号)'}</td><td>${(i.confidence*100).toFixed(1)}%</td><td>${i.arc_length_px}</td></tr>`
    ).join('') : '<tr><td colspan="7" style="color:var(--muted);">当前画面未检出满足阈值的可见道路标线</td></tr>';
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false; btn.innerText = '执行跨域标线识别';
  }
}
initSamples();
</script>
</body>
</html>
"""


def create_studio_app(
    cq_ckpt: Path | None = None,
    legacy_ckpt: Path = DEFAULT_LEGACY_CKPT,
) -> FastAPI:
    app = FastAPI(title="CQ-RoadNet Studio")
    samples = _discover_builtin_samples()
    sample_map = {s["id"]: s for s in samples}
    flagship_ckpt = Path(cq_ckpt) if cq_ckpt is not None else default_flagship_ckpt()

    state: dict[str, object] = {
        "flagship": None, "flagship_mtime": 0.0,
        "joint": None, "joint_mtime": 0.0,
        "fast": None, "fast_mtime": 0.0,
        "legacy": None,
    }

    def _ckpt_for(variant: str) -> tuple[str, Path]:
        """Resolve a dropdown value to (cache key, checkpoint path).

        `stage8`/`flagship` are both the compliant Stage 8 model; `joint` is the
        older RLMD-trained reference kept for side-by-side demos; `fast` is the
        distilled runtime model. Each non-flagship arm falls back to the flagship
        path when its file is absent, and shares the flagship cache slot in that
        case -- the resolved weights are identical, so a separate entry would
        just load the same file twice.
        """
        if variant == "fast" and DEFAULT_FAST_CKPT.is_file():
            return "fast", DEFAULT_FAST_CKPT
        if variant == "joint" and DEFAULT_CQ_CKPT.is_file():
            return "joint", DEFAULT_CQ_CKPT
        return "flagship", flagship_ckpt

    def _ensure_cq_loaded(variant: str = "stage8") -> RoadRecognizer:
        key, target_p = _ckpt_for(variant)
        cur_mtime = target_p.stat().st_mtime if target_p.is_file() else -1.0
        if state[key] is None or cur_mtime != state[f"{key}_mtime"]:
            if target_p.is_file():
                state[key] = RoadRecognizer(checkpoint_path=target_p)
            else:
                state[key] = RoadRecognizer(
                    config=RoadPerceptionConfig(backbone="resnet18", fpn_channels=64, use_half=False),
                    pretrained_backbone=False,
                )
            state[f"{key}_mtime"] = cur_mtime
        return state[key]  # type: ignore[return-value]

    _ensure_cq_loaded("stage8")
    if legacy_ckpt.is_file():
        state["legacy"] = Segmenter(model_path=legacy_ckpt)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _HTML_PAGE

    @app.get("/api/samples")
    def get_samples():
        rec = _ensure_cq_loaded("stage8")
        cur_samples = _discover_builtin_samples()
        sample_map.clear()
        sample_map.update({s["id"]: s for s in cur_samples})
        # Report the actual weights directory, not just the architecture: the
        # Stage 8 / CQ-Joint / CQ-Fast arms are all MiT-B2, so the backbone name
        # alone cannot tell a viewer which model produced the picture.
        arm = flagship_ckpt.parent.name if flagship_ckpt.is_file() else "no-checkpoint"
        tag = (f"CQ-RoadNet [{arm}] ({rec.model.backbone_name}, "
               f"{rec.device.upper()})")
        return {"model_info": tag, "samples": [{"id": s["id"], "label": s["label"]} for s in cur_samples]}

    @app.post("/api/recognize")
    async def api_recognize(
        file: UploadFile | None = File(default=None),
        sample_id: str = Form(default=""),
        model_variant: str = Form(default="flagship"),
        line_thresh: float = Form(default=0.54),
        long_side: int = Form(default=768),
        tta: str = Form(default="0"),
        show_paint: str = Form(default="1"),
        group_dashed: str = Form(default="1"),
        show_labels: str = Form(default="0"),
    ):
        rgb: np.ndarray | None = None
        if file is not None:
            raw = await file.read()
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif sample_id in sample_map:
            meta = sample_map[sample_id]
            if meta["kind"] == "npz":
                with np.load(meta["path"], allow_pickle=False) as z:
                    key = "frame" if "frame" in z.files else ("colour" if "colour" in z.files else "rgb")
                    rgb = np.asarray(z[key], dtype=np.uint8)
            else:
                bgr = cv2.imread(meta["path"], cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if rgb is None:
            raise HTTPException(status_code=400, detail="请上传有效道路图片或选择内置测试样本")

        # 限制超高分辨率预览图宽度以加快 Web Base64 传输
        if max(rgb.shape[:2]) > 1280:
            sc = 1280.0 / float(max(rgb.shape[:2]))
            rgb = cv2.resize(rgb, (int(round(rgb.shape[1] * sc)), int(round(rgb.shape[0] * sc))), interpolation=cv2.INTER_AREA)

        rec = _ensure_cq_loaded(model_variant)
        eff_long_side = 512 if (model_variant == "fast" and int(long_side) == 768) else int(long_side)
        rec.config = RoadPerceptionConfig(
            backbone=rec.model.backbone_name,
            fpn_channels=rec.model.fpn_channels,
            infer_long_side=eff_long_side,
            line_prob_threshold=float(line_thresh),
            use_tta_flip=(tta == "1"),
            group_dashed_lanes=(group_dashed == "1"),
            use_half=rec.use_half,
        )
        out = rec.recognize(rgb)
        ov = render_perception_overlay(
            rgb,
            out,
            draw_road_fill=True,
            draw_paint_fill=(show_paint == "1"),
            show_labels=(show_labels == "1"),
        )
        qd = render_diagnostic_quad(rgb, out)

        leg_vis = rgb.copy()
        if state["legacy"] is not None:
            l_road, l_line = state["legacy"].predict(rgb)  # type: ignore[attr-defined]
            leg_vis[l_road] = (0.78 * leg_vis[l_road] + np.array([20, 120, 60]) * 0.22).astype(np.uint8)
            leg_vis[l_line] = (255, 55, 55)

        return {
            "overlay_b64": _encode_png_b64(ov),
            "quad_b64": _encode_png_b64(qd),
            "legacy_b64": _encode_png_b64(leg_vis),
            "perception": out.digest(),
        }

    return app


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7866)
    ap.add_argument("--checkpoint", default=None,
                    help="旗舰权重路径（默认 stage8_realfull_s43/best.pt，缺失时回退 cq_joint/best.pt）")
    ap.add_argument("--open-browser", action="store_true", help="启动后自动在默认浏览器打开界面")
    args = ap.parse_args()

    app = create_studio_app(cq_ckpt=Path(args.checkpoint) if args.checkpoint else None)
    url = f"http://{args.host}:{args.port}"
    print(f"[studio] 虚实跨域道路标线识别工作台已启动: {url}", flush=True)
    if args.open_browser:
        import threading
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
