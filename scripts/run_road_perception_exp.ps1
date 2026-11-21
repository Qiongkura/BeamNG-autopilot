# 虚实跨域道路感知三臂消融训练与全量评测一键流水线 (PowerShell 7)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$ModelsDir = Join-Path $Root "data\road_perception_models"

Write-Host "=== [1/4] 训练消融臂 1: CQ-SimOnly (SegFormer-B2, 仅 BeamNG C折) ==="
& $Py scripts\train_road_perception.py --mode sim_only --backbone segformer_b2 --epochs 20 --steps-per-epoch 50 --out "$ModelsDir\cq_sim_only"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [2/4] 训练消融臂 2: CQ-RealOnly (SegFormer-B2, RLMD + Comma10K + BDD100K) ==="
& $Py scripts\train_road_perception.py --mode real_only --backbone segformer_b2 --epochs 26 --steps-per-epoch 70 --out "$ModelsDir\cq_real_only"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [3/4] 训练主模型臂 3: CQ-Joint (SegFormer-B2, 通道资格屏蔽虚实联合 + 夜间难负例抑制) ==="
& $Py scripts\train_road_perception.py --mode joint_cq --backbone segformer_b2 --epochs 30 --steps-per-epoch 80 --out "$ModelsDir\cq_joint"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [4/4] 执行五大留出集跨域对照评测与对比图集生成 ==="
& $Py scripts\eval_cross_domain.py --models-root $ModelsDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "RESULT: PASS - 虚实跨域训练与评测全部完成"
