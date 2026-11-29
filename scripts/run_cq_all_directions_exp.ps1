# 全向终极实验流水线：3-Seed 实时蒸馏学生训练 + 静默时延硬门 + 1,685帧 BeamNG 闭环配对回放 (PowerShell 7)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$ModelsDir = Join-Path $Root "data\road_perception_models"
$TeacherCkpt = Join-Path $ModelsDir "cq_joint\best.pt"

foreach ($Seed in @(42, 43, 44)) {
    Write-Host "=== [KD Seed $Seed] 训练实时轻量蒸馏模型 CQ-Fast-KD (ResNet-18 <- SegFormer-B2 Teacher) ==="
    & $Py scripts\train_road_perception.py `
        --mode joint_cq `
        --backbone resnet18 `
        --fpn-channels 96 `
        --teacher-ckpt $TeacherCkpt `
        --train-h 384 `
        --train-w 384 `
        --infer-long-side 512 `
        --epochs 22 `
        --steps-per-epoch 65 `
        --lr 6e-4 `
        --seed $Seed `
        --out "$ModelsDir\cq_fast_s$Seed"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "=== [Eval] 运行 3-Seed 统计显著性评测 + 3轮静默时延测量 + 1,685帧 BeamNG 实车配对回放 ==="
& $Py scripts\eval_beamng_lane_pairing.py --models-root $ModelsDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "RESULT: PASS - 3-Seed 实时蒸馏、静默时延与 BeamNG 闭环配对回放全部完成"
