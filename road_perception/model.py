"""CQ-RoadNet：基于预训练多尺度骨干与高分辨率细节跳连的多任务道路标线感知网络。

架构创新与工程特性：
1. 支持 ``resnet18`` / ``resnet34`` / ``convnext_tiny`` ImageNet 预训练骨干（单测可设 ``pretrained=False`` 离线秒级构造）；
2. FPN 跨尺度金字塔（1/32 → 1/4）联合 1/2 分辨率浅层边缘细节跳连（Detail Skip），
   兼顾任意视角照片的大感受野上下文与 1–2px 远场细标线的锐利边界定位；
3. 模型内部注册 ImageNet 均值/方差缓冲，输入统一为 ``[0, 1]`` RGB 张量，保证 PyTorch 与 ONNX 逐位一致；
4. 同步输出五路张量（字典返回，杜绝元组顺序混淆）：
   * ``road_logits``: ``(B, 3, H, W)`` 铺装路面 / 路缘人行道 / 背景
   * ``line_logits``: ``(B, 2, H, W)`` 可见标线二值存在性（训练目标仍是 lane ∪ symbol）
   * ``symbol_logits``: ``(B, 2, H, W)`` 面状/符号标线（斑马线·停止线·箭头）二值存在性，
     与 ``line_head`` 并行直挂 ``detail`` 特征，不进入 ``subclass_head`` 的输入拼接
   * ``subclass_logits``: ``(B, 7, H, W)`` 7 类细粒度标线语义（黄白/虚实/斑马线停止线/箭头符号）
   * ``tangent``: ``(B, 2, H, W)`` 单位化的 ``(cos 2θ, sin 2θ)`` 无向切线方向场
"""
from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .contracts import N_LINE_CLASSES, N_ROAD_CLASSES, N_SUBCLASSES

SUPPORTED_BACKBONES = ("resnet18", "resnet34", "convnext_tiny", "segformer_b2")
_LOCAL_SEGFORMER_DIR = (
    Path(__file__).resolve().parents[1] / "data" / "real_datasets" / "pretrained_segformer_b2"
)


class _ConvBNAct(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        pad = kernel // 2
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, kernel, stride=stride, padding=pad, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ResNetPyramidEncoder(nn.Module):
    """提取 ResNet18/34 的 1/2 边缘特征与 1/4..1/32 四级金字塔特征。"""

    out_channels = (64, 64, 128, 256, 512)

    def __init__(self, variant: str, pretrained: bool):
        super().__init__()
        if variant == "resnet18":
            weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = tvm.resnet18(weights=weights)
        elif variant == "resnet34":
            weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            net = tvm.resnet34(weights=weights)
        else:
            raise ValueError(f"未知 ResNet 变体: {variant!r}")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)   # 1/2
        self.pool = net.maxpool                                    # 1/4
        self.layer1 = net.layer1                                   # 1/4
        self.layer2 = net.layer2                                   # 1/8
        self.layer3 = net.layer3                                   # 1/16
        self.layer4 = net.layer4                                   # 1/32

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c1 = self.stem(x)
        c2 = self.layer1(self.pool(c1))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c1, c2, c3, c4, c5


class _ConvNeXtPyramidEncoder(nn.Module):
    """提取 ConvNeXt-Tiny 的 1/4..1/32 特征并附带轻量 1/2 边缘细节分支。"""

    out_channels = (48, 96, 192, 384, 768)

    def __init__(self, pretrained: bool):
        super().__init__()
        weights = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        net = tvm.convnext_tiny(weights=weights)
        self.detail_stem = nn.Sequential(
            _ConvBNAct(3, 32, kernel=3, stride=2),
            _ConvBNAct(32, 48, kernel=3, stride=1),
        )
        self.s0 = nn.Sequential(net.features[0], net.features[1])  # 1/4, 96
        self.s1 = nn.Sequential(net.features[2], net.features[3])  # 1/8, 192
        self.s2 = nn.Sequential(net.features[4], net.features[5])  # 1/16, 384
        self.s3 = nn.Sequential(net.features[6], net.features[7])  # 1/32, 768

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c1 = self.detail_stem(x)
        c2 = self.s0(x)
        c3 = self.s1(c2)
        c4 = self.s2(c3)
        c5 = self.s3(c4)
        return c1, c2, c3, c4, c5


class _SegFormerB2PyramidEncoder(nn.Module):
    """基于街景预训练 SegFormer MiT-B2 的位置编码无关四级金字塔 + 1/2 边缘细节分支。"""

    out_channels = (48, 64, 128, 320, 512)

    def __init__(self, pretrained: bool, fixed_config: dict | None = None):
        super().__init__()
        from transformers import SegformerConfig, SegformerModel

        self.detail_stem = nn.Sequential(
            _ConvBNAct(3, 32, kernel=3, stride=2),
            _ConvBNAct(32, 48, kernel=3, stride=1),
        )
        if fixed_config is not None:
            if pretrained:
                raise ValueError("fixed_config requires pretrained=False")
            self.mit = SegformerModel(SegformerConfig.from_dict(fixed_config))
        elif pretrained and (_LOCAL_SEGFORMER_DIR / "config.json").is_file():
            self.mit = SegformerModel.from_pretrained(str(_LOCAL_SEGFORMER_DIR))
        elif pretrained:
            self.mit = SegformerModel.from_pretrained(
                "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
            )
        else:
            cfg = SegformerConfig(
                num_channels=3,
                depths=[3, 4, 6, 3],
                hidden_sizes=[64, 128, 320, 512],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                sr_ratios=[8, 4, 2, 1],
            )
            self.mit = SegformerModel(cfg)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c1 = self.detail_stem(x)
        out = self.mit(x, output_hidden_states=True, return_dict=False)
        hidden_states = out[1]
        c2, c3, c4, c5 = hidden_states[-4:]
        return c1, c2, c3, c4, c5


class _AnisotropicStripBlock(nn.Module):
    """各向异性十字条带卷积：增强任意走向细长道路标线的感受野与连通性。"""

    def __init__(self, channels: int):
        super().__init__()
        self.h_conv = nn.Conv2d(
            channels, channels, kernel_size=(1, 7), padding=(0, 3),
            groups=channels, bias=False,
        )
        self.v_conv = nn.Conv2d(
            channels, channels, kernel_size=(7, 1), padding=(3, 0),
            groups=channels, bias=False,
        )
        self.proj = _ConvBNAct(channels, channels, kernel=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(self.h_conv(x) + self.v_conv(x))


class CQRoadNet(nn.Module):
    """通道资格对齐的多任务道路与标线识别网络。"""

    def __init__(
        self,
        backbone: str = "resnet34",
        fpn_channels: int = 128,
        pretrained: bool = True,
        n_road_classes: int = N_ROAD_CLASSES,
        n_line_classes: int = N_LINE_CLASSES,
        n_subclasses: int = N_SUBCLASSES,
        segformer_config: dict | None = None,
    ):
        super().__init__()
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"不支持的骨干 {backbone!r}，可选 {SUPPORTED_BACKBONES}"
            )
        if segformer_config is not None and backbone != "segformer_b2":
            raise ValueError("segformer_config requires segformer_b2")
        self.backbone_name = backbone
        self.fpn_channels = int(fpn_channels)
        self.n_road_classes = int(n_road_classes)
        self.n_line_classes = int(n_line_classes)
        self.n_subclasses = int(n_subclasses)

        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        if backbone in ("resnet18", "resnet34"):
            self.encoder = _ResNetPyramidEncoder(backbone, pretrained=pretrained)
        elif backbone == "segformer_b2":
            self.encoder = _SegFormerB2PyramidEncoder(pretrained=pretrained, fixed_config=segformer_config)
        else:
            self.encoder = _ConvNeXtPyramidEncoder(pretrained=pretrained)

        ch1, ch2, ch3, ch4, ch5 = self.encoder.out_channels
        fpn_c = self.fpn_channels

        self.lat2 = nn.Conv2d(ch2, fpn_c, 1, bias=False)
        self.lat3 = nn.Conv2d(ch3, fpn_c, 1, bias=False)
        self.lat4 = nn.Conv2d(ch4, fpn_c, 1, bias=False)
        self.lat5 = nn.Conv2d(ch5, fpn_c, 1, bias=False)

        self.smooth2 = _ConvBNAct(fpn_c, fpn_c, 3)
        self.smooth3 = _ConvBNAct(fpn_c, fpn_c, 3)
        self.smooth4 = _ConvBNAct(fpn_c, fpn_c, 3)

        self.fuse_pyramid = nn.Sequential(
            _ConvBNAct(fpn_c * 4, fpn_c, 3),
            _AnisotropicStripBlock(fpn_c),
        )
        detail_c = max(32, fpn_c // 2)
        self.detail_proj = _ConvBNAct(ch1, detail_c, 1)
        self.refine_half = nn.Sequential(
            _ConvBNAct(fpn_c + detail_c, detail_c, 3),
            _AnisotropicStripBlock(detail_c),
        )

        # 路面头依赖宏观上下文（从 1/4 金字塔特征解码更稳）
        self.road_head = nn.Sequential(
            _ConvBNAct(fpn_c, detail_c, 3),
            nn.Conv2d(detail_c, self.n_road_classes, 1),
        )
        # 标线存在性、细粒度属性与方向场依赖 1/2 锐利细节特征
        self.line_head = nn.Sequential(
            _ConvBNAct(detail_c, detail_c, 3),
            nn.Conv2d(detail_c, self.n_line_classes, 1),
        )
        # 面状/符号标线（斑马线·停止线·箭头）与纵向车道线解耦：独立二值头，
        # 与 line_head 并列直吃 detail。严禁拼接 symbol_h 进 subclass_head 的输入，
        # 否则 subclass_head.0.block.0.weight 的 in_channels 变化，Stage 4–8
        # checkpoint 会全部加载失败（契约 C6）。
        self.symbol_head = nn.Sequential(
            _ConvBNAct(detail_c, detail_c, 3),
            nn.Conv2d(detail_c, self.n_line_classes, 1),
        )
        self.subclass_head = nn.Sequential(
            _ConvBNAct(detail_c + self.n_line_classes, detail_c, 3),
            nn.Conv2d(detail_c, self.n_subclasses, 1),
        )
        self.tangent_head = nn.Sequential(
            _ConvBNAct(detail_c, 32, 3),
            nn.Conv2d(32, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """输入 ``(B, 3, H, W)`` float ``[0, 1]``，返回与原图同尺寸的五路预测字典。"""
        in_h, in_w = x.shape[-2], x.shape[-1]
        mean = self.img_mean.to(dtype=x.dtype, device=x.device)
        std = self.img_std.to(dtype=x.dtype, device=x.device)
        xn = (x - mean) / std

        c1, c2, c3, c4, c5 = self.encoder(xn)
        p5 = self.lat5(c5)
        p4 = self.smooth4(
            self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        )
        p3 = self.smooth3(
            self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth2(
            self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        )

        q_size = p2.shape[-2:]
        cat_fpn = torch.cat(
            [
                p2,
                F.interpolate(p3, size=q_size, mode="bilinear", align_corners=False),
                F.interpolate(p4, size=q_size, mode="bilinear", align_corners=False),
                F.interpolate(p5, size=q_size, mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        fused_q = self.fuse_pyramid(cat_fpn)

        road_q = self.road_head(fused_q)
        road_logits = F.interpolate(
            road_q, size=(in_h, in_w), mode="bilinear", align_corners=False
        )

        half_size = c1.shape[-2:]
        up_half = F.interpolate(
            fused_q, size=half_size, mode="bilinear", align_corners=False
        )
        detail = self.refine_half(torch.cat([up_half, self.detail_proj(c1)], dim=1))

        line_h = self.line_head(detail)
        symbol_h = self.symbol_head(detail)
        sub_h = self.subclass_head(torch.cat([detail, line_h], dim=1))
        tan_h = self.tangent_head(detail)

        line_logits = F.interpolate(
            line_h, size=(in_h, in_w), mode="bilinear", align_corners=False
        )
        symbol_logits = F.interpolate(
            symbol_h, size=(in_h, in_w), mode="bilinear", align_corners=False
        )
        subclass_logits = F.interpolate(
            sub_h, size=(in_h, in_w), mode="bilinear", align_corners=False
        )
        tan_raw = F.interpolate(
            tan_h, size=(in_h, in_w), mode="bilinear", align_corners=False
        )
        tangent = F.normalize(tan_raw.float(), p=2.0, dim=1, eps=1e-4).to(x.dtype)

        return {
            "road_logits": road_logits,
            "line_logits": line_logits,
            "symbol_logits": symbol_logits,
            "subclass_logits": subclass_logits,
            "tangent": tangent,
        }


class _ONNXExportWrapper(nn.Module):
    """用于 ONNX 导出的扁平张量输出包装器。

    ## 为什么默认仍是四元组

    四输出（``road_logits / line_logits / subclass_logits / tangent``）是既有
    C++/ONNX 消费端的**冻结输出契约**：输出名、顺序、shape 一旦变化，所有已发布
    模型的 ONNX 输出绑定都会失效。所以默认 ``include_symbol=False`` 的四路行为
    一字未改，包括导出的 output_names 与 dynamic_axes。

    ## 为什么需要 ``include_symbol``

    Phase 3-B 的实时学生臂带 ``symbol_head``，而符号通道的融合
    （``max(line_fg, symbol_fg)``）在 Python 后处理里做。导出时若不带上符号路，
    部署端就只能拿 line 通道替代，箭头/斑马线的召回会直接掉回 V3c 之前的水平。
    因此提供**显式选择**：``include_symbol=True`` 时输出五元组，符号路插在
    ``line_logits`` 之后（与 ``CQRoadNet.forward`` 的字典顺序一致）。

    这条路是新增的，不影响任何既有导出。
    """

    def __init__(self, net: CQRoadNet, *, include_symbol: bool = False):
        super().__init__()
        self.net = net
        self.include_symbol = bool(include_symbol)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.net(x)
        if self.include_symbol:
            return (
                out["road_logits"],
                out["line_logits"],
                out["symbol_logits"],
                out["subclass_logits"],
                out["tangent"],
            )
        return (
            out["road_logits"],
            out["line_logits"],
            out["subclass_logits"],
            out["tangent"],
        )

    @staticmethod
    def output_names(include_symbol: bool = False) -> list[str]:
        """导出用的输出名，与 ``forward`` 的顺序严格对应。

        放在这里而不是散在 ``export_onnx`` 里，是为了让"加一路输出"这件事
        只有一个改动点——名字和顺序分处两地是这类 bug 的高发区。
        """
        if include_symbol:
            return ["road_logits", "line_logits", "symbol_logits",
                    "subclass_logits", "tangent"]
        return ["road_logits", "line_logits", "subclass_logits", "tangent"]
