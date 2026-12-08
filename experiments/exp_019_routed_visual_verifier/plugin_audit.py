"""插件审计 223/231/256（纯 CPU）：类名、张量维度、参数量、FLOPs、依赖、出处。"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn

SRC = Path("/home/lhdx/r08/plugin_audit")
OUT = Path("/home/lhdx/r08/plugin_audit/plugin_audit_223_231_256.json")
C_LIST = [384, 768]
HW = 16


def load(mod_name: str, fname: str):
    spec = importlib.util.spec_from_file_location(mod_name, SRC / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def count_params(mod):
    return sum(p.numel() for p in mod.parameters())


def conv_flops(cin, cout, k, h, w, groups=1):
    return 2 * h * w * cout * (cin // groups) * k * k


def audit_223():
    m = load("m223", "223 Parameter-Free Edge-Structure Attention（MICCAI 2026）.py")
    net = m.PFESA()
    x = torch.randn(1, 384, HW, HW)
    t0 = time.perf_counter()
    y = net(x)
    dt = (time.perf_counter() - t0) * 1000
    # FFT 1 次正 + 2 次逆（H×W 复数）
    fft_flops = 3 * 5 * HW * HW * 3 * 384  # 粗估 O(N log N)，按 5Nlog2N 计
    rows = []
    for C in C_LIST:
        n2 = m.PFESA()
        rows.append({"C": C, "params": count_params(n2), "trainable_params": sum(
            p.numel() for p in n2.parameters() if p.requires_grad),
            "flops_approx_MFLOPs": round((fft_flops * C / 384) / 1e6, 3)})
    return {
        "file": "223 Parameter-Free Edge-Structure Attention（MICCAI 2026）.py",
        "classes": ["PFESA"],
        "main_class": "PFESA",
        "init_args": {"base_ratio": 0.1},
        "forward_signature": "forward(self, input_feature: Tensor[B,C,H,W]) -> Tensor[B,C,H,W]",
        "io_verified": {"input": list(x.shape), "output": list(y.shape), "same_shape": list(x.shape) == list(y.shape)},
        "dinov2_patch_compat": {
            "expected_input": "[B, C, 16, 16]",
            "works_directly": True,
            "note": "纯逐元素/FFT 运算，无固定分辨率假设，16×16 可直接跑（已在 384×16×16 上实测）"},
        "params_by_C": rows,
        "cpu_forward_ms_C384_16x16": round(dt, 2),
        "deps": ["torch", "torch.fft（标准库内置）"],
        "extra_deps": [],
    }


def audit_231():
    try:
        m = load("m231", "231 Low-frequency Guided Feature Purification(CVPR 2026).py")
    except Exception as e:
        return {"file": "231 Low-frequency Guided Feature Purification(CVPR 2026).py",
                "import_error": f"{type(e).__name__}: {e}",
                "deps": ["torch", "pytorch_wavelets（第三方）"],
                "extra_deps": ["pytorch_wavelets（未安装则无法实例化）"]}
    rows, io = [], None
    for C in C_LIST:
        try:
            net = m.LowFrequencyGuidedFeaturePurification(in_channels=C)
            x = torch.randn(1, C, HW, HW)
            t0 = time.perf_counter()
            y = net(x)
            dt = (time.perf_counter() - t0) * 1000
            if io is None:
                io = {"input": list(x.shape), "output": list(y.shape),
                      "same_shape": list(x.shape) == list(y.shape),
                      "cpu_forward_ms": round(dt, 2)}
            rows.append({"C": C, "params": count_params(net),
                         "params_breakdown": {
                             "spatial_attn_conv": count_params(net.low_frequency_spatial_attention),
                             "learnable_sigmas": sum(p.numel() for p in net.high_frequency_gaussian_smoothing.learnable_sigmas)
                             if net.enable_gaussian_smoothing else 0},
                         "half_res_feature_map": f"{C}->{4*C} at {HW//2}x{HW//2} (DWT 半分辨率)"})
        except Exception as e:
            rows.append({"C": C, "error": f"{type(e).__name__}: {e}"})
    return {
        "file": "231 Low-frequency Guided Feature Purification(CVPR 2026).py",
        "classes": ["DiscreteWaveletTransform2D", "InverseDiscreteWaveletTransform2D",
                    "SpatialAttentionMapGenerator", "LearnableGaussianSmoothingBank",
                    "LowFrequencyGuidedFeaturePurification"],
        "main_class": "LowFrequencyGuidedFeaturePurification",
        "init_args": {"in_channels": "必填", "wavelet_type": "haar", "padding_mode": "symmetric",
                      "enable_gaussian_smoothing": True, "high_frequency_threshold": 0.5},
        "forward_signature": "forward(self, input_feature: Tensor[B,C,H,W]) -> Tensor[B,C,H,W]",
        "io_verified": io,
        "dinov2_patch_compat": {
            "expected_input": "[B, C, 16, 16]",
            "works_directly": True,
            "caveats": ["DWT 会把 16×16 降到 8×8 再插值回 8×8，输出经 IDWT 插值回 16×16",
                        "内部使用 torch.cuda.amp.autocast 上下文（在纯 CPU 上会退化，但不报错）",
                        "padding_mode='symmetric' 需 pytorch_wavelets 支持"]},
        "params_by_C": rows,
        "deps": ["torch", "torch.nn.functional", "pytorch_wavelets"],
        "extra_deps": ["pytorch_wavelets（pip install PyWavelets pytorch_wavelets）"],
    }


def audit_256():
    m = load("m256", "256 Component-wise Attention(CVPR 2026).py")
    rows = []
    io = None
    for C in C_LIST:
        net = m.ComponentWiseAttention(in_channels=C, kernel_size=7)
        x = torch.randn(1, C, HW, HW)
        t0 = time.perf_counter()
        y = net(x)
        dt = (time.perf_counter() - t0) * 1000
        if io is None:
            io = {"input": list(x.shape), "output": list(y.shape),
                  "same_shape": list(x.shape) == list(y.shape), "cpu_forward_ms": round(dt, 2)}
        rows.append({"C": C, "params": count_params(net),
                     "flops_depthwise_MFLOPs": round(conv_flops(C, C, 7, HW, HW, groups=C) / 1e6, 3),
                     "flops_pointwise_MFLOPs": round(conv_flops(C, C, 1, HW, HW) / 1e6, 3),
                     "flops_total_MFLOPs": round((conv_flops(C, C, 7, HW, HW, groups=C)
                                                  + conv_flops(C, C, 1, HW, HW)) / 1e6, 3)})
    return {
        "file": "256 Component-wise Attention(CVPR 2026).py",
        "classes": ["ComponentWiseAttention"],
        "main_class": "ComponentWiseAttention",
        "init_args": {"in_channels": "必填", "kernel_size": 7},
        "forward_signature": "forward(self, input_features: Tensor[B,C,H,W]) -> Tensor[B,C,H,W]",
        "io_verified": io,
        "dinov2_patch_compat": {
            "expected_input": "[B, C, 16, 16]",
            "works_directly": True,
            "note": "depthwise 7×7 + 1×1，无分辨率假设；注意 16×16 下 7×7 padding=3 会引入边界效应"},
        "params_by_C": rows,
        "deps": ["torch"],
        "extra_deps": [],
    }


def meta():
    return {
        "223": {"paper_title_in_comment": "PFESA: FFT-based Parameter-Free Edge and Structure Attention for Medical Image Segmentation（MICCAI 2026）",
                "url_in_comment": "https://papers.miccai.org/miccai-2025/paper/3694_paper.pdf",
                "year_label_in_comment": "MICCAI 2026",
                "anomaly": "注释写 MICCAI 2026，但 URL 路径是 miccai-2025 → 年份自相矛盾，必须人工核实",
                "video_in_comment": "https://www.bilibili.com/video/BV185gh68EF2/"},
        "231": {"paper_title_in_comment": "Seeing Through the Noise: Improving Infrared Small Target Detection and Segmentation from Noise Suppression Perspective（CVPR 2026）",
                "url_in_comment": "https://arxiv.org/abs/2508.06878",
                "year_label_in_comment": "CVPR 2026",
                "anomaly": "arXiv 2508.xxxxx 编号对应 2025-08 提交，标注 CVPR 2026 需人工核实是否已中稿",
                "video_in_comment": "https://www.bilibili.com/video/BV1BZ5s66EyH/"},
        "256": {"paper_title_in_comment": "Multinex: Lightweight Low-light Image Enhancement via Multi-prior Retinex (CVPR 2026)",
                "url_in_comment": "https://arxiv.org/abs/2604.10359",
                "year_label_in_comment": "CVPR 2026",
                "anomaly": "arXiv 编号 2604.xxxxx 指向 2026-04，晚于当前日期，**编号疑似不存在/伪造**，必须人工核实",
                "video_in_comment": "https://www.bilibili.com/video/BV1bu1SzJEHP/"},
        "common_note": "三个文件的论文信息均来自 B 站/公众号教学代码注释，严禁直接照搬进论文；必须逐条核对原文与作者。",
    }


def main() -> int:
    res = {"audit": "plugin_audit_223_231_256", "torch_version": torch.__version__,
           "cuda_used": False, "device": "cpu", "input_resolution": [HW, HW],
           "modules": {}, "paper_metadata": meta()}
    for name, fn in (("223", audit_223), ("231", audit_231), ("256", audit_256)):
        try:
            res["modules"][name] = fn()
            print(f"[{name}] OK")
        except Exception:
            res["modules"][name] = {"error": traceback.format_exc(limit=3)}
            print(f"[{name}] FAILED")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for k, v in res["modules"].items():
        print(k, json.dumps({kk: vv for kk, vv in v.items()
                             if kk in ("main_class", "io_verified", "params_by_C", "extra_deps")},
                            ensure_ascii=False)[:400])
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
