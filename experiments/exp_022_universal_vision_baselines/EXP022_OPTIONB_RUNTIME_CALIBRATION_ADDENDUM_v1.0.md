# EXP022 Option B 运行时校准附录 v1.0（E3-SupCon 双臂 FP32）

## 1. 历史口径（不适用于当前协议）
SPEC v1.2 §3.6 的 **`300 runs / 11.17 h`** 属 **EXP021 BF16 单臂**记账口径
（`exp021_factorial.py:193` `torch.autocast(device_type="cuda", dtype=torch.bfloat16)`），
**不能直接代表当前 FP32 ONLY 双臂执行耗时**。

## 2. 当前正式协议与运维规划
- 协议：**FP32 ONLY，双臂匹配对照 600 runs**
  （`e3_nocontrast` 288 inner + 12 outer；`e3_supcon` 288 inner + 12 outer；4 折 X/G/H/L × 3 seeds × 3 rounds × 8 组合）。
- 运维规划区间：**粗估 `~50–70 h`**。该区间**仅为外推规划、非实测**；
  正式耗时以未来真实 Option B `cuda:0` GPU Smoke 校准与逐 run 遥测（`resource.elapsed_sec`）为准。

## 3. 断点续跑
支持按**完整 run 边界**依赖 12 元 `resume_key`（含 `device` / `is_cpu_ci_micro`）+ 协议指纹
（配置 SHA256 / runner 源码 SHA256 / 增强协议）跨 GPU 预约窗口续跑；
**绝不缩减双臂、种子、外折，也不切换混合精度**。

## 4. dry-run 记账
dry-run 已**移除**把历史 `11.17 h` 硬编码为 PASS 条件的逻辑；现仅校验结构不变量
（`576 inner + 24 outer = 600`、双臂各 288+12 对称、8 超参组合、输出隔离、FP32/λ=1/T=0.07/128 维），
预算数值只作为报告字段输出，**不参与 PASS 判定**。
