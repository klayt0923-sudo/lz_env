"""Task 1：六项文档/脚本修复（纯 CPU，不改任何原始预测）。

1) 撤销「严格 compute-matched」表述 → GPT 规定原文 + 如实说明原因 + 方法定位
2) τ 网格上界命中数 4/9 → 5/9
3) exp021_report.py 纯文本 JSON 回退路径 + 开发阶段描述性结果标注
4) C0/C1/B2 拟合集说明全仓统一
5) stage1_v2_report.py 的 p_two_sided 兼容性 bug
6) 网格不外扩（仅确认，不改动）
"""

from __future__ import annotations

import io
import re
from pathlib import Path

ROOT = Path(r"D:\刘圳\第三篇论文")
E20 = ROOT / "experiments/exp_020_cross_carrier_repr"
E21 = ROOT / "experiments/exp_021_matched_factorial"

GPT_SENTENCE = ("Same batch-generation protocol and maximum training budget, with nested "
                "arm-specific early stopping and outer training schedules.")

WHY = """**为什么不能说「严格 compute-matched」**（本轮如实更正）：
1. **内层早停逐臂不同**——六臂的 `best_epoch` 由各自的 `C_eval` 独立选出（patience=3），实际训练 epoch 数不同，故实际优化步数不同；
2. **外层 Epoch 逐臂不同**——外层用的是各臂内层选出的 `epochs[k]`，六臂不一致；
3. **`CE(B)` 与对比损失路由不同头部**——`CE(B)` 走 cls 头，`L_CC(B)/L_SupCon(B)` 走 metric 头，且 `Heads.forward()` 被调用两次，故单步 FLOPs 并不严格相等（量级相近但非恒等）；
4. **`batch_id_hash` 只证明「计划批次序列」对齐**——即同一 `(seed, split)` 下六臂读到的图像序列与批次划分相同，不证明实际执行的步数相同；
5. **门控 2 的 40 条审计记录不等于 72 次外层独立证明**——其中 36 条为内层 (3 种子 × 12 轮)，4 条为外层 seed 42 的 4 折；seed 43/44 的外层未单独留哈希存证。"""

POSITIONING = """### 方法定位（终审口径）

| 项 | 定位 | 允许的表述 |
|---|---|---|
| `E3-noContrast` | **Balanced Softmax 的核心简化方案** | 作为「只加 BS、不加对比项」的最小改动模型推荐 |
| `E3-SupCon` | **最高性能候选** | 作为性能上限候选报告，不宣称已确认的机制 |
| `L_CC` | **从默认模型移除，仅保留负向消融** | 只作为「不采用」的反例 |
| `SupCon`（+0.699 pp） | **方向性增益** | 只能说「方向一致、量级 +0.7 pp」，**不得宣称确认性显著** |
| `Balanced Softmax`（+1.297 pp） | **最稳定的观察性主效应** | 属**主要因子对比**，须与 SPEC 预登记的 6 项 Holm 机制比较**分开报告** |

> **严禁**把 Balanced Softmax 的主效应包装成「Holm 校正后的结论」——它不在预登记的 6 项 Holm 族内。
> 正确表述：「BS 主效应在 3/3 种子上 CI 下界 > 0（观察性主效应）；预登记的 6 项机制比较经 Holm 校正后 0/6 显著（确认性检验）。」"""


PAY_POS = POSITIONING


def patch_tau_count(txt: str) -> str:
    return txt.replace("`τ*` 在 4/9 个 (臂,种子) 上取到网格上界 **1.5**",
                       "`τ*` 在 **5/9** 个 (臂,种子) 上取到网格上界 **1.5**"
                       "（`E3-noContrast` 3 次 + `E3` 1 次 + `E3-SupCon` 1 次）")


def main() -> int:
    log = []

    # ---------- (5) stage1_v2_report.py：p_two_sided → p_add_one / p_display ----------
    p = E20 / "stage1_v2_report.py"
    s = p.read_text(encoding="utf-8")
    n0 = s.count("p_two_sided")
    s = s.replace('f"| {b[\'top1\'][\'p_two_sided\']:.4f} | {b[\'macro_f1\'][\'delta_pp\']:+.3f} "',
                  'f"| {b[\'top1\'][\'p_display\']} | {b[\'macro_f1\'][\'delta_pp\']:+.3f} "')
    s = s.replace('f"| {b[\'macro_f1\'][\'p_two_sided\']:.4f} |")',
                  'f"| {b[\'macro_f1\'][\'p_display\']} |")')
    s = s.replace('"p_macro": bp["macro_f1"]["p_two_sided"],',
                  '"p_macro": bp["macro_f1"]["p_add_one"],\n                "p_macro_display": bp["macro_f1"]["p_display"],')
    s = s.replace('pv[src] = bp["macro_f1"]["p_two_sided"]',
                  'pv[src] = bp["macro_f1"]["p_add_one"]')
    p.write_text(s, encoding="utf-8")
    log.append(f"(5) stage1_v2_report.py: p_two_sided 出现 {n0} 次 → 剩余 {s.count('p_two_sided')} 次")

    # ---------- (1)(2) EXP021_SPEC.md ----------
    p = E21 / "EXP021_SPEC.md"
    s = p.read_text(encoding="utf-8")
    old = s[s.index("## 3. `optimizer-step-matched`"):s.index("## 4. 嵌套协议")]
    new = f"""## 3. 计算量对齐的**准确**表述（本轮更正）

> **正式口径（GPT 规定原文）**：
> *"{GPT_SENTENCE}"*

| 我们做了什么 | 我们**没有**主张什么 |
|---|---|
| 同一 `(seed, split)` 下**只生成一次** Stream A/B 批次序列，六臂共用（`batch_id_hash` 一致） | ❌ 不主张「实际总 FLOPs 与优化步数完全相等」 |
| 六臂共享 batch size（每流 32）、最大 epoch 预算（8）、LoRA r=8、学习率、优化器、wd、增强白名单 | ❌ 不主张「严格 compute-matched」 |
| 三种辅助目标消费同一份 Stream B 样本（数据预算对齐） | ❌ 不主张「单步 FLOPs 恒等」 |

{WHY}

{PAY_POS}

> 因此本实验的准确定位是：**批次生成协议与最大训练预算相同，差异来自逐臂嵌套早停与外层训练日程**。

"""
    s = s.replace(old, new)
    p.write_text(s, encoding="utf-8")
    log.append("(1) EXP021_SPEC.md §3 已改写")

    # ---------- (1)(2) EXP021_REPORT.md ----------
    p = E21 / "EXP021_REPORT.md"
    s = p.read_text(encoding="utf-8")
    s = s.replace(
        """三种辅助目标（`CE(B)` / `L_CC(B)` / `L_SupCon(B)`）**消费的是同一份 Stream B 样本的同一份特征**。
因此六臂的 **FLOPs 与优化步数逐 step 完全相同**（`batch_id_hash` 一致），
**唯一变量是损失公式** —— 本实验同时满足 `optimizer-step-matched` 与 `compute-matched`，
不存在「谁多吃数据/多算」的混淆。这是 EXP021 相对 Stage 2 的核心改进。""",
        f"""三种辅助目标（`CE(B)` / `L_CC(B)` / `L_SupCon(B)`）**消费的是同一批 Stream B 样本**，
六臂共享同一份**计划**批次序列（`batch_id_hash` 一致）、同一 batch size、同一最大 epoch 预算、
同一 LoRA 配置与优化器超参。

> **正式口径**：*"{GPT_SENTENCE}"*
>
> 本轮**撤销**此前「严格 `compute-matched` / 实际总 FLOPs 与优化步数完全相等」的说法。实际步数并不相等：
> ① 内层早停逐臂不同（patience=3，各臂 `best_epoch` 独立选出）；
> ② 外层用各臂内层选出的 `epochs[k]`，六臂不一致；
> ③ `CE(B)` 走 cls 头、对比损失走 metric 头，`Heads.forward()` 被调用两次，单步 FLOPs 相近但非恒等；
> ④ `batch_id_hash` 只证明**计划**批次序列对齐，不证明实际执行步数相同；
> ⑤ 门控 2 的 40 条审计记录（36 内层 + 4 外层 seed 42）不等于 72 次外层独立证明。

{PAY_POS}""")
    s = patch_tau_count(s)
    s = s.replace(
        "1. **在严格 step/compute-matched 下，Balanced Softmax 是唯一稳健的增益来源：+1.30 pp Macro-F1（3/3 种子 CI 下界 > 0）。**",
        "1. **Balanced Softmax 是最稳定的观察性主效应：+1.297 pp Macro-F1，3/3 种子方向为正且 3/3 CI 下界 > 0。**"
        "这是**主要因子对比**，不属于 SPEC 预登记的 6 项 Holm 族，故**不得**表述为「Holm 校正后显著」。")
    s = s.replace(
        "3. 因此 **EXP020 Stage 2 把 E3 的增益部分归因于 `L_CC` 的结论需要收窄**：那是与「CE(B) 对照」混淆的结果；compute-matched 后 `L_CC` 的净贡献不显著。",
        "3. 因此 **EXP020 Stage 2 把 E3 的增益部分归因于 `L_CC` 的结论需要收窄**：那是与「CE(B) 对照」混淆的结果；"
        "在批次协议与预算对齐后，`L_CC` 的净贡献不显著，**已从默认模型移除**。")
    p.write_text(s, encoding="utf-8")
    log.append("(1)(2) EXP021_REPORT.md §0/§9 已改写，4/9 → 5/9")

    # ---------- (4) STAGE1_V2_REPORT.md 拟合集统一 ----------
    p = E20 / "STAGE1_V2_REPORT.md"
    s = p.read_text(encoding="utf-8")
    s = s.replace("| C0 预训练 Patch-Mean + Ridge | 5-shot support，无梯度训练 |",
                  "| C0 预训练 Patch-Mean + Ridge | **Train_Query 拟合** Ridge（非 support），无梯度训练 |")
    s = s.replace("| C1 exp_001c Patch-Mean + Ridge | 5-shot support，无梯度训练 |",
                  "| C1 exp_001c Patch-Mean + Ridge | **Train_Query 拟合** Ridge（非 support），无梯度训练 |")
    s = s.replace("| **B2**（C3 Ridge） | 5-shot support + 闭式 Ridge |",
                  "| **B2**（C3 Ridge） | **Train_Query 拟合** Ridge + 候选池内 argmax（非 support） |")
    s = s.replace("1. E0/E1/E2 与 B0/B2 的**监督数据预算不同**（前者全量 Train_Query，后者 5-shot support）",
                  "1. E0/E1/E2 与 B0/B2 的**监督口径不同**（E 臂＝全量 Train_Query 训练参数化头；"
                  "B0＝5-shot support 余弦原型、零训练参数；B2＝Train_Query 拟合 Ridge＋候选池内 argmax）")
    p.write_text(s, encoding="utf-8")
    log.append("(4) STAGE1_V2_REPORT.md 的 C0/C1/B2 拟合集说明已统一")

    # ---------- (6) 网格不外扩：仅在 SPEC 加一条显式声明 ----------
    p = E21 / "EXP021_SPEC.md"
    s = p.read_text(encoding="utf-8")
    if "严禁外扩" not in s.split("## 2.")[1][:1200]:
        s = s.replace("## 3. 计算量对齐的**准确**表述（本轮更正）",
                      "### 2.1 网格冻结声明（终审再确认）\n\n"
                      "**不扩展** `τ ∈ {2.0, 3.0}`，**不增加** Epoch 搜索范围。"
                      "`τ*` 在 **5/9** 个 (臂,种子) 上命中上界 1.5，该事实如实披露但不据此扩网格。\n\n"
                      "## 3. 计算量对齐的**准确**表述（本轮更正）")
        p.write_text(s, encoding="utf-8")
    log.append("(6) SPEC 增加「网格冻结声明」")

    for line in log:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
