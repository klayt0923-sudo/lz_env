# exp_017_agent — 代码骨架（纯 CPU）

> 冻结依据：`EXP017_AGENT_FINAL_SPEC_v3.1.4.md`（commit `cfe12ff`）+ `spec/Agent_Action_Schema.json`（21 `$defs`）。
> 当前状态：**SPECIFICATION FREEZE → E11-0 PRE-FLIGHT WAITING**。
> **本目录的 CPU 代码不导入 torch、不初始化 CUDA、不加载权重**；GPU 相关脚本一律由放行令守卫。

---

## 目录结构

```
exp_017_agent/
├── code/                      # 纯 CPU 库（numpy + Pillow + 标准库）
│   ├── canonical.py           # 规范化 JSON、12 位有效数字、evidence_id / dedup_key
│   ├── constants.py           # 冻结常量（1536 / 512 / 7 / 6、规则表、网格）
│   ├── mini_schema.py         # 内置 JSON Schema 子集校验器（无第三方依赖）
│   ├── schema_validate.py     # 冻结 Schema 加载（含 F-7 workaround）+ 双引擎入口
│   ├── runtime_checks.py      # R-1 ~ R-20 运行时断言
│   ├── card_builder.py        # Evidence Card 确定性生成（唯一 12 字段 dataclass）
│   ├── replayer.py            # ActionEvent 重放 + Evidence 去重 + 终态路由 / L4 降级
│   ├── equivariance.py        # 120 排列等变 + Query/Support 互换
│   └── q25_audit.py           # q25_A / q25_B 独立计算 + 子集隔离审计
├── preflight/
│   ├── _guard.py              # 放行令守卫（无令 exit 2，不导入 torch）
│   ├── run_s1_env.py          # S1 环境（需放行令）
│   ├── run_s2_model.py        # S2 模型加载 + 视觉通路实测（需放行令）
│   ├── run_s3_protocol.py     # S3 Schema / 等变 / 重放（--cpu-only 可无卡运行）
│   ├── run_s4_cost.py         # S4 成本 + 合规 + SHA256（需放行令）
│   ├── run_all.py             # 总入口（S3→S1→S2→S4）
│   ├── make_templates.py      # 生成 9 份 JSON 模板 + REPORT.md 骨架
│   ├── templates/             # 9 JSON + REPORT.md（全部 status=NOT_RUN）
│   └── cpu_dryrun/            # S3 纯 CPU 试跑产物（真实生成）
├── tests/                     # 109 个单测（unittest，纯 CPU）
├── spec/                      # 冻结规格（v3.1.4）
├── logs/  metrics/  episodes/ # 运行期产物目录
└── README.md
```

## 快速运行（无卡）

```powershell
$env:PYTHONPATH = "<repo>\experiments"
python experiments/exp_017_agent/tests/run_tests.py
python experiments/exp_017_agent/preflight/run_s3_protocol.py --cpu-only
python experiments/exp_017_agent/preflight/make_templates.py
```

## 放行后（E11-0）

```powershell
$env:EXP017_E11_0_RELEASE = "E11-0-GRANTED-2026-12-07"
python experiments/exp_017_agent/preflight/run_all.py
```

守卫：`EXP017_E11_0_RELEASE` 缺失或格式不符 → 退出码 **2**，且**不导入 torch、不触碰 CUDA**。

## 禁止事项（E11-0 放行前）

- 新模型训练、LoRA / QLoRA
- 9,331 全量推理、内层阈值搜索、Prompt 调优
- 访问 `val_agent` / HUST-OBC `Y` 源 / `test_frozen`
- 修改冻结 5-shot 支持集或 `exp_011`–`exp_016` 结果

## 已知问题

### F-7：冻结 Schema 的 `$comment` 类型

`spec/Agent_Action_Schema.json` 把 `$comment` 写成**字符串数组**，而 JSON Schema 规范要求字符串。
影响范围：**仅** meta-validation（`check_schema()`）；实例校验不受影响（`$comment` 是注解）。
处理：`schema_validate.load()` 在校验副本中把它规范化为拼接字符串，**冻结文件未改动**。
→ 需 GPT 裁决是否解冻修改。

### F-8：`non_mutual_fallback` 是防御性分支

对**有限**相似度矩阵，双向互近邻集合数学上必非空（严格最大元链必然收敛到一对同时为行/列最大），
因此正常工作路径恒为 `mutual_nn`；`void` 由全 NaN/Inf 触发。该分支保留实现并单独单测。

## 历史编号说明

`exp_011`–`exp_016` 为已完成的纯 CV 机制筛查实验，**未改动**。
本 Agent 研究使用 `exp_017_agent` 编号以避让历史目录。
