# Gate E4-D · 生产 Runner 接线与纯 CPU 回归 · 现状核验报告（只读）

- 分支 `feat/exp022-e4-psrg-prep` @ `d94302b`；CUDA_VISIBLE_DEVICES=''（纯 CPU，零真实图像，零 GPU）

## 已验证通过（本机服务器，只读复跑）
- **原有 26 项 CPU 单测：26/26 PASS**（`test_exp022_e4_cpu.py`；含 RC-01..RC-12；`real_image_reads=0 / gpu_bytes=0`）
- **--stage dry-run：PASS**（288 runs：6 臂 × (36 Inner + 12 Outer)；per-arm 48）
- **Option B selection.json SHA256 = `ae681aaac2139c384c0b77dc0537e47c63e7dc784776fd0fc50dc5b99013b07c` ✓**（与 D1 指定值一致）

## D1 · A+ 选参继承 — 未接线
- 已有：`exp022_e4_config.json` 的 `protocol.selection.inherit_map`（6 臂 → e3 映射全部正确）；`enumerate_runs_e4(cfg, hyper_resolver=…)` 预留接口
- 缺：hyper_resolver 绑定 selection.json 的 `(lr_head, tau)`；未在代码中断言 selection SHA；`main()` 仅开放 dry-run/params，无 inner/select/outer 生产 stage

## D2 · 统计协议一致性 — 未实现
- 缺：Inner Train 分桶 vs Option B 冻结频次桶分离；seen_only 与 Option B 对齐；10,000 次 Group-Cluster Bootstrap / Holm 的 E4 实现（仅 spec 文字）

## D3 · 完整执行治理 — 部分
- 已有：e4_guard（拒写 runs_optionb）、atomic_write_json_e4、append_record_e4、ledger_event_e4、recover_transactions_e4、verify_record_artifacts_e4、load_done_e4、strict JSON；指纹绑定 config/psrg/runner/base_runner/augment
- 缺：指纹未绑定 RC 模块 / selection.json / 资产 SHA；无单写入者锁；outer isolation audit 未接线；生产 stage 的重复拦截/预算计费未实现

## D4 · 全量纯 CPU 回归 — 部分
- 已通过：26/26 单测 + dry-run 288
- 缺：合成数据全 E2E（inner→select→outer→隔离审计）、负向篡改 Fail-Closed、中断恢复幂等、预测一致性等新增测试（因生产 stage 未接线而无法运行）

## 消融约定已固化（文档层）
- RC-SupCon 直接消融：`e4_psrg_rc_supcon − e4_psrg_supcon`；整体综合增益对照：`e4_psrg_rc_supcon` vs `e3_supcon`

## 结论
- E4-B（d94302b: RC 数学/单测/dry-run）完整保留；**Gate E4-D 的 D1–D4 接线与新增测试本轮未完成**（需后续补丁实现 inner/select/outer 生产 stage 与选择继承/统计/治理/测试）。
