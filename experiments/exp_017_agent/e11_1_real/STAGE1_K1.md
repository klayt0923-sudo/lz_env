# E11-1 REAL — Stage 1 (K1, n=2000, visual evidence cards)

- is_synthetic: **False**
- n_model_calls/query: 1.0
- accuracy: **0.5185**  (C3 0.718 / CV-A1 0.8065)
- delta vs CV-A1: **-28.8 pp**
- rescued/damaged vs CV-A1: 29 / 605 (net -576)
- fallback_rate: **0.575**
- CU/query: 725.3  pp_per_1000CU: -39.7053

## 关键分解（fallback 主导）

| 子集 | n | accuracy |
|---|---:|---:|
| 全部 | 2000 | 0.5185 |
| 解析成功（模型真的作答） | 850 | **0.2671** |
| 解析失败回落 C3#1 | 1150 | 0.7043 |

> 模型真正作答时准确率 **0.2671**，远低于 C3 的 0.718；
> 55%+ 的调用根本无法产出合法 JSON，回落候选#1（≈C3 top-1）才把整体拉到 0.52。

## per-fold

| fold | n | acc |
|---|---:|---:|
| G | 520 | 0.5308 |
| H | 705 | 0.539 |
| L | 190 | 0.5053 |
| X | 585 | 0.4872 |
