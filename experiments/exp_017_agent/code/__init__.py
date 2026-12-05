"""exp_017_agent 纯 CPU 工程骨架。

本包**不导入 torch、不初始化 CUDA、不加载任何模型权重**。
所有模块只依赖：numpy、Pillow、标准库；`jsonschema` 为可选依赖（缺失时自动退回内置校验器）。

冻结依据：`EXP017_AGENT_FINAL_SPEC_v3.1.4.md`（commit cfe12ff）与 `spec/Agent_Action_Schema.json`。
"""

__all__ = [
    "canonical",
    "constants",
    "mini_schema",
    "schema_validate",
    "runtime_checks",
    "card_builder",
    "replayer",
    "equivariance",
    "q25_audit",
]

PROTOCOL_VERSION = "exp_017_agent_v3.1.4"
TOOL_VERSION = "exp017-codegen-0.1.0"
