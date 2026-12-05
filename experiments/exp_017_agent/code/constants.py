"""冻结常量（与 v3.1.4 规格逐项对应；改动即违反 FREEZE）。"""

from __future__ import annotations

PROTOCOL_VERSION = "exp_017_agent_v3.1.4"

# ---- 视觉预算（§4 / cost 协议 §4.2c、§4.5.3）--------------------------------
V_MAX_EPISODE = 1536          # 全 episode 累计视觉 token
V_MAX_PER_CALL = 512          # 单次模型调用
N_CARD_MAX = 6                # 每 episode 卡片数
N_IMAGE_PER_CARD = 3          # query_crop + support_crop + overlay
N_IMAGE_MAX = N_CARD_MAX * N_IMAGE_PER_CARD   # 18

# ---- 步数与调用（cost 协议 §4.5.3 C-1..C-8）--------------------------------
MAX_STEPS = 6                 # 非终态动作数上限
MAX_EVENTS = 7                # 含 1 条 ACT-STOP
MAX_MODEL_CALLS = 7           # 含至多 1 次额外终态调用；重试占用该额度
MAX_RETRIES = 1               # 每个决策点至多重试 1 次

# ---- DINO / patch（card 协议 §1–§3）----------------------------------------
PATCH_GRID = 16               # 16×16 = 256 patch
PATCH_PX = 14                 # 224 / 16
INPUT_PX = 224
CROP_PX = 28                  # 2×2 patch
UPSAMPLE_FACTOR = 3
CARD_IMG_PX = 84              # 28 × 3
TOPK = 5
POS_WEIGHT_SIGMA = 3.0        # r_pos 的位置权重 σ

# ---- 终态规则表（主规格 §6 = cost 协议 §4.5.2，逐字节一致）------------------
RULE_PRIORITY = ("R1_HIGH_CONF", "R2_EXHAUSTED", "R3_LOW_CONF")

ALLOWED_BY_RULE: dict[str, tuple[str, ...]] = {
    "R1_HIGH_CONF": ("COMMIT", "FALLBACK_CV"),
    "R2_EXHAUSTED": ("FALLBACK_CV", "ABSTAIN"),
    "R3_LOW_CONF": ("ABSTAIN", "FALLBACK_CV"),
}

TERMINALS = ("COMMIT", "ABSTAIN", "FALLBACK_CV")
NON_TERMINAL_ACTIONS = ("ACT-RETRIEVE", "ACT-LOCAL", "ACT-VERIFY")
ALL_ACTIONS = ("ACT-EXPAND", "ACT-RETRIEVE", "ACT-LOCAL", "ACT-VERIFY", "ACT-STOP")
TERMINAL_CHARGES = ("none", "same_call", "extra_call", "rule_only")
LEDGER_PURPOSES = ("decision", "terminal_extra", "retry")

# ---- 终态效用（nested 协议 §4.1.1，P3 监督标签）-----------------------------
UTILITY = {"COMMIT": "+1/-1", "FALLBACK_CV": "+1/-1", "ABSTAIN": "0"}
TIE_BREAK_TERMINAL = ("COMMIT", "FALLBACK_CV", "ABSTAIN")

# ---- 阈值（内层冻结；此处仅为默认网格，不得在推理期改动）--------------------
TAU_HI_GRID = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
TAU_LO_GRID = (0.30, 0.35, 0.40, 0.45, 0.50)
DELTA_QUANTILES = (0.10, 0.20, 0.30, 0.40, 0.50)
TAU_C_QUANTILES = (0.50, 0.60, 0.70, 0.80, 0.90)

# ---- 卡片哈希时纳入 params 的编码器标识 -------------------------------------
PNG_ENCODER = "PIL-PNG-optimizeFalse-exifNone"
