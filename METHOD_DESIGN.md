# GEVO 五任务统一视觉证据学习：源码核验、算法设计与 Qwen3.5 适配说明

**版本**：2026-10-29 · 研究设计与离线 CPU 原型（不是已训练模型）

## A. 研究问题与边界

目标是基于 Qwen3.5-4B 对 GEVO 五任务建立**统一的多任务生成模型**：

| 冻结任务 | 主要视觉需求 | 原 B1_comp DEV |
|---|---|---:|
| task1_1 书体识别 | 整体纹理、风格与笔画统计 | 72.09% |
| task1_2 同书体判断 | 跨图整体风格关系 | 83.77% |
| task2_1 字符身份识别 | 局部笔画、结构及全局整体 | 40.86% |
| task3_1 演化对应字符识别 | 整体与局部结构证据 | 61.62% |
| task3_2 多图书体判断 | 每张图的整体特征和跨图排列关系 | 77.63% |
| 五任务 Macro / Micro | 统一泛化能力 | 67.19% / 59.34% |

训练身份与 DEV 身份不相交；不触碰 sealed_test。上一次“task2_1 +3pp”属于专项筛选门槛，不再是整篇论文唯一成功条件。报告每任务、宏/微、书体切片与总体计算成本。不能宣称该设定完整覆盖 GEVO 原论文全部 11 项任务。

**主假设**：不是单一局部笔画识别能力，而是**任务所需的视觉证据粒度不同**。统一图像输入 + 同质 LoRA 未必能在每个任务中有效保留全局风格、微细结构与多图关系。提出可测试的“任务条件证据选择”而非先假定模型有严重任务冲突。

## B. 已核实论文与代码，逐项取舍

### B1. DiG (CVPR 2026)

- 论文：https://openaccess.thecvf.com/content/CVPR2026/html/Tao_DiG_Differential_Grounding_for_Enhancing_Fine-Grained_Perception_in_Multimodal_Large_CVPR_2026_paper.html
- 官方代码：https://github.com/gulizhoutao/DiG
- 关键源码：https://github.com/gulizhoutao/DiG/blob/main/dig-dataset-gen/custom_data.py ，https://github.com/gulizhoutao/DiG/blob/main/EasyR1/examples/reward_function/find_diff.py
- 论文：通过检测并定位近似图像之间的多处差异进行感知训练；3D 合成图生成可控差异；课程训练由单差异到多差异；提供 GRPO + 区域匹配奖励。
- 已查看：`custom_data.py` 构造两图提示和差异目标 boxes；`find_diff.py` 计算 Hungarian matching、F1 和 mIoU 的奖励。官方使用基于 EasyR1 的 Qwen3-VL GRPO；**不适合照搬到 4B GEVO 的 800 步多任务 LoRA**。
- **迁移**：保留“成对输入 + 明确局部变化位置”代理任务，改为对 TRAIN 古文字图像施加局部笔画删除/添加，自动产生变化框，采用 SFT 生成坐标，不执行 GRPO。不需要 GEVO 提供部件框。必须承认局部编辑是合成而非古文字专家结构标注。
- 源码适配：`gevo_evidence/differential.py`。

### B2. D-MoLE (ICML 2025)

- 论文：https://proceedings.mlr.press/v267/ge25d.html
- 官方代码：https://github.com/gcd19/D-MoLE （MIT）
- 核心源码：https://github.com/gcd19/D-MoLE/blob/master/internvl/dmole/model.py
- 已查看：`MoELoraModel._create_and_replace` 根据架构决定具体线性层和 experts；`set_expert_masks` 利用任务 ID 激活专家；其他训练脚本依赖 InternVL2 和持续学习流程。
- **迁移**：保留共享低秩更新、任务条件专家、按具体层部署；不照搬架构搜索、InternVL、持续课程，因为 GEVO 是五任务**联合训练**。
- 源码适配：`gevo_evidence/routing.py`。

### B3. HotMoE (AAAI 2026)

- 论文：https://ojs.aaai.org/index.php/AAAI/article/view/40383
- 源码：https://github.com/Starlight039/HotMoE （论文 PDF 提供）
- 核心源码：https://github.com/Starlight039/HotMoE/blob/master/hotmoe/model.py
- 已查看：`AttRouter` 实现专家—专家和 token—专家路由；`Hybrid_router` 结合两种路由；包含基于隐状态相似度的额外路由损失。
- **迁移**：保留任务相关路由与共享/专门化能力的思想；优先使用轻量任务 ID + 视觉复杂度线索，不引入相似度辅助损失。原因：先前 GEVO 辅助分数约束多次伤害性能，且 4B / 24GB 条件下全层 token 路由昂贵。
- 源码适配：同上，属于**概念重写**而不是复制 HotMoE 源码。仓库中未在顶级文件列表看到明确 LICENSE，正式复用原代码需再确认许可；因此本原型没有复制 HotMoE 原代码。

### B4. Token-Efficient VLM / TEVA (ICCV 2025)

- 论文：https://openaccess.thecvf.com/content/ICCV2025/html/Jiang_Token-Efficient_VLM_High-Resolution_Image_Understanding_via_Dynamic_Region_Proposal_ICCV_2025_paper.html
- 论文要点：动态区域提议、区域采样和固定 token 预算下的全局/局部权衡。
- 作者研究主页：https://jiangyitong.github.io/ 在该论文下将代码标为 **Code (coming soon)**。截至本次核验，**未找到可确认的官方 TEVA 源码**，不能声称已经移植其代码。
- **迁移**：自行实现启发式高细节区域提议，并把整体图和区域细节合并成固定尺寸的单个 RGB 图像（只对 task2_1 和 task3_1 使用）；不修改原生视觉 token/3D RoPE。保持固定输入画布和图像数量；但 Qwen 视觉 token 数仍要在服务器上实测匹配。
- 源码适配：`gevo_evidence/visual.py`，是受到 TEVA 启发的自行实现，不是官方 TEVA 复现。

### B5. Qwen3.5 源码落点

- 主仓库：https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py
- `Qwen3_5Model.visual`、`Qwen3_5Model.language_model` 分开；`get_image_features` 用 `image_grid_thw` 决定 merge 后特征数。
- 生成的视觉特征通过 `get_placeholder_mask` 与 input image token 计数核对，然后 `masked_scatter` 注入 `inputs_embeds`（官方源码 1600 行附近）。因此**严禁直接追加图像特征却不更新 image token 占位符和 3D 位置编码**。
- decoder 全注意力层是 `layer.self_attn.{q_proj,k_proj,v_proj,o_proj}`；Gated DeltaNet 层用 `layer.linear_attn.in_proj_qkv` 等结构，没有相同的 Q/V 路径。当前原型**仅针对** 8 个已知全注意力层 `3,7,11,15,19,23,27,31` 的 Q/V，减少修改面。
- 代码保留原 `Qwen3_5ForConditionalGeneration` 的图片处理和语言生成路径；并且**不**依赖 KV/注意力图诊断来训练路由。

## C. 算法主干及可运行原型

### C1. Task-aware input visual evidence（视觉输入）

`visual.build_evidence_canvas(image, task, size=(448,448))`

- 对 task1_1、task1_2、task3_2：单图整体缩放、保留全图；多图任务按原顺序逐张处理，不额外添加图像。
- 对 task2_1、task3_1：单张固定 canvas 左侧保留完整古文字，右侧突出一个局部高笔画边缘密度区域；两侧拼接成同一图像。ROI 来自**输入图像**，不用身份标签、不用人工框。
- 统一保持一图对应一图，不改 prompt 中图像数；不修改 Qwen 的视觉位置编码和 placeholder mask。
- 限制：当前区域选择是启发式而不是 TEVA 的学习式区域提议；若画布中全图被缩小导致书体任务退化，绝不能称为证据增强成功。

### C2. Local difference grounding proxy（差异感知）

`differential.make_synthetic_difference(image, seed)` 返回原图、局部编辑图和从像素真实差异提取的标准化 bbox；`difference_prompt` 产生只输出坐标的辅助指令。

只对 TRAIN 图像在线合成；不使用 DEV 图像作训练。比 DiG 原方法更轻量，但是监督信号仅由人工合成笔画改变构成：没有自然跨身份对齐和真实古文字部件框，不应在论文里宣称学到了专家可解释的古文字差异定位。

把辅助样本加入多任务 SFT 时，它是一个**辅助训练任务**而不是把 task1_2 改标签。对辅助比例做一次预先固定的安排（例如 10% 前向预算），不是事后逐次调大并跨版本比较。必要的 ablation 是 remove-difference-proxy。

### C3. Shared + task-conditioned LoRA experts（证据使用）

`routing.TaskRouter`：五任务及辅助代理任务的已知 ID + 图像复杂度三元 cue → 专家概率，三个专门方向：global、local、relational。默认有一个 shared LoRA 不经路由始终参与。

`routing.TaskRoutedLoRALinear`：保留冻结原始线性层，添加 shared LoRA 与三个同 rank 专家；专家 B 初始为零，确保**插入后初始输出完全等于底座输出**；routing 对最后一维做可导 softmax。

`install_routed_lora(model)`：仅在实际 `block_type == 'full_attention'` 的层安装，不触碰 Gated DeltaNet 原始状态更新；对 `self_attn.q_proj/v_proj` 包装。必要时另一套普通 LoRA 可作用于未被包装的层，但不能重复包装 PEFT 模块。模型应当从**同一原始 Qwen 底座**开始，而不是在 B1_comp LoRA 上加包装。

`set_routing_context(model,task_ids,visual_cues)`：在每次 forward 前设置，不在 forward 中读取 DEV 标签。在梯度检查点开启时必须维持 context 直到 backward 结束；beam search 展开后 task_ids 需要重复扩展。**该上下文注入方式已通过 CPU 小模块验证，尚未在用户的 Qwen 训练脚本上做整模型实测**。

### C4. Unified supervised training（五任务统一训练）

保持模型通过原本 `lm_head` 输出所有五任务答案，仅使用普通 autoregressive SFT。训练适配和 prompt 要完整覆盖五任务，不能因为主要增强 T2.1，就只优化 2.1。

完整变体的示意总目标：

`L = L_5task_SFT + lambda_diff * L_synthetic_bbox_SFT`。

其中差异代理不依赖 GT 部件框；不增加旧 GVCA / CSIMP / VISUAL_ID 等分数损失。辅助任务有可能造成干扰，必须用消融验证。

**当前原型不是“论文已经完成的全部算法”**：仍需与用户现有 `train_sft.py`、`lora_qwen35.py`、`eval_full_dev.py` 对接。缺少私有脚本时不能假装已完成真机适配。

## D. 为什么这三种技术应当协同，而不是堆叠

一个共同信息流：

1. 输入证据决策：任务需求决定是否以固定像素预算突出局部细节。
2. 能力学习：图像局部变化代理任务使视觉语言路径具备定位细小差异的训练信号。
3. 使用证据：任务条件路由使同一生成器优先处理整体、局部或多图关系。

可写成：任务 `t` → 取图变换 `A_t(x)` → Qwen 图像 token → attention/DeltaNet → `W + LoRA_shared + sum_k p_k(t,x) LoRA_k` → 原有 lm_head。设计可通过所有模块各自消融否定，并非预设有效。

## E. 公平实验及绝对停止条件

B1_comp 的 800 步 × 12 forward/step 为约 9,600 样本处理位置，不能误写成 6,400 总 forward。记录每种变体总处理图像数、总视觉 token、实际 GPU-hour、优化更新数。

**关键约束**：DiG 代理是两张图，可能使视觉 token 翻倍；固定 canvas 不保证视觉 token 一定不变；路由专家增加矩阵乘法。应以实际训练图像 token 与 GPU 时间报告成本，而非单纯“同 800 步”就声称 compute-matched。

建议先落实**一套完整可运行实现**后，再一次性以同一冻结 full DEV 评估；不以单次 100/200 样本的 task2_1 STOP 代替论文评价。

最低限度主表比较：
- B0 / B1_strong / B1_comp（已有）
- 原始五任务 SFT + 等像素画布（仅 visual）
- 原始五任务 SFT + task-routed LoRA（仅 route）
- 原始五任务 SFT + 合成差异代理（仅 diff）
- 完整视觉证据模型（visual + route + diff）

优先把完整模型跑通并评估全 DEV。只有出现改善趋势后才按相同预算完成必要消融与 seeds；若完整模型五任务 Macro/Micro 同时无改善或明显变差，应讨论整个设计而非继续补 loss。合理的研究目标是 Macro/Micro 稳定优于 B1_comp，难任务尽可能提升且无灾难性退化。原来的 task2_1 +3 pp 仍可作为难任务**次级里程碑**，不再是唯一下线规则。

更高水平论文必须与最相关的 2025–2026 年视觉感知、PEFT、多任务方法公平比较，并说明 GEVO 协议、外部侧信息、计算与参数量。合成差异训练的外推需明确展示其对真实古文字识别的贡献。

## F. 私有代码接入清单（交由 DSH 执行，不转交研究决策）

1. 在冻结 `train_sft.py` 的图像读取层，在调用原 processor **之前**调用 `build_evidence_canvas`，只改变图像数据，不更换图像数或顺序。图像在训练和评测上用一致的变换。
2. 在数据 collator 为训练样本附加 `task_ids` 和 `visual_cues`，**不送入 Qwen forward 的未知 kwargs**；将二者通过 `set_routing_context` 送入 LoRA 包装模块。
3. 在 `lora_qwen35.py` 加上 `install_routed_lora` 的集成分支；对于已经被 PEFT 包装的层不得再次包装。建议在现有 LoRA 构造流程**之前**选择路由层，其余层按原 PEFT 逻辑处理，避免混杂 adapter state_dict。
4. 从 TRAIN 图像在线生成 synthetic difference 对；在 prompt 中明确为独立 `diff_proxy` 训练任务。不用于 DEV 五任务准确率评估。
5. eval_full_dev.py 对五任务按训练时同一图像变换输出，设置路由 context，保持原有 greedy/accuracy 规则；保存按任务、按书体统计。
6. 启用 gradient checkpointing 或 beam generation 时，按上述规则延迟清除 context、扩展 batch 维，并保证 resume/checkpoint 存储全部 router parameters。
7. DSH 仅反馈模型接口冲突或真实实验结果；由主助手决定是否修改算法机制。不要自动把兼容问题变成大规模代码审计，也不要直接恢复已 STOP 的方法。

## G. 许可证与复现

DiG 官方仓库附带 LICENSE；D-MoLE 为 MIT；HotMoE 仓库未在本次核验时确认到根目录 LICENSE；TEVA 官方代码未找到。因此本包只使用公开文献的**概念**，不包含从这些项目粘贴的内部实现；引用正式论文及代码位置，公开复现时仍须保留上游引用与版权信息。具体兼容性以用户运行的 transformers/PEFT 版本及现有服务器代码为准。
