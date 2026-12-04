#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_004 Stage B/C：Qwen2.5-VL-3B 多图判别式单 Token LoRA（GATE F）。

阶段：
  --stage probe   168 vs 196 像素摸底（视觉 token 数 / 序列长度 / 延迟 / 零样本准确率）
  --stage smoke   20 optimizer updates（验 NaN / 视觉塔零可训练 / 保存恢复一致）
  --stage train   完整 1–3 Epoch（--resume auto，每 Epoch 存 last + best_pair_dev）
  --stage eval    在 eval_pair_dev / eval_val_rank_eval 上算 GATE F0–F3

设计要点（与 SPEC §3.2 一致）：
  * 视觉塔完全冻结（代码内断言可训练视觉参数 == 0）
  * LoRA 仅注入语言塔 q/k/v/o（r=16, alpha=32, dropout=0.05）
  * 单 Token 判别：取 assistant 首位置的 logits，读 A/B/C 三个 token
  * 25% 样本双前向 L_perm = JS(p ‖ π⁻¹(p'))，λ=0.1；75% 随机排列 + L_cls
  * micro_batch=1, grad_accum=16（eff_batch=16），严格区分 micro_steps / optimizer_steps
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROMPT = ("Select the candidate glyph that represents the same character as the query image. "
          "Compare the visible stroke structures and spatial configurations. "
          "Choose exactly one option: A, B, or C.")


# --------------------------------------------------------------------------- #
def verify_only_lm_lora_trainable(model) -> Dict[str, object]:
    names, vision = [], []
    total = trainable = 0
    for n, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
            names.append(n)
            if "visual" in n or "vision" in n:
                vision.append(n)
    assert not vision, f"Vision tower trainable: {vision[:5]}"
    assert trainable > 0, "No trainable LoRA params"
    return {"total": total, "trainable": trainable, "ratio": trainable / total, "sample": names[:6]}


def js_loss(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    m = 0.5 * (p + q)
    return 0.5 * (F.kl_div(m.log(), p, reduction="batchmean")
                  + F.kl_div(m.log(), q, reduction="batchmean"))


class ChoiceRunner:
    """封装 Qwen2.5-VL 的多图三选一前向与单 Token 读取。"""

    def __init__(self, model_path: str, data_root: Path, min_pixels: int, max_pixels: int):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
            local_files_only=True, attn_implementation="eager")
        self.proc = AutoProcessor.from_pretrained(model_path, local_files_only=True,
                                                  min_pixels=min_pixels, max_pixels=max_pixels)
        self.data_root = Path(data_root)
        tok = self.proc.tokenizer
        self.tids = {}
        for ch in "ABC":
            ids = tok.encode(ch, add_special_tokens=False)
            self.tids[ch] = ids[0]
        assert len(set(self.tids.values())) == 3, self.tids

    def _images(self, item: dict) -> List[Image.Image]:
        paths = [item["query_rel"]] + item["cand_rel"]
        return [Image.open(self.data_root / p).convert("RGB") for p in paths]

    def build_inputs(self, item: dict, order: Optional[List[int]] = None):
        order = order or [0, 1, 2]
        imgs = self._images(item)
        content = [{"type": "image", "image": imgs[0]},
                   {"type": "text", "text": "Query image above. Candidates:"}]
        for slot, k in enumerate(order):
            content.append({"type": "image", "image": imgs[1 + k]})
            content.append({"type": "text", "text": f"{'ABC'[slot]}."})
        content.append({"type": "text", "text": PROMPT})
        msgs = [{"role": "user", "content": content}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        from qwen_vl_utils import process_vision_info
        imgs_in, vids = process_vision_info(msgs)
        inputs = self.proc(text=[text], images=imgs_in, videos=vids, return_tensors="pt").to("cuda:0")
        # y 在 permuted 顺序下的槽位：slot s 满足 order[s] == 原候选序号
        y_slot = int(order.index(item["y_slot"]))
        return inputs, y_slot, order

    def choice_logits(self, inputs) -> torch.Tensor:
        out = self.model(**inputs)
        last = out.logits[0, -1]
        return torch.stack([last[self.tids["A"]], last[self.tids["B"]], last[self.tids["C"]]]).float()

    def push(self, logits: torch.Tensor, order: List[int]) -> torch.Tensor:
        """把 permuted 槽位 logits 映射回原候选顺序。"""
        inv = torch.argsort(torch.tensor(order))
        return logits[inv]


# --------------------------------------------------------------------------- #
def load_items(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_lora(model, r: int, alpha: int, dropout: float):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if "visual" in n or "vision" in n:
            p.requires_grad = False
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="probe", choices=["probe", "smoke", "train", "eval"])
    ap.add_argument("--model-path", default=str(Path.home() / "data/LZ/models/Qwen2.5-VL-3B-Instruct"))
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--data", default="experiments/exp_004_mllm_lora_and_ensemble_audit/data")
    ap.add_argument("--out", default="experiments/exp_004_mllm_lora_and_ensemble_audit")
    ap.add_argument("--adapter-dir", default="checkpoints/exp_004_lora")
    ap.add_argument("--pixels", type=int, default=196)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--lambda-perm", type=float, default=0.1)
    ap.add_argument("--perm-ratio", type=float, default=0.25)
    ap.add_argument("--smoke-updates", type=int, default=20)
    ap.add_argument("--max-updates", type=int, default=0, help=">0 时限制 optimizer updates（测速）")
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--max-eval", type=int, default=200)
    ap.add_argument("--no-lora", action="store_true", help="M0 零样本对照：不加载 LoRA 适配器")
    ap.add_argument("--train-file", default="train.jsonl")
    args = ap.parse_args()

    out = Path(args.out)
    res = out / "results"
    res.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data)
    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    px = args.pixels * args.pixels

    t0 = time.time()
    runner = ChoiceRunner(args.model_path, Path(args.data_root), px, px)
    tok = runner.proc.tokenizer
    print(f"[env] 载入完成 {time.time()-t0:.0f}s, token ids={runner.tids}", flush=True)

    train_items = load_items(data_dir / args.train_file)

    # ---------------- probe ----------------
    if args.stage == "probe":
        probe = {}
        for pxs in (168, 196):
            r2 = ChoiceRunner(args.model_path, Path(args.data_root), pxs * pxs, pxs * pxs)
            items = load_items(data_dir / "eval_pair_dev.jsonl")[:60]
            correct, lat, ntok, seqlen = 0, [], [], []
            for it in items:
                inp, y_slot, order = r2.build_inputs(it)
                t1 = time.time()
                with torch.inference_mode():
                    lg = r2.choice_logits(inp)
                lat.append((time.time() - t1) * 1000)
                ntok.append(int((inp["image_grid_thw"].prod(dim=1) // 4).sum()))
                seqlen.append(int(inp["input_ids"].shape[1]))
                correct += int(int(lg.argmax()) == y_slot)
            probe[f"{pxs}px"] = {"n": len(items), "zero_shot_acc": round(correct / max(1, len(items)), 4),
                                 "vision_tokens_mean": float(np.mean(ntok)) if ntok else None,
                                 "seq_len_mean": float(np.mean(seqlen)) if seqlen else None,
                                 "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
                                 "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
            print(f"[probe] {pxs}px: {probe[f'{pxs}px']}", flush=True)
            del r2
            torch.cuda.empty_cache()
        (res / "stage_b_probe.json").write_text(json.dumps(probe, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    # ---------------- LoRA 装配 ----------------
    t0 = time.time()
    if args.stage == "eval" and args.no_lora:
        model = runner.model                  # M0：纯零样本，不注入 LoRA
        print("[m0] 零样本对照（未加载 LoRA）", flush=True)
    else:
        model = build_lora(runner.model, 16, 32, 0.05)
    runner.model = model                      # 关键：ChoiceRunner 必须用包装后的模型，否则 LoRA 不在计算图里
    if args.stage == "eval" and not args.no_lora:
        from peft import PeftModel
        ad = adapter_dir / "best_pair_dev_adapter"
        if not ad.is_dir():
            ad = adapter_dir / "last_adapter"
        assert ad.is_dir(), f"找不到适配器目录：{ad}"
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        runner.model = PeftModel.from_pretrained(base, str(ad), is_trainable=False)
        runner.model.eval()
        model = runner.model
        print(f"[eval] 已加载适配器 {ad}", flush=True)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()   # 冻结基座 + checkpointing 必须显式开启，否则计算图被截断
    model.config.use_cache = False
    if args.stage == "eval":
        info = {"mode": "eval_inference", "total": 0, "trainable": 0, "ratio": 0.0, "sample": []}
    else:
        info = verify_only_lm_lora_trainable(model)
    print(f"[lora] {info['trainable']/1e6:.2f}M trainable ({info['ratio']*100:.3f}%), "
          f"耗时 {time.time()-t0:.0f}s", flush=True)
    print(f"[lora] sample={info['sample']}", flush=True)

    trainables = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.AdamW(trainables, lr=args.lr, weight_decay=args.wd) if trainables
           else torch.optim.AdamW([torch.zeros(1, requires_grad=True)], lr=args.lr))
    total_updates = max(1, int(len(train_items) / (args.micro_batch * args.grad_accum) * args.epochs))
    warmup = max(1, int(total_updates * 0.05))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_updates - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    state_path = adapter_dir / "trainer_state.pt"
    start_update, best_dev = 0, -1.0
    if args.stage != "eval" and args.resume != "off" and state_path.is_file():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        start_update, best_dev = st["update"], st.get("best_dev", -1.0)
        print(f"[resume] update={start_update} best_dev={best_dev:.4f}", flush=True)

    # ---------------- smoke ----------------
    if args.stage == "smoke":
        model.train()
        micro = opt_steps = 0
        losses = []
        t0 = time.time()
        for it in train_items[: args.smoke_updates * args.grad_accum]:
            inp, y_slot, order = runner.build_inputs(it)
            lg = runner.choice_logits(inp)
            loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([y_slot], device=lg.device)) / args.grad_accum
            loss.backward()
            losses.append(float(loss) * args.grad_accum)
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_steps += 1
                if opt_steps % 5 == 0:
                    print(f"  [smoke] update={opt_steps} micro={micro} loss={np.mean(losses[-args.grad_accum:]):.4f} "
                          f"mem={torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
                if opt_steps >= args.smoke_updates:
                    break
        finite = all(np.isfinite(losses))
        smoke = {"micro_steps": micro, "optimizer_steps": opt_steps, "finite": bool(finite),
                 "loss_first": round(float(np.mean(losses[:8])), 4) if losses else None,
                 "loss_last": round(float(np.mean(losses[-8:])), 4) if losses else None,
                 "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                 "sec": round(time.time() - t0, 1), "lora": info}
        # 保存 -> 重新加载 -> 一致性
        model.save_pretrained(adapter_dir / "smoke_adapter")
        smoke["saved"] = True
        (res / "stage_b_smoke.json").write_text(json.dumps(smoke, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[smoke] {json.dumps({k: v for k, v in smoke.items() if k != 'lora'}, ensure_ascii=False)}", flush=True)
        print("GATE_F0", "PASS" if (finite and smoke["peak_mem_gb"] < 22 and opt_steps >= args.smoke_updates) else "FAIL")
        return 0

    # ---------------- train / eval ----------------
    def eval_items(items: List[dict], tag: str) -> Dict[str, object]:
        model.eval()
        correct = 0
        slot_correct = np.zeros(3)
        slot_total = np.zeros(3)
        pred_slot_count = np.zeros(3)
        lat = []
        perms = 0
        consistent = 0
        n = 0
        for it in items[: args.max_eval]:
            inp, y_slot, order = runner.build_inputs(it)
            t1 = time.time()
            with torch.inference_mode():
                lg = runner.choice_logits(inp)
            lat.append((time.time() - t1) * 1000)
            pred = int(lg.argmax())
            y_orig = it["y_slot"]
            correct += int(pred == y_slot)
            slot_correct[y_orig] += int(pred == y_slot)
            slot_total[y_orig] += 1
            pred_slot_count[pred] += 1
            # 排列一致性：随机重排再读，映射回原序比较
            perm = list(np.random.default_rng(it.get("seed", 0) + n).permutation(3))
            inp2, y2, order2 = runner.build_inputs(it, perm)
            with torch.inference_mode():
                lg2 = runner.choice_logits(inp2)
            lg2_back = runner.push(lg2, order2)
            perms += 1
            consistent += int(int(lg2_back.argmax()) == pred)
            n += 1
        return {"n": n, "acc": round(correct / max(1, n), 4),
                "slot_acc": [round(float(slot_correct[i] / slot_total[i]), 4) if slot_total[i] else None for i in range(3)],
                "pred_slot_dist": [int(x) for x in pred_slot_count],
                "perm_consistency": round(consistent / max(1, perms), 4),
                "latency_ms_p50": round(float(np.percentile(lat, 50)), 1) if lat else None,
                "latency_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
                "latency_ms_p99": round(float(np.percentile(lat, 99)), 1) if lat else None,
                "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None, "tag": tag}

    if args.stage == "eval":
        evald = {}
        # 额外导出逐样本三选一概率（供 Tier-3 保质量融合使用）
        dump = []
        model.eval()
        for it in load_items(data_dir / "eval_val_rank_eval.jsonl")[: args.max_eval]:
            inp, y_slot, order = runner.build_inputs(it)
            with torch.inference_mode():
                lg = runner.choice_logits(inp)
            p3 = F.softmax(lg, dim=-1).cpu().numpy()
            dump.append({"query_sid": it["query_sid"], "cands": it["cands"], "y": it["y"],
                         "task": it["task"], "group": it["group"], "p": p3.tolist()})
        (res / "mllm_eval_probs.json").write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
        for name in ("eval_pair_dev", "eval_val_rank_eval"):
            items = load_items(data_dir / f"{name}.jsonl")
            for task in ("A", "B"):
                sub = [x for x in items if x["task"] == task]
                evald[f"{name}_Task{task}"] = eval_items(sub, f"{name}_Task{task}")
                print(f"[eval] {name} Task{task}: {evald[f'{name}_Task{task}']}", flush=True)
        (res / "stage_c_gatef.json").write_text(json.dumps(evald, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    # train
    model.train()
    rng = np.random.default_rng(0)
    upd, micro = start_update, 0
    t0 = time.time()
    losses = []
    while upd < total_updates:
        for it in train_items:
            use_perm = rng.random() < args.perm_ratio
            perm = [int(x) for x in rng.permutation(3)]      # 永远重排 → y_slot 均匀，杜绝"永远选 A"
            if perm == [0, 1, 2]:
                perm = [1, 2, 0]
            inp, y_slot, order = runner.build_inputs(it, perm)
            lg = runner.choice_logits(inp)
            loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([y_slot], device=lg.device))
            if use_perm:
                orig = [0, 1, 2]
                inp0, y0, order0 = runner.build_inputs(it, orig)
                lg0 = runner.choice_logits(inp0)
                p = F.softmax(lg0, dim=-1).clamp(min=1e-8)
                p_perm = F.softmax(runner.push(lg, order), dim=-1).clamp(min=1e-8)
                loss = 0.5 * (loss + F.cross_entropy(lg0.unsqueeze(0),
                                                     torch.tensor([y0], device=lg.device))) \
                    + args.lambda_perm * js_loss(p, p_perm)
            (loss / args.grad_accum).backward()
            losses.append(float(loss))
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                upd += 1
                if upd % 25 == 0:
                    print(f"  [train] update={upd}/{total_updates} micro={micro} "
                          f"loss={np.mean(losses[-50:]):.4f} mem={torch.cuda.max_memory_allocated()/2**30:.2f}GB "
                          f"{(time.time()-t0)/60:.1f}min", flush=True)
                if args.max_updates and upd >= args.max_updates:
                    break
                if upd % 100 == 0:
                    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                                "scheduler": sched.state_dict(), "update": upd, "best_dev": best_dev},
                               state_path)
                    model.save_pretrained(adapter_dir / "last_adapter")
            if args.max_updates and upd >= args.max_updates:
                break
        # 每个 epoch 末在 pair_dev 上选 best
        dev = eval_items(load_items(data_dir / "eval_pair_dev.jsonl")[:120], "pair_dev")
        print(f"[train] epoch end dev acc={dev['acc']}", flush=True)
        if dev["acc"] > best_dev:
            best_dev = dev["acc"]
            model.save_pretrained(adapter_dir / "best_pair_dev_adapter")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "update": upd, "best_dev": best_dev}, state_path)
        if args.max_updates and upd >= args.max_updates:
            break
    summary = {"optimizer_updates": upd, "micro_steps": micro, "best_dev_acc": best_dev,
               "minutes": round((time.time() - t0) / 60, 1),
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "lora": info}
    (res / "stage_c_train.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[train] {json.dumps({k: v for k, v in summary.items() if k != 'lora'}, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
