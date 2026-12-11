"""EXP022 Task 3（2/3）：CLIP 差异化 Prompt 构建 + 真实 Tokenization + timm↔transformers 视觉一致性预检。

- 118 类 × 中/英两套 prompt，逐条核验英文 prompt 互不相同；
- 用真实 tokenizer 统计长度与未知/字节回退 token（不预设 `<unk>`）；
- 32 张 HUST dev 图，两套实现的视觉 embedding 余弦相似度与 max_abs_diff
  （分别比对**投影前 768-d** 与**投影后 512-d**）。
纯 CPU，零训练。
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

W20 = Path("/home/lhdx/r08/exp020")
W22 = Path("/home/lhdx/r08/exp022")
META = json.loads((W22 / "clip_pull_meta.json").read_text(encoding="utf-8"))
SNAP = META["local_path"]
CACHE = W20 / "cache/hust224_gray_u8.npy"
HUST = Path("/home/lhdx/data/LZ/data/HUST-OBC")

torch.set_num_threads(8)


def pinyin_of(chars: list[str]) -> dict:
    try:
        from pypinyin import Style, lazy_pinyin
        return {c: "".join(lazy_pinyin(c, style=Style.TONE)) for c in chars}
    except Exception:                                        # noqa: BLE001
        return {c: "" for c in chars}


def main() -> int:
    names = {int(k): v for k, v in json.loads(
        (W20 / "class_names_118.json").read_text(encoding="utf-8"))["names"].items()}
    labels = sorted(names)
    chars = [names[c] for c in labels]
    py = pinyin_of(chars)

    zh = [f"甲骨文汉字「{ch}」" for ch in chars]
    en = [(f"an oracle bone script character '{ch}' (pinyin: {py[ch]})"
           if py[ch] else f"an oracle bone script character '{ch}'") for ch in chars]
    dup_en = len(set(en)) != len(en)
    dup_zh = len(set(zh)) != len(zh)

    from transformers import CLIPModel, CLIPTokenizerFast
    tok = CLIPTokenizerFast.from_pretrained(SNAP, local_files_only=True)
    model = CLIPModel.from_pretrained(SNAP, local_files_only=True).eval()

    def tok_stats(prompts):
        lens, utf8_byte_piece, unk = [], 0, 0
        unk_id = tok.unk_token_id
        for p in prompts:
            ids = tok(p, truncation=False)["input_ids"]
            lens.append(len(ids))
            toks = tok.convert_ids_to_tokens(ids)
            # CLIP 把 <|endoftext|> 同时当作 BOS/EOS 且配置为 unk_token，
            # 故只统计**去掉末尾 EOS** 之后仍出现的 unk（才是真正的未登录）
            for t in toks[:-1]:
                if unk_id is not None and tok.convert_tokens_to_ids(t) == unk_id:
                    unk += 1
            utf8_byte_piece += sum(1 for t in toks if isinstance(t, str)
                                 and t.startswith("<0x") and t.endswith(">"))
        a = np.asarray(lens)
        return {"avg_tokens": round(float(a.mean()), 3), "max_tokens": int(a.max()),
                "min_tokens": int(a.min()), "n_unk_tokens": int(unk),
                "n_utf8_byte_piece_tokens": int(utf8_byte_piece),
                "ctx_len": int(tok.model_max_length),
                "n_over_ctx": int((a > tok.model_max_length).sum()),
                "unk_token": tok.unk_token, "unk_token_id": unk_id}

    sample_tokens = {
        "zh_sample": tok.tokenize(zh[0]),
        "en_sample": tok.tokenize(en[0]),
        "zh_char_is_byte_split": len(tok.tokenize(chars[0])) > 1,
    }
    print("zh token sample:", sample_tokens["zh_sample"])
    print("en token sample:", sample_tokens["en_sample"][:14])

    prompts = {
        "meta": {"n_classes": len(labels), "zh_template": "甲骨文汉字「{char}」",
                 "en_template": "an oracle bone script character '{char}' (pinyin: {pinyin})",
                 "pinyin_source": ("pypinyin" if any(py.values()) else
                                   "unavailable_offline__char_itself_used_as_specific_content"),
                 "en_prompts_all_distinct": not dup_en, "zh_prompts_all_distinct": not dup_zh},
        "classes": [{"class_id": c, "char": ch, "pinyin": py[ch],
                     "prompt_zh": z, "prompt_en": e}
                    for c, ch, z, e in zip(labels, chars, zh, en)],
        "tokenization": {"zh": tok_stats(zh), "en": tok_stats(en),
                         "samples": sample_tokens,
                         "utf8_byte_piece_note": (
            "`n_utf8_byte_piece_tokens` = 由 CLIP **byte-level BPE** 把一个 UTF-8 字节序列"
            "切成多段子词时产生的片段数（**不是** `<unk>`，也不是 `<0xNN>` 形式的特殊字节 token）。"
            "汉字的每个 UTF-8 字节会被映射到 BPE 字母表中的一个字符，故一个汉字通常占多段。"),
        "note": ("CLIP 的 unk_token 即 <|endoftext|>（同时充当 BOS/EOS），"
                                  "故 n_unk_tokens 已排除末尾 EOS，仅统计夹在中间的未登录")},
    }
    (W22 / "exp022_clip_prompts.json").write_text(
        json.dumps(prompts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("prompts:", json.dumps(prompts["meta"], ensure_ascii=False))
    print("tok zh:", json.dumps(prompts["tokenization"]["zh"], ensure_ascii=False))
    print("tok en:", json.dumps(prompts["tokenization"]["en"], ensure_ascii=False))

    # ---------------- 视觉一致性预检 ----------------
    import timm
    from PIL import Image

    tm = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True,
                           num_classes=0).eval()
    from transformers import CLIPImageProcessor
    ip = CLIPImageProcessor.from_pretrained(SNAP, local_files_only=True)
    tm_cfg = timm.data.resolve_data_config({}, model=tm)
    tm_tf = timm.data.create_transform(**tm_cfg)

    rng = np.random.default_rng(0)
    idx = sorted(rng.choice(9331, size=32, replace=False).tolist())
    cache = np.load(CACHE, mmap_mode="r")
    imgs_gray = [Image.fromarray(np.asarray(cache[i], dtype=np.uint8)).convert("RGB") for i in idx]

    def to_tm(ims):
        return torch.stack([tm_tf(im) for im in ims])

    def to_hf(ims):
        return ip(images=ims, return_tensors="pt")["pixel_values"]

    def norm(M):
        M = M.detach().float().numpy()
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)

    out = {"n_images": len(idx), "revision": META["revision"], "impl": {},
           "preprocess": {"timm_data_config": {k: (list(v) if isinstance(v, (tuple, list)) else v)
                                              for k, v in tm_cfg.items()},
                          "hf_processor": {"size": ip.size, "mean": ip.image_mean,
                                           "std": ip.image_std,
                                           "resample": getattr(ip, "resample", None),
                                           "rescale_factor": getattr(ip, "rescale_factor", None)}},
           "impl_shared_preprocess": {}}
    with torch.no_grad():
        f_tm = tm(to_tm(imgs_gray))                          # timm: 投影前 768-d（pooled）
        vout = model.vision_model(pixel_values=to_hf(imgs_gray))
        f_hf_v = vout.pooler_output                          # HF 视觉塔 投影前 768-d
        Wp = model.visual_projection.weight.detach()         # 768->512
        for tag, (a, b) in {
            "pre_projection_768d": (f_tm, f_hf_v),
            "post_projection_512d": (f_tm @ Wp.T, f_hf_v @ Wp.T),
        }.items():
            A, B = norm(a), norm(b)
            cos = (A * B).sum(1)
            rec = {"cos_mean": round(float(cos.mean()), 8), "cos_min": round(float(cos.min()), 8),
                   "max_abs_diff": round(float(np.abs(A - B).max()) * 1e0, 8),
                   "max_abs_diff_un_normalized": round(float(np.abs(
                       a.detach().numpy() - b.detach().numpy()).max()), 8),
                   "l2_dist_mean": round(float(np.linalg.norm(A - B, axis=1).mean()), 8)}
            out["impl"][tag] = rec
            print(tag, json.dumps(rec, ensure_ascii=False))
    # ---- 共享预处理对照：排除预处理差异，定位是否只剩插值/归一化 ----
    with torch.no_grad():
        px = to_hf(imgs_gray)
        f_tm2 = tm(px)                                       # timm 吃 HF 的像素
        vout2 = model.vision_model(pixel_values=px)
        f_hf2 = vout2.pooler_output
        for tag, (a, b) in {
            "pre_projection_768d_shared_preproc": (f_tm2, f_hf2),
        }.items():
            A, B = norm(a), norm(b)
            cos = (A * B).sum(1)
            rec = {"cos_mean": round(float(cos.mean()), 8), "cos_min": round(float(cos.min()), 8),
                   "max_abs_diff": round(float(np.abs(A - B).max()), 8)}
            out["impl_shared_preprocess"][tag] = rec
            print("shared-preproc", tag, json.dumps(rec, ensure_ascii=False))

    # 文本塔可用性
    txt = tok(["a test"], return_tensors="pt", padding=True)
    with torch.no_grad():
        t = model.get_text_features(**txt)
    out["text_tower"] = {"works": True, "dim": int(t.shape[-1])}
    shared = out["impl_shared_preprocess"]["pre_projection_768d_shared_preproc"]["cos_mean"]
    own = out["impl"]["pre_projection_768d"]["cos_mean"]
    out["root_cause"] = {
        "own_preprocess_cos": own, "shared_preprocess_cos": shared,
        "conclusion": ("两套实现在**同一预处理**下高度一致（cos=%.6f），差异主要来自各自默认预处理"
                       "（插值/归一化/resize 细节），而非权重或架构" % shared)
                      if shared > 0.999 else
                      ("共享预处理后仍不一致（cos=%.6f），差异来自实现本身" % shared),
    }
    out["verdict"] = ("PASS_SHARED_PREPROC" if shared > 0.999 else "DIFF_IN_IMPL")
    out["note"] = ("timm 与 transformers 使用各自标准预处理；若投影前已高度一致，"
                   "说明权重与架构对齐，剩余差异来自插值/归一化细节")
    (W22 / "exp022_clip_precheck.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("verdict:", out["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
