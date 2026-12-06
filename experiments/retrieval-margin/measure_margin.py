"""Retrieval margins of FG-CLIP 2 on validation set Z (4,000 train prompts against their 4,000 images); GPU.

Runs the retrieval stage of src/submission/model.py (FG-CLIP 2 base, 576 patches, long text path, lowercased
prompts, bf16, cosine similarity) and saves, per prompt, the top-10 candidates with their similarities, so that the
margin (best minus second similarity) can be related to the reranking gain in analyze_margin.py. Also saves the
similarity of the candidates of run 20261121_230749 (the saved top-10 that the saved MiniCPM-V scores belong to).

usage (repository root, data/ pointing at the train data; downloads FG-CLIP 2 base, about 1.5 GB, no bundle needed):
  .venv/bin/python tmp/20261122_020649_margin-z/measure_margin.py [out.npz]
"""
import importlib.util, json, math, os, sys

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import normalize
from huggingface_hub import snapshot_download
from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer

OUT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/margin_z.npz"
REF = "experiments/20261121_230749_fgclip2-base-zeroshot/z4000/top100.npz"
REF_KEY = "fgclip2-base p576 long"

spec = importlib.util.spec_from_file_location("model", "src/submission/model.py")
mp = importlib.util.module_from_spec(spec); sys.modules["model"] = mp; spec.loader.exec_module(mp)  # constants, buffer fix

rows = [json.loads(l) for l in open("data/prompts.jsonl", encoding="utf-8")]
ids = [r["id"] for r in rows]
assert ids == sorted(ids) and len(ids) == 4000, "prompts.jsonl must be the 4,000 train prompts in id order"
paths = [os.path.abspath(f"data/images/{i}.png") for i in ids]

# the revision of src/submission/build.py; the weights are cast to bf16 on loading, as in the bundle
fg_dir = snapshot_download("qihoo360/fg-clip2-base", revision="430fbc8a912c86fd4de601381b6245a0edab22f0",
                           ignore_patterns=["*.png", "*.jpg", "*.gif"])
dev = torch.device("cuda")
fg = AutoModelForCausalLM.from_pretrained(fg_dir, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)
mp._fix_fgclip_buffers(fg)
fg = fg.to(dev).eval()
tok = AutoTokenizer.from_pretrained(fg_dir, trust_remote_code=True, local_files_only=True)
proc = AutoImageProcessor.from_pretrained(fg_dir, trust_remote_code=True, local_files_only=True)


class Images(torch.utils.data.Dataset):
    def __len__(self):
        return -(-len(paths) // 16)

    def __getitem__(self, b):
        ims = []
        for p in paths[b * 16:(b + 1) * 16]:
            with Image.open(p) as im:
                ims.append(im.convert("RGB"))
        f = proc(images=ims, max_num_patches=mp.FG_PATCHES, return_tensors="pt")
        return {k: f[k] for k in ("pixel_values", "pixel_attention_mask", "spatial_shapes")}


with torch.inference_mode():
    img = []
    loader = torch.utils.data.DataLoader(Images(), batch_size=None, num_workers=4, multiprocessing_context="fork")
    for b, x in enumerate(loader):
        x = {k: v.to(dev) for k, v in x.items()}
        img.append(fg.get_image_features(pixel_values=x["pixel_values"].to(torch.bfloat16),
                                         pixel_attention_mask=x["pixel_attention_mask"],
                                         spatial_shapes=x["spatial_shapes"]).float())
        if b % 50 == 0:
            print(f"images {min((b + 1) * 16, len(paths))}/{len(paths)}", flush=True)
    img = normalize(torch.cat(img), dim=-1)
    txt = []
    for s in range(0, len(rows), 128):
        t = tok([r["prompts"].lower() for r in rows[s:s + 128]], padding="max_length", max_length=mp.FG_TEXT_TOKENS,
                truncation=True, return_tensors="pt").to(dev)
        txt.append(normalize(fg.get_text_features(**t, walk_type=mp.FG_WALK).float(), dim=-1))
    txt = torch.cat(txt)
    sims = txt @ img.T
    top = sims.topk(10, dim=1)
    ref_idx = np.load(REF)[REF_KEY][:, :10].astype(np.int64)
    ref_sim = sims.gather(1, torch.from_numpy(ref_idx).to(dev))

own_idx, own_val = top.indices.cpu().numpy(), top.values.cpu().numpy()
np.savez(OUT, own_idx=own_idx, own_val=own_val, ref_idx=ref_idx, ref_sim=ref_sim.cpu().numpy())

gold = np.arange(len(ids))
r1 = lambda idx: float((idx[:, 0] == gold).mean())
same_set = float(np.mean([set(a) == set(b) for a, b in zip(own_idx, ref_idx)]))
same_order = float((own_idx == ref_idx).all(axis=1).mean())
margin = own_val[:, 0] - own_val[:, 1]
print(f"saved {OUT}")
print(f"R@1 this run {r1(own_idx):.3f}, saved run {r1(ref_idx):.3f}; top-10 same set {same_set:.3f}, same order {same_order:.3f} "
      "(bf16 on another GPU can swap close candidates)")
print("margin (best - second cosine) quantiles 10/25/50/75/90%:", np.round(np.quantile(margin, [.1, .25, .5, .75, .9]), 4))
