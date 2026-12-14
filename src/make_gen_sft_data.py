"""Generate long video descriptions using Qwen3.5-9B Base across 4x SGLang servers,
compile self-contained `genplan 2` programs on CPU in parallel, and align:
    (Frame 0 <image> + Long Detailed Video Description) -> Executable Generative Code (`genplan 2` & `plan 2`)

Persists all outputs to `./data/agent_data/gen_sft/` and
`./data/agent_data/gen_sft/`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import glob
import json
from multiprocessing import Pool
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple
import urllib.request

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import genplan as GP  # noqa: E402
import proglat_rl_plugin as P  # noqa: E402

GENPLAN_SYS_PROMPT = (
    "You are a video generation code synthesizer. Given the initial video frame (Frame 0) and a detailed "
    "chronological description of how the scene, objects, camera, and lighting evolve, write a self-contained "
    "`genplan 2` program that generates all subsequent frames starting solely from Frame 0.\n"
    "Syntax:\n"
    "  genplan 2\n"
    "  size <W> <H>\n"
    "  frames <N>\n"
    "  stride <S>\n"
    "  op 0 keyframe\n"
    "  op <t> r=<ref_frame> m=<y0,x0,y1,x1,dy,dx;...> d=<y0,x0,y1,x1,dv;...>\n"
    "where `m` specifies 16x16 macroblock bounding boxes [y0:y1, x0:x1] and their pixel motion displacement (dy, dx), "
    "and `d` specifies regional luma offset adjustments."
)

PLAN_GEN_SYS_PROMPT = (
    "You write video generation and synthesis programs for a video interpreter from an initial frame (Frame 0) "
    "and a detailed text description of the video's motion and temporal progression. The program has one op per frame: "
    "source reference (k or r), global affine warp a, motion field m, blur s, luma gain/bias g, luma offset d, "
    "and macroblock refresh count."
)


def _wait_for_sglang_ports(ports: List[int], timeout: float = 120.0) -> List[str]:
    t0 = time.time()
    ready_urls: List[str] = []
    while time.time() - t0 < timeout:
        ready_urls = []
        for p in ports:
            url = f"http://127.0.0.1:{p}"
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    if r.status == 200:
                        ready_urls.append(url)
            except Exception:
                pass
        if len(ready_urls) == len(ports):
            break
        time.sleep(2.0)
    print(f"[SGLang] Ready endpoints ({len(ready_urls)}/{len(ports)}): {ready_urls}", flush=True)
    return ready_urls


def _compile_one_clip_genplan(cdir: str) -> Tuple[str, str, int, int, int]:
    cv2.setNumThreads(1)
    jpgs = sorted(os.path.join(cdir, fn) for fn in os.listdir(cdir) if fn.endswith(".jpg"))
    frames = [P._load_single_i420(p) for p in jpgs]
    h, w = frames[0][0].shape
    n = len(frames)
    gp_text = GP.compile_genplan(frames)
    return cdir, gp_text.strip(), w, h, n


def _select_unique_clips(jsonl_path: str, max_clips: int, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows = [json.loads(line) for line in open(jsonl_path) if line.strip()]
    by_clip: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        imgs = r.get("images", [])
        if not imgs:
            continue
        p0 = imgs[0]["path"] if isinstance(imgs[0], dict) else str(imgs[0])
        if not os.path.exists(p0):
            continue
        cdir = os.path.dirname(p0)
        by_clip.setdefault(cdir, []).append(r)

    clip_dirs = sorted(by_clip.keys())
    rng.shuffle(clip_dirs)
    selected = []
    for cdir in clip_dirs[:max_clips]:
        cands = by_clip[cdir]
        # Prefer mid-to-high quality plan row
        chosen = cands[len(cands) // 2]
        imgs = [img["path"] if isinstance(img, dict) else str(img) for img in chosen["images"]]
        asst = [m["content"] for m in chosen["messages"] if m["role"] == "assistant"][-1]
        selected.append({
            "clip_dir": cdir,
            "first_img": os.path.join(cdir, "0000.jpg"),
            "sample_imgs": imgs[:8],
            "plan_code": asst.strip(),
        })
    return selected


def main():
    out_dir = "./data/agent_data/gen_sft"
    cfs_dir = "./data/agent_data/gen_sft"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cfs_dir, exist_ok=True)

    # 1. Select 2,000 real + 400 rendered train clips, and 120 real + 30 rendered val clips
    train_real = _select_unique_clips("./data/agent_data/sft/stage3_real_plan_train.jsonl", 2000, seed=42)
    train_rend = _select_unique_clips("./data/agent_data/sft/stage2_rendered_plan_train.jsonl", 400, seed=43)
    val_real = _select_unique_clips("./data/agent_data/sft/stage3_real_plan_val.jsonl", 120, seed=44)
    val_rend = _select_unique_clips("./data/agent_data/sft/stage2_rendered_plan_val.jsonl", 28, seed=45)

    train_clips = train_real + train_rend
    val_clips = val_real + val_rend
    all_clips = train_clips + val_clips
    print(f"Selected {len(train_clips)} train clips + {len(val_clips)} val clips = {len(all_clips)} total clips", flush=True)

    # 2. Wait for all 4 SGLang Base servers on GPUs 0,1,2,3
    urls = _wait_for_sglang_ports([31090, 31091, 31092, 31093], timeout=120.0)
    if not urls:
        raise RuntimeError("No SGLang servers available!")

    # 3. Concurrently compile genplan 2 on 48 CPU workers while captioning on 4 GPUs!
    t0 = time.time()
    print(f"[CPU Pool] Compiling genplan 2 for {len(all_clips)} clips across 48 CPU workers...", flush=True)
    clip_dirs = [c["clip_dir"] for c in all_clips]
    with Pool(processes=48) as pool:
        gp_async = pool.map_async(_compile_one_clip_genplan, clip_dirs, chunksize=8)

        print(f"[4x GPU SGLang] Generating long descriptions for {len(all_clips)} clips...", flush=True)

        def _caption_worker(idx_item: Tuple[int, Dict[str, Any]]) -> Tuple[str, str]:
            idx, item = idx_item
            url = urls[idx % len(urls)]
            imgs = item["sample_imgs"]
            prompt = (
                "<image>" * len(imgs) + "\n"
                "Provide a detailed, chronological video description (80-120 words) of this clip for video generation. "
                "Explicitly describe: (1) the initial scene layout, subjects, and background in the first frame; "
                "(2) the exact direction, speed, and spatial regions (top/bottom/left/right/center) of object and human movements across the clip; "
                "(3) any camera pan, zoom, or lighting transitions from start to end."
            )
            oai_msgs = P._messages_to_oai([{"role": "user", "content": prompt}], imgs)
            desc, _ = P._call_sglang_http(url, oai_msgs, temp=0.2, top_p=0.9, max_tokens=200, seed=42)
            return item["clip_dir"], desc.strip()

        captions: Dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=16 * len(urls)) as ex:
            for done_i, (cdir, desc) in enumerate(ex.map(_caption_worker, enumerate(all_clips)), 1):
                captions[cdir] = desc
                if done_i % 250 == 0 or done_i == len(all_clips):
                    dt = time.time() - t0
                    print(f"  Captioned {done_i}/{len(all_clips)} clips in {dt:.1f}s ({done_i/dt:.2f} clips/s)", flush=True)

        with open(os.path.join(out_dir, "captions_qwen35_base.json"), "w") as f:
            json.dump(captions, f, indent=2, ensure_ascii=False)

        gp_results = gp_async.get()

    gp_map: Dict[str, Tuple[str, int, int, int]] = {}
    for cdir, gp_text, w, h, n in gp_results:
        gp_map[cdir] = (gp_text, w, h, n)

    print(f"Finished both 4-GPU captioning & 48-CPU genplan compilation in {time.time() - t0:.1f}s!", flush=True)

    # 4. Build aligned SFT rows: (Frame 0 + Long Description) -> (genplan 2 AND plan 2)
    def _build_rows(clips: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows_out: List[Dict[str, Any]] = []
        for item in clips:
            cdir = item["clip_dir"]
            desc = captions.get(cdir, "")
            gp_text, w, h, n = gp_map[cdir]
            first_img = item["first_img"]
            plan_code = item["plan_code"]

            # Sample A: Self-contained Frame-0 blind generative code (`genplan 2`)
            rows_out.append({
                "task_type": "genplan",
                "clip_dir": cdir,
                "images": [first_img],
                "messages": [
                    {"role": "system", "content": GENPLAN_SYS_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"<image>\n"
                            f"Initial frame (Frame 0) of a {n}-frame {w}x{h} video clip ({n/8.0:.1f}s at 8fps).\n"
                            f"Video description: {desc}\n"
                            f"Write a self-contained `genplan 2` program that generates all {n} frames from Frame 0."
                        ),
                    },
                    {"role": "assistant", "content": gp_text},
                ],
            })

            # Sample B: First-frame + Long Description -> `plan 2` control program
            rows_out.append({
                "task_type": "plan_from_desc",
                "clip_dir": cdir,
                "images": [first_img],
                "messages": [
                    {"role": "system", "content": PLAN_GEN_SYS_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"<image>\n"
                            f"Initial frame (Frame 0) of a {n}-frame {w}x{h} video clip ({n/8.0:.1f}s at 8fps).\n"
                            f"Video description: {desc}\n"
                            f"Write a `plan 2` program that synthesizes all {n} frames."
                        ),
                    },
                    {"role": "assistant", "content": plan_code},
                ],
            })
        return rows_out

    rng = random.Random(42)
    train_rows = _build_rows(train_clips)
    rng.shuffle(train_rows)
    val_rows = _build_rows(val_clips)

    train_p = os.path.join(out_dir, "gen_sft_train.jsonl")
    val_p = os.path.join(out_dir, "gen_sft_val.jsonl")
    cap_p = os.path.join(out_dir, "captions_qwen35_base.json")

    with open(train_p, "w") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_p, "w") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(cap_p, "w") as f:
        json.dump(captions, f, indent=2, ensure_ascii=False)

    for fn in ["gen_sft_train.jsonl", "gen_sft_val.jsonl", "captions_qwen35_base.json"]:
        shutil.copy2(os.path.join(out_dir, fn), os.path.join(cfs_dir, fn))

    print(f"Saved gen_sft_train.jsonl ({len(train_rows)} rows) and gen_sft_val.jsonl ({len(val_rows)} rows)")


if __name__ == "__main__":
    main()
