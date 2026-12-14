"""Generate DATA.md from the built corpus, so the card never drifts from the data."""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import proglat as pl  # noqa: E402
import proglat_text as pt  # noqa: E402

D = sys.argv[1] if len(sys.argv) > 1 else "./data/agent_data"


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def main():
    rows = jl(os.path.join(D, "programs.jsonl"))
    bp = jl(os.path.join(D, "budget_pairs.jsonl"))
    sy = jl(os.path.join(D, "synth", "programs.jsonl"))
    clips = json.load(open(os.path.join(D, "clips_used.json")))
    sp = json.load(open(os.path.join(D, "splits.json"))) if os.path.exists(
        os.path.join(D, "splits.json")) else None
    fm = jl(os.path.join(D, "frames_manifest.jsonl"))

    sets = {}
    for r in rows:
        sets.setdefault(r["set"], []).append(r)
    by_tau = {}
    for r in rows:
        by_tau.setdefault((r["tau"], r["q"]), []).append(r)

    # text views on a sample
    views = ""
    if rows:
        r = rows[len(rows) // 2]
        blob = open(os.path.join(D, r["bin"]), "rb").read()
        P = pl.Program.from_bytes(blob)
        full = pt.to_text(blob, "inline")
        ops = pt.ops_text(P)
        refs = pt.to_text(P, "refs")
        views = ("| view | chars | note |\n|---|---|---|\n"
                 "| inline | %d | lossless, ~%.1fx the binary size |\n"
                 "| refs | %d | ops + names of side files holding the arrays |\n"
                 "| ops only | %d | the plan, no arrays |\n\n"
                 "Measured on `%s` (%d frames, %d B binary, %d tiles)." % (
                     len(full), len(full) / max(len(blob), 1), len(refs), len(ops),
                     r["id"], r["frames"], len(blob), r["ntiles"]))

    L = []
    A = L.append
    A("# Agent training data for video-to-program\n")
    A("Everything here is produced by a deterministic search encoder (`ladder.py`), "
      "not by a model, and every number is recomputed by `test_agent_data.py`.\n")
    A("## What is in the corpus\n")
    A("| part | samples | frames | programs on disk |")
    A("|---|---|---|---|")
    uniq = {r["id"]: r["frames"] for r in rows}
    A("| real clips (`programs.jsonl`) | %d programs over %d of %d clips | %d | %.2f GB |" % (
        len(rows), len(uniq), len(clips), int(sum(uniq.values())),
        sum(r["bytes"] for r in rows) / 1e9))
    A("| budget-conditioned pairs (`budget_pairs.jsonl`) | %d | — | — |" % len(bp))
    A("| synthetic semantics (`synth/programs.jsonl`) | %d | %d | %.1f MB |" % (
        len(sy), int(sum(r["frames"] for r in sy)), sum(r["bytes"] for r in sy) / 1e6))
    A("| frame JPEGs (`frames_manifest.jsonl`) | %d clips | %d | — |" % (
        len(fm), int(sum(r["frames"] for r in fm))))
    A("")
    A("Real clips are the UME-R1 omni training videos (MMEB-V2 video tasks), "
      "resized to 320x240, at most 64 frames each.\n")
    if sets:
        A("| dataset | clips | programs | median bpp | median PSNR |")
        A("|---|---|---|---|---|")
        for s in sorted(sets):
            v = sets[s]
            A("| %s | %d | %d | %.3f | %.1f dB |" % (
                s, len({r["id"] for r in v}), len(v),
                np.median([r["bpp"] for r in v]), np.median([r["psnr"] for r in v])))
        A("")
    if by_tau:
        A("Rate axis of the grid (median over the corpus):\n")
        A("| tau | JPEG q | median bpp | median MSE | median PSNR |")
        A("|---|---|---|---|---|")
        for (tau, q) in sorted(by_tau):
            v = by_tau[(tau, q)]
            A("| %d | %d | %.3f | %.1f | %.1f dB |" % (
                tau, q, np.median([r["bpp"] for r in v]), np.median([r["mse"] for r in v]),
                np.median([r["psnr"] for r in v])))
        A("")
    if sp:
        A("## Splits (by video, never by frame)\n")
        A("| split | clips | videos |")
        A("|---|---|---|")
        for k in ("train", "val", "ood_val"):
            A("| %s | %d | %d |" % (k, len(sp[k]), len({t["video"] for t in sp[k]})))
        A("")
        A("`val` is 5%% of videos sampled by video id. `ood_val` is %.0f%% of the videos "
          "from %s, held out entirely (short 8-frame clips, a different regime).\n"
          % (100 * sp.get("ood_frac", 0.15), ", ".join(sp.get("ood_datasets", []))))
        A("> **Contamination.** The corpus is built from MMEB-V2 `video-tasks`, which is "
          "that benchmark's *evaluation* split. A model trained here must not be scored "
          "on MMEB-V2 video retrieval / classification / QA / moment retrieval. Every "
          "clip in `splits.json` carries `mmeb_eval_rows` (the source file and row index) "
          "so clips can be excluded by dataset or by row.\n")
    A("## Schema\n")
    A("`programs.jsonl`, one row per (clip, configuration):\n")
    A("```\nid set tag tau q mask_mode frames w h bytes bpp mse mse_y mse_u mse_v psnr "
      "ssim_y ntiles n_mv n_dc n_pm bin ops_text seconds\n```")
    A("")
    A("`bin` is the serialised program; `ops_text` is its instruction list without the "
      "arrays. `budget_pairs.jsonl` gives, per clip and byte budget, the program with "
      "the lowest MSE that fits — the budget-conditioned view.\n")
    A("Synthetic rows add `primitives` (which op fields the sample uses) and "
      "`frames_path`; their `mse` is 0 by construction because the frames *are* the "
      "program's output.\n")
    A("## Text views of a program\n")
    if views:
        A(views)
    pf = os.path.join(D, "plan_fidelity.json")
    if os.path.exists(pf):
        f = json.load(open(pf))
        A("Measured plan fidelity on %d samples: a realized plan is %.2fx the stored "
          "program's bytes at the median (p95 %.2fx, max %.2fx) and its MSE differs by "
          "%.1f at the median (p95 %.1f). The SFT formatter therefore states a budget "
          "of the next ladder value above 1.6x the program bytes, which covers every "
          "ratio observed.\n" % (
              f["samples"], f["plan_bytes_over_program_bytes"]["median"],
              f["plan_bytes_over_program_bytes"]["p95"],
              f["plan_bytes_over_program_bytes"]["max"],
              f["abs_mse_gap"]["median"], f["abs_mse_gap"]["p95"]))
    A("The recommended target is the **plan** view (`plan.py`): per frame it names "
      "the source, whether to search for block motion, whether to fit per-block "
      "offsets, the global affine / blur / gain, and how many macroblocks to "
      "refresh. It contains no array slots, so it is predictable from the frames, "
      "and it is about 2 kB for a 64-frame clip. `plan.realize` executes a plan with "
      "the same deterministic searches the encoder uses, so a plan written by a model "
      "is scoreable with `plan.score_plan`.\n")
    A("## Reward\n")
    A("`reward.py` parses a candidate (text or binary), checks its structure, executes "
      "it and returns bytes, MSE per plane, PSNR, and two scalars:\n")
    A("- `reward_constrained`: -MSE inside the byte budget, penalised outside it "
      "(4x the log2 overshoot). Use when the prompt states a budget.")
    A("- `reward_rd`: -(log2 bytes + 2 * log10(1 + MSE)). Use when it does not.\n")
    A("Invalid candidates come back as `valid: false` with a reason; nothing raises. "
      "Decoding a 64-frame program takes about 0.1 s, encoding one about 7 s, so the "
      "reward is roughly 60x cheaper than the teacher that produced the data.\n")
    A("## Suggested training order\n")
    A("1. **Semantics** — `synth/`: 8-24 frames, three small sizes, every primitive "
      "covered, ground truth known. Its arrays are random rather than searched, so a "
      "plan cannot reproduce it: use the `refs` or `inline` view here, and score by "
      "pixels, not by text match (many programs render the same frames).")
    A("2. **Easy content** — the rendered corpus (`agent_data_rendered`): shapes, UI, "
      "charts, particles, sprites and text, encoded by the same teacher. Simple frames "
      "make the plan short and faithful, so the model learns to write plans on content "
      "it can actually model.")
    A("3. **Real video** — `programs.jsonl` / `budget_pairs.jsonl` with the byte budget "
      "in the prompt and the `plan` view as the target.")
    A("4. **Rejection sampling or RL** — sample N candidates per clip, score with "
      "`reward.py` (it accepts plans), keep the best or use the reward directly. "
      "`select_best.py` does the scoring and selection; it reports how often a winner "
      "beats the teacher.")
    A("5. **Sequential variant** — one op per step with the per-step error as reward; a "
      "64-frame plan is about 2 kB, short enough to train on directly.\n")
    A("## Rebuilding\n")
    A("```")
    A("python3 make_sft.py --grid core12 --shuffle --workers 180   # resumable per clip")
    A("python3 make_synth_data.py --n 8000")
    A("python3 export_frames.py")
    A("python3 make_splits.py")
    A("python3 test_agent_data.py")
    A("```")
    open(os.path.join(D, "DATA.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(D, "DATA.md"), "(%d lines)" % len(L))


if __name__ == "__main__":
    main()
