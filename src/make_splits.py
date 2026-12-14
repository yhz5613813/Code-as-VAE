"""Train/validation splits for the agent corpus, by video.

Two validation sets are produced:

  val      5 % of videos, sampled by video id (never by frame or by clip), so no
           clip of a validation video appears in training
  ood_val  two whole datasets (Charades-STA, QVHighlight) held out entirely,
           because they are short 8-frame clips from a different distribution

Every clip is also tagged with the MMEB-V2 evaluation rows it comes from. The
corpus is built from MMEB-V2 video-tasks, which is that benchmark's *evaluation*
split, so a model trained on it must not be scored on MMEB-V2 video retrieval,
classification, QA or moment retrieval. The tags make it possible to exclude
clips by dataset or by row.
"""
import argparse
import hashlib
import json
import os
import sys

COT = "./data/external"
DATASETS = {
    "ucf101": ("UCF101", "cls"), "hmdb51": ("HMDB51", "cls"), "k700": ("K700", "cls"),
    "breakfast": ("Breakfast", "cls"), "ssv2": ("SSv2", "cls"),
    "ssv2_actiontemplate": ("SSv2", "cls"), "activitynetqa": ("ActivityNetQA", "qa"),
    "charades_sta": ("Charades-STA", "mret"), "qvhighlight": ("QVHighlight", "mret"),
}
OOD = {"Charades-STA", "QVHighlight"}


def row_index():
    """{(dataset dir, folder): [(train file, row index), ...]}"""
    out = {}
    for name, (adir, kind) in DATASETS.items():
        p = os.path.join(COT, name + ".jsonl")
        if not os.path.exists(p):
            continue
        for i, line in enumerate(open(p)):
            if not line.strip():
                continue
            r = json.loads(line)
            if kind == "cls":
                keys = [str(r["video_id"])]
            elif kind == "qa":
                v = str(r.get("video_name") or r.get("video_id"))
                keys = [v, "v_" + v]
            else:
                keys = [os.path.basename(r["clips_dir_path"])]
            for k in keys:
                out.setdefault((adir, k), []).append([name, i])
    return out


def h(s, seed):
    return int(hashlib.sha256(("%s|%d" % (s, seed)).encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="./data/agent_data/clips_used.json")
    ap.add_argument("--out", default="./data/agent_data/splits.json")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ood-frac", type=float, default=0.15,
                    help="fraction of videos from the OOD datasets held out entirely")
    args = ap.parse_args()
    clips = json.load(open(args.clips))
    rows = row_index()
    train, val, ood = [], [], []
    vids = {}
    for c in clips:
        if "__" in c["id"]:
            ds, vid = c["id"].split("__", 1)
            ds = ds.replace("omni_", "")
        else:
            ds, vid = c["set"], c["id"]
        tag = {"id": c["id"], "set": c["set"], "video": vid, "frames": c["n"],
               "w": c["w"], "h": c["h"], "mmeb_eval_rows": rows.get((c["set"], vid), [])}
        vids.setdefault(vid, []).append(c["id"])
        if c["set"] in OOD and (h(vid, args.seed + 7) % 10000) / 10000.0 < args.ood_frac:
            ood.append(tag)
        elif (h(vid, args.seed) % 10000) / 10000.0 < args.val_frac:
            val.append(tag)
        else:
            train.append(tag)
    tv = {t["video"] for t in train}
    vv = {t["video"] for t in val}
    ov = {t["video"] for t in ood}
    ok = not (tv & vv) and not (tv & ov) and not (vv & ov)
    out = {"seed": args.seed, "val_frac": args.val_frac, "ood_frac": args.ood_frac,
           "ood_datasets": sorted(OOD),
           "counts": {"train": len(train), "val": len(val), "ood_val": len(ood),
                      "videos": len(vids)},
           "disjoint_by_video": ok,
           "note": ("Corpus is built from MMEB-V2 video-tasks, the evaluation split of "
                    "MMEB-V2. Do not score a model trained here on MMEB-V2 video tasks; "
                    "use the mmeb_eval_rows tags to exclude clips by dataset or row."),
           "train": train, "val": val, "ood_val": ood}
    json.dump(out, open(args.out, "w"))
    print(json.dumps({"counts": out["counts"], "disjoint_by_video": ok,
                      "train_videos": len(tv), "val_videos": len(vv),
                      "ood_videos": len(ov),
                      "untagged_clips": sum(1 for t in train + val + ood
                                            if not t["mmeb_eval_rows"])}, indent=1))


if __name__ == "__main__":
    main()
