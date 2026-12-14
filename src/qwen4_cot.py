"""Back-derive the Thought text of tool-call trajectories with the local Qwen4 server.

`make_trajectories.py` fills the Thought of every step from an 8-entry template
dictionary. The numbers in it are real, the wording is not: one tool, one
sentence, forever. This script rewrites those thoughts with a model and leaves
everything else in the record byte-identical.

Two kinds of leak are guarded against, because either one ruins the data:

  network    every request goes to 127.0.0.1 with proxies explicitly disabled
             and the host asserted, so no frame and no prompt leaves the
             machine. The clip id is never put in the prompt, so the model
             cannot echo dataset names or paths back into the training data.

  hindsight  the prompt for a call contains the state *before* that call and
             the earlier calls of the same frame, and nothing else. The
             observation that follows the call and the later calls are never
             shown, so the reasoning cannot be written with knowledge of the
             outcome. A generated thought is rejected if it contains a number
             that is not in its own prompt, or a number that only appears in
             the observation after the call.

Rejected thoughts fall back to the template, and the fallback is counted.

    python3 qwen4_cot.py --limit 40 --out ./data/agent_data/traj/traj_qwen4.jsonl
"""
import argparse
import base64
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------- local only
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PORTS = (31050, 31060, 31070, 31080)
MODEL = "qwen4-35b-a3b"
LOCAL = "http://127.0.0.1:%d/v1/chat/completions"

SYSTEM = (
    "You write the private reasoning of a video-reconstruction agent. The agent "
    "sees two images (first: the reconstruction at the start of the frame, "
    "second: the target frame) and calls one tool per step. You are given the "
    "state before a call and the call that was made. Write the agent's reasoning "
    "for that call.\n"
    "Rules:\n"
    "- One or two sentences of plain prose, at most 45 words. No markdown, no "
    "lists, no line breaks.\n"
    "- Use only the facts given. Never invent a number, and never write a number "
    "that is not in the facts.\n"
    "- Say why this call follows from the state. Do not say what the call will "
    "achieve, do not mention its result, and do not mention any later step.\n"
    "- Do not write the call itself; it is recorded separately.\n"
    "- Do not mention that you were told which call was made.\n"
    "- No file paths, no dataset names, no identifiers."
)

TOOLS = (
    "Tools: motion(ref=<frame>) searches a per-16x16 integer motion field from "
    "the reference frame; offsets() fits a per-16x16 luma offset; "
    "affine(a1,...,a6) applies a global affine warp; blur(s) blurs; gain(g,b) "
    "adjusts luma gain and bias; refresh(n) overwrites the n worst macroblocks "
    "with stored texture; commit() finishes the frame."
)

OBS_RE = re.compile(
    r"Observation: residual MSE ([\d.]+) -> ([\d.]+) \(luma ([\d.]+) -> ([\d.]+), "
    r"chroma ([\d.]+) -> ([\d.]+)\)(.*?); macroblocks above threshold (\d+) -> (\d+)")
INIT_RE = re.compile(
    r"Initial residual: MSE ([\d.]+) \(luma ([\d.]+), chroma ([\d.]+)\); "
    r"(\d+) of (\d+) macroblocks above threshold\.")
START_RE = re.compile(
    r"Frame (\d+): the reconstruction so far differs from the target by MSE "
    r"([\d.]+) \(luma ([\d.]+), chroma ([\d.]+)\); (\d+) of (\d+) macroblocks are "
    r"above the threshold (\d+)\.")
USER_RE = re.compile(r"Frame (\d+).*?Threshold tau=(\d+) \((\d+) macroblocks\)")
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

FORBIDDEN = ("observation", "action:", "thought:", "```", "**", "omni_", "mmeb",
             "./data", ".jpg", "activitynet", "charades", "qvhighlight",
             "hmdb", "ucf101", "kinetics", "ssv2", "breakfast", "teacher",
             "ground truth", "i was told", "the call is", "you are given",
             "the prompt", "assistant", "user:", "state before", "call made",
             "earlier calls", "given the", "provided metrics", "in the facts",
             "above facts")


def call(port, body, timeout=300):
    url = LOCAL % port
    if not url.startswith("http://127.0.0.1:"):
        raise RuntimeError("refusing to talk to a non-local endpoint: %s" % url)
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=timeout) as fh:
        return json.load(fh)


def b64(path):
    with open(path, "rb") as fh:
        return "data:image/jpeg;base64," + base64.b64encode(fh.read()).decode()


# ---------------------------------------------------------------- parsing
def parse(rec, meta):
    """Split a record into its calls, each with the state that preceded it."""
    msgs = rec["messages"]
    first = USER_RE.search(msgs[1]["content"])
    t, tau, blocks = (int(first.group(i)) for i in (1, 2, 3))
    asst = [m["content"] for m in msgs if m["role"] == "assistant"]
    obs = [OBS_RE.search(m["content"]) for m in msgs if m["role"] == "user"][1:]

    state = None
    ini = INIT_RE.search(msgs[1]["content"])
    if ini:
        state = {"mse": ini.group(1), "y": ini.group(2), "c": ini.group(3),
                 "hot": ini.group(4)}
    elif meta["steps"]:
        s = START_RE.search(asst[0])
        if s:
            state = {"mse": s.group(2), "y": s.group(3), "c": s.group(4),
                     "hot": s.group(5)}
    if state is None:                       # no steps: only the final residual
        state = {"mse": "%.1f" % meta["final_mse"], "y": None, "c": None,
                 "hot": "0"}

    turns, history = [], []
    for j, content in enumerate(asst):
        action = content.split("Action:", 1)[1].strip() if "Action:" in content else ""
        old = content.split("Action:", 1)[0].replace("Thought:", "").strip()
        post = None
        if j < len(obs) and obs[j]:
            o = obs[j]
            post = {"mse": o.group(2), "y": o.group(4), "c": o.group(6),
                    "hot": o.group(9), "extra": o.group(7).strip(" ;")}
        turns.append({"j": j, "action": action, "old": old, "state": dict(state),
                      "history": list(history), "post": post})
        if post:
            history.append("%s -> residual MSE %s, %s macroblocks above threshold%s"
                           % (action, post["mse"], post["hot"],
                              ("; " + post["extra"]) if post["extra"] else ""))
            state = {k: post[k] for k in ("mse", "y", "c", "hot")}
    return {"t": t, "tau": tau, "blocks": blocks, "turns": turns}


# ---------------------------------------------------------------- prompting
def step_prompt(info, turn, img_urls):
    st = turn["state"]
    lines = ["Frame %d of a clip, %d macroblocks of 16x16, refresh threshold "
             "tau=%d." % (info["t"], info["blocks"], info["tau"]),
             TOOLS,
             "The first image is the reconstruction at the start of this frame; "
             "the second is the target. The numbers below are the current "
             "residual."]
    if st["y"] is None:
        lines.append("Current residual: MSE %s; %s of %d macroblocks above threshold."
                     % (st["mse"], st.get("hot", "0"), info["blocks"]))
    else:
        lines.append("Current residual: MSE %s (luma %s, chroma %s); %s of %d "
                     "macroblocks are above the threshold."
                     % (st["mse"], st["y"], st["c"], st["hot"], info["blocks"]))
    if turn["history"]:
        lines.append("Steps already executed on this frame: " +
                     "; ".join(turn["history"]) + ".")
    else:
        lines.append("This is the first step on this frame.")
    lines.append("Next tool call: %s" % turn["action"])
    lines.append("Write the reasoning for this call using only numbers present "
                 "in the current residual or prior steps.")
    text = "\n".join(lines)
    content = [{"type": "image_url", "image_url": {"url": u}} for u in img_urls]
    content.append({"type": "text", "text": text})
    return ([{"role": "system", "content": SYSTEM},
             {"role": "user", "content": content}], text)


def numbers(text):
    out = set()
    for tok in NUM_RE.findall(text):
        out.add(tok)
        try:
            v = float(tok)
        except ValueError:
            continue
        out.add("%.1f" % v)
        out.add(str(int(v)))
    return out


def validate(thought, seen_text, action, post):
    """Validate against strictly the conversation history seen by the student."""
    t = thought.strip().strip('"').strip()
    if not t or "\n" in t:
        return None, "empty or multiline"
    if len(t) > 400:
        return None, "too long"
    words = t.split()
    if len(words) > 60 or len(words) < 4:
        return None, "word count %d" % len(words)
    low = t.lower()
    for bad in FORBIDDEN:
        if bad in low:
            return None, "forbidden %r" % bad
    if action and action in t:
        return None, "repeats the call"
    allowed = numbers(seen_text)
    after = numbers(" ".join(str(v) for v in post.values())) if post else set()
    for tok in NUM_RE.findall(t):
        if tok in after and tok not in allowed:
            return None, "leaks the outcome (%s)" % tok
        if tok not in allowed:
            return None, "number %s not in student history" % tok
    return t, None


# ---------------------------------------------------------------- main loop
def one(args):
    idx, rec, meta, port, temp = args
    info = parse(rec, meta)
    urls = [b64(p) for p in rec["images"]]
    out_msgs = [dict(m) for m in rec["messages"]]
    asst_idx = [i for i, m in enumerate(out_msgs) if m["role"] == "assistant"]
    stats = {"gen": 0, "fallback": 0, "reasons": {}}
    for turn, mi in zip(info["turns"], asst_idx):
        seen_text = "\n".join(m["content"] for m in out_msgs[:mi])
        msgs, _ptext = step_prompt(info, turn, urls)
        got, why = None, None
        for attempt in range(3):
            body = {"model": MODEL, "messages": msgs, "max_tokens": 110,
                    "temperature": temp if attempt == 0 else (0.4 if attempt == 1 else 0.2),
                    "chat_template_kwargs": {"enable_thinking": False}}
            try:
                d = call(port, body)
            except Exception as e:                      # noqa: BLE001
                why = "request failed: %s" % type(e).__name__
                continue
            txt = (d["choices"][0]["message"].get("content") or "").strip()
            got, why = validate(txt, seen_text, turn["action"], turn["post"])
            if got:
                break
        if got:
            stats["gen"] += 1
            out_msgs[mi]["content"] = "Thought: %s\nAction: %s" % (got, turn["action"])
        else:
            stats["fallback"] += 1
            stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
            if turn["old"]:
                out_msgs[mi]["content"] = ("Thought: %s\nAction: %s"
                                           % (turn["old"], turn["action"]))
    return idx, {"messages": out_msgs, "images": rec["images"]}, stats


def sort_in_place(out_path, idx_path):
    if not (os.path.exists(out_path) and os.path.exists(idx_path)):
        return
    with open(idx_path) as fi, open(out_path) as fo:
        pairs = sorted(zip((int(l) for l in fi), (l for l in fo)),
                       key=lambda x: x[0])
    with open(idx_path, "w") as fi, open(out_path, "w") as fo:
        for i, l in pairs:
            fi.write("%d\n" % i)
            fo.write(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="./data/agent_data/traj/traj.jsonl")
    ap.add_argument("--meta", default="./data/agent_data/traj/traj_meta.jsonl")
    ap.add_argument("--out", default="./data/agent_data/traj/traj_qwen4.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--conc", type=int, default=12)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--ports", default=",".join(str(p) for p in PORTS))
    args = ap.parse_args()
    ports = [int(p) for p in args.ports.split(",") if p.strip()]

    idx_path = os.path.splitext(args.out)[0] + "_idx.jsonl"
    done = set()
    if os.path.exists(idx_path):
        with open(idx_path) as fh:
            for line in fh:
                try:
                    done.add(int(line))
                except ValueError:
                    pass
    recs, metas = [], []
    with open(args.traj) as f1, open(args.meta) as f2:
        for i, (a, b) in enumerate(zip(f1, f2)):
            if i < args.offset:
                continue
            if i in done:
                continue
            recs.append((i, json.loads(a), json.loads(b)))
            if args.limit and len(recs) >= args.limit:
                break
    print("records to do", len(recs), "already done", len(done), flush=True)

    tasks = [(i, r, m, ports[n % len(ports)], args.temp)
             for n, (i, r, m) in enumerate(recs)]
    random.Random(0).shuffle(tasks)
    lock = threading.Lock()
    agg = {"gen": 0, "fallback": 0, "reasons": {}}
    t0 = time.time()
    with open(args.out, "a") as out, open(idx_path, "a") as outi, \
            ThreadPoolExecutor(args.conc) as ex:
        for n, (idx, rec, st) in enumerate(ex.map(one, tasks), 1):
            out.write(json.dumps(rec) + "\n")
            outi.write("%d\n" % idx)
            with lock:
                agg["gen"] += st["gen"]
                agg["fallback"] += st["fallback"]
                for k, v in st["reasons"].items():
                    agg["reasons"][k] = agg["reasons"].get(k, 0) + v
            if n % 200 == 0:
                out.flush()
                outi.flush()
                el = time.time() - t0
                print("%d/%d  %.1fs  %.2f rec/s  gen %d fallback %d"
                      % (n, len(tasks), el, n / el, agg["gen"], agg["fallback"]),
                      flush=True)
    sort_in_place(args.out, idx_path)
    el = time.time() - t0
    summary = {"records": len(tasks), "seconds": round(el, 1),
               "thoughts_generated": agg["gen"],
               "thoughts_fallback": agg["fallback"],
               "reject_reasons": agg["reasons"]}
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(os.path.splitext(args.out)[0] + "_stats.json", "w"),
              indent=1)


if __name__ == "__main__":
    sys.exit(main())
