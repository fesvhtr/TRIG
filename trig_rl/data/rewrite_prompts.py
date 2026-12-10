"""Rewrite generation prompts with an LLM so they spell out the visual content the prompt implies
(the facts a knowledge prompt relies on, the traits of a named style, the spatial layout), keeping
everything the original asks for. The rewriter sees only the original prompt, never the judge's
sub-prompts (trig_rl/data/train_prompts/subprompts.jsonl), so nothing of the judge's answer leaks.

Output: same records, same order and data_ids; `prompt` is the rewritten text, the original is kept
in `original_prompt`. Generate with it through `generate_seeds.py --gen-prompts` (diag_all_in_one.sh:
DIAG_GEN_PROMPTS) while the judge keeps the original prompt file. Resumable: finished rewrites are
cached in <out>.cache.jsonl; the output file is written in input order once every prompt is done.

--mode generic (default) is the rewrite above. --mode pair also tells the rewriter which two dimensions
the prompt is evaluated on (the record's `dimensions`, with a one-line definition each). --mode relation
adds how the two interact for this generator, read from a DTM (--dtm, trig_rl/relations/build_dtm.py):
the pair's relation type and the dimension that tends to be sacrificed (`weaker_dim`). The record's
`dimension_prompt` and the judge's sub-prompts are never shown in any mode.

    TRIG_JUDGE_ENDPOINT=http://127.0.0.1:8000/v1/ TRIG_JUDGE_MODEL=<Qwen3.8-27B dir> \
        python trig_rl/data/rewrite_prompts.py --prompts trig_rl/data/dpo_pool_cfg/prompts.jsonl \
        --out trig_rl/data/dpo_pool_rewrite/prompts.jsonl
"""
import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import openai
from tqdm import tqdm

SYSTEM = """You rewrite prompts for a text-to-image model so that the image it draws is correct and complete.

Rules:
1. Keep everything the original prompt asks for: every subject, attribute, count, relation, action, style and mood. Do not drop, replace or contradict anything.
2. Add the concrete visual content the prompt implies but does not spell out:
   - knowledge: if the prompt names a scientific, technical, historical or cultural subject, describe what it must actually look like - the correct parts, structure, number of elements, materials, colours and how they are arranged, so that the facts are visible in the picture itself, not in text labels;
   - style: if the prompt names a medium, artist, movement, era or genre, describe its visible traits (brushwork or rendering technique, palette, lighting, texture, composition habits) and keep the whole image in that style;
   - layout: make the requested spatial relations and arrangement explicit (what is where, in front of or behind what, how many, facing which way).
3. Only add details that are correct and consistent with the original. If something is not implied, do not invent it. Do not add text, captions or labels to the image unless the original asks for them.
4. Write one fluent descriptive paragraph of at most 120 words, in English.

Reply with the rewritten prompt only, without quotes, headings or commentary."""

FOCUS = """

The prompt is evaluated on the two dimensions given after it. Rewrite so that the image does well on both: spend the added detail on what these two dimensions need, and add nothing that would work against either. All the rules above still apply."""

# what each dimension rewards, for the rewriter (general definitions, nothing specific to a prompt)
DIM_TEXT = {
    "IQ-R": "Realism - within the style of the image everything is structurally and physically coherent: anatomy, proportions, perspective, light and shadow, contact between objects",
    "IQ-O": "Originality - the model adds a distinctive composition, viewpoint, colour, lighting or interpretation instead of the most generic rendering",
    "IQ-A": "Aesthetics - the picture is visually appealing: composition and balance, a clear focal point, colour harmony, use of light, no clutter",
    "TA-C": "Content alignment - every object, subject, count and attribute the prompt asks for is present and correct",
    "TA-R": "Relation alignment - every spatial relation, action, interaction, order and arrangement the prompt asks for is realised",
    "TA-S": "Style alignment - the whole image is rendered in the style the prompt asks for",
    "D-K": "Knowledge - the facts about the scientific, technical, historical or cultural subject are shown correctly in the picture itself",
}
RELATION_TEXT = {
    "synergy": "For this image model the two usually succeed together.",
    "bottleneck": "For this image model the two often fail together: make what each of them needs explicit, and keep the scene simple enough that both can be met.",
    "tilt": "For this image model the two pull against each other.",
    "undefined": "For this image model the two rise and fall together.",
    "dispersion": "For this image model the two vary independently: doing well on one does not bring the other along, so each needs its own explicit detail.",
}


def weaker_dim(info, ratio=1.5, gap=0.04):
    """Index (0 or 1) of the dimension that tends to be sacrificed in this pair, or None. Read from the two
    trade-off corners of the DTM (share of images with A high and B low, and the reverse): the dimension
    that is more often the low one, when the corners differ by `ratio` and by at least `gap`."""
    a_wins, b_wins = info["a_high_b_low"], info["a_low_b_high"]
    if max(a_wins, b_wins) < ratio * min(a_wins, b_wins) or abs(a_wins - b_wins) < gap:
        return None
    return 1 if a_wins > b_wins else 0


def context(record, mode, dtm):
    """Text appended to the user message for --mode pair / relation ('' for generic)."""
    if mode == "generic":
        return ""
    a, b = record["dimensions"]
    text = f"\nEvaluated on:\n- {DIM_TEXT[a]}\n- {DIM_TEXT[b]}"
    if mode == "relation":
        dims = (a, b) if f"{a}_{b}" in dtm["pairs"] else (b, a)   # the order the DTM stores the pair in
        info = dtm["pairs"]["_".join(dims)]
        parts = [RELATION_TEXT.get(info["type"], "")]
        w = weaker_dim(info)
        if w is not None:
            weak, strong = (DIM_TEXT[d].split(" - ")[0] for d in (dims[w], dims[1 - w]))
            parts.append(f"{weak} is the one that tends to be sacrificed while {strong} comes out fine. Give {weak} priority: state what "
                         f"it needs first and concretely, and do not let detail added for {strong} crowd it out or contradict it.")
        text += "\nHow the two interact: " + " ".join(x for x in parts if x)
    return text


_THINK = re.compile(r"^.*</think>", re.S)


def rewrite(client, model, prompt, thinking, max_tokens, extra=""):
    r = client.chat.completions.create(
        model=model, temperature=0.0, max_tokens=max_tokens,
        messages=[{"role": "system", "content": SYSTEM + (FOCUS if extra else "")},
                  {"role": "user", "content": f"Original prompt: {prompt}{extra}"}],
        extra_body={"chat_template_kwargs": {"enable_thinking": thinking}})
    choice = r.choices[0]
    if choice.finish_reason == "length":
        if thinking:  # the reasoning used up the budget: answer this one without thinking
            return rewrite(client, model, prompt, False, max_tokens, extra)
        raise RuntimeError("rewrite hit max_tokens")
    text = _THINK.sub("", choice.message.content or "").strip().strip('"').strip()
    if thinking and (not text or len(text.split()) > 220 or "<think>" in text):
        # the reasoning was not separated from the answer (or nothing came after it): answer without thinking
        return rewrite(client, model, prompt, False, max_tokens, extra)
    if not text:
        raise RuntimeError("empty rewrite")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="trig_rl/data/dpo_pool_cfg/prompts.jsonl")
    ap.add_argument("--out", default="trig_rl/data/dpo_pool_rewrite/prompts.jsonl")
    ap.add_argument("--endpoint", default=os.environ.get("TRIG_JUDGE_ENDPOINT", "http://127.0.0.1:8000/v1/"))
    ap.add_argument("--model", default=os.environ.get("TRIG_JUDGE_MODEL"))
    ap.add_argument("--no-thinking", dest="thinking", action="store_false", help="disable Qwen3 thinking (on by default)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--mode", choices=["generic", "pair", "relation"], default="generic")
    ap.add_argument("--dtm", default=None, help="dtm.json for --mode relation")
    args = ap.parse_args()
    if args.mode == "relation" and not args.dtm:
        raise SystemExit("--mode relation needs --dtm")
    dtm = json.load(open(args.dtm, encoding="utf-8")) if args.mode == "relation" else None

    records = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
    cache_path = args.out + ".cache.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = {}
    if os.path.exists(cache_path):
        for l in open(cache_path, encoding="utf-8"):
            r = json.loads(l)
            done[r["data_id"]] = r["prompt"]
    todo = [r for r in records if r["data_id"] not in done]
    print(f"[rewrite] {len(records)} prompts, {len(todo)} to do, thinking={args.thinking}, mode={args.mode}", flush=True)
    if args.mode != "generic":
        seen = {}
        for r in records:  # one example per pair in the log, so the text given to the rewriter can be read
            if tuple(r["dimensions"]) not in seen:
                seen[tuple(r["dimensions"])] = context(r, args.mode, dtm)
        for pair, text in sorted(seen.items()):
            print(f"[rewrite] {'_'.join(pair)}:{text}", flush=True)
    if todo and not args.model:  # with everything cached no server is needed: the output is written from the cache
        raise SystemExit("--model or TRIG_JUDGE_MODEL is required")

    client = openai.Client(api_key="EMPTY", base_url=args.endpoint, timeout=600, max_retries=3) if todo else None
    failed = []
    with open(cache_path, "a", encoding="utf-8") as cache, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(rewrite, client, args.model, r["prompt"], args.thinking, args.max_tokens, context(r, args.mode, dtm)): r for r in todo}
        for fut in tqdm(as_completed(futs), total=len(futs)):
            r = futs[fut]
            try:
                done[r["data_id"]] = fut.result()
            except Exception as e:
                failed.append(r["data_id"])
                print(f"[rewrite] FAILED {r['data_id']}: {type(e).__name__}: {e}", flush=True)
                continue
            cache.write(json.dumps({"data_id": r["data_id"], "prompt": done[r["data_id"]]}, ensure_ascii=False) + "\n")
            cache.flush()
    if failed:
        raise SystemExit(f"{len(failed)} prompts failed, rerun to retry: {failed[:5]}")

    with open(args.out + ".partial", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({**r, "prompt": done[r["data_id"]], "original_prompt": r["prompt"]}, ensure_ascii=False) + "\n")
    os.replace(args.out + ".partial", args.out)
    words = [len(done[r["data_id"]].split()) for r in records]
    print(f"[rewrite] wrote {args.out}: {len(records)} prompts, mean {sum(words) / len(words):.2f} words (max {max(words)})", flush=True)


if __name__ == "__main__":
    main()
