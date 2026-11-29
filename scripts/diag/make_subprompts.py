"""Write the sub-prompts for each prompt: per dimension, a short note of what this prompt asks for
on that dimension, given to the criteria judge next to the full prompt (trig/judge.py, hint).

Both dimensions of a pair go into one request, and the model splits the prompt's requirements
between them (each requirement to one dimension), so the two notes do not overlap. IQ-R and IQ-A
get none: they judge the image itself, and their fixed checks live in the criteria.

Written by Claude Sonnet 5.5 through the Message Batches API (asynchronous, half price), on a
login node, no GPU. Needs ANTHROPIC_API_KEY in the environment (never in the repo).

    python scripts/diag/make_subprompts.py --prompts data/diag/prompts_sub.jsonl --out data/diag/subprompts_sub.jsonl

Resumable: batch ids and answers are kept in <out>.state.json; rerunning waits for an open batch,
keeps what succeeded, and submits a new batch only for requests still missing (errors, refusals,
unparsable replies). Output, one line per data_id: {"data_id": ..., "subprompts": {dim: text}}.
"""
import argparse
import json
import os
import sys
import time

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

MODEL = "claude-sonnet-5-5"
MAX_WORDS = 40
# dim -> (name the writer sees, what that dimension covers)
DIM_DEF = {
    "TA-C": ("content", "the objects and subjects the prompt asks for, with their counts and attributes (colour, size, "
             "material, clothing, state). Name specialised things too (for example \"the Krebs cycle is shown\"); "
             "whether they are depicted correctly belongs to knowledge. Never include where things are placed, which way "
             "they face, or how they interact; that is relations, even when relations is not listed."),
    "TA-R": ("relations", "relations between elements: positions (left, on, behind, inside, facing), actions and "
             "interactions, relative size, order, arrangement and grouping. Name both elements in each relation. Never "
             "include what an element looks like on its own (colour, material, count, parts) beyond the few words needed "
             "to identify it; that is content, even when content is not listed."),
    "TA-S": ("style", "the style the prompt asks for and the visual traits that define it (medium, artist or movement "
             "traits, era or genre). Palette or mood only if the prompt asks for them or the style itself defines them."),
    "D-K": ("knowledge", "the facts a correct picture must show about the specialised subject, including facts the "
            "prompt does not spell out (for example, a spider has eight legs and two body segments). Only facts you are "
            "certain of and that a correct picture would visibly show; visible counts and structure are fine, but no yields, "
            "rates, dates, measurements or other details a picture cannot show. Only the core facts: no long lists of names, "
            "places or species; mark examples with \"e.g.\" so they read as options, not requirements. Never contradict "
            "the prompt; where it uses loose wording, follow it."),
    "IQ-O": ("originality", "the creative direction the prompt asks for, then the most generic rendering that would "
             "satisfy it, so the judge can see what the model adds beyond that. Format: \"asks for: ...; generic: ...\""),
}
HIGH_EFFORT_DIMS = ("D-K",)        # facts the prompt does not state need reasoning (high); the rest run at medium
NO_TAG_DIMS = ("IQ-O",)            # IQ-O tags are generation categories ("Product Design"), not requirements
GENERIC_TAGS = {"spatial relation", "complex spatial relation"}

SYSTEM = f"""You write notes for a judge who scores an AI-generated image against its text prompt, one dimension at a time.
Each image was made to test the dimensions listed below. For each dimension, write what this prompt asks for on that dimension, so the judge knows exactly what to check.
Rules:
- One line per dimension, starting with the dimension name and a colon; at most {MAX_WORDS} words per line (a hard limit; keep the most important points), items separated by semicolons. No preamble.
- Only what the prompt asks for, plus what a correct picture of it must necessarily show. Do not add requirements of your own (no "nothing else in the image", no preferred colours, mood or quality).
- Only things that can be checked by looking at the image.
- Split the prompt's requirements between the dimensions: each requirement goes to exactly one dimension, the one that tests it most directly; do not repeat it under another.
- Do not judge or describe any image; you have not seen one."""


def useful_tag(dim: str, tag: str) -> str:
    tag = tag.strip()
    return "" if dim in NO_TAG_DIMS or tag.lower() in GENERIC_TAGS else tag


def request_key(record: dict) -> tuple:
    """(prompt, ((dim, tag), ...)) for the dimensions of this record that get a sub-prompt."""
    dims = tuple((d, useful_tag(d, t)) for d, t in zip(record["dimensions"], record["dimension_prompt"]) if d in DIM_DEF)
    return record["prompt"], dims


def user_msg(prompt: str, dims: tuple) -> str:
    lines = ["Dimensions:"] + [f"- {DIM_DEF[d][0]}: {DIM_DEF[d][1]}" for d, _ in dims]
    lines += ["", f"Prompt: {prompt}"]
    lines += [f"Annotator's tag for {DIM_DEF[d][0]} (may be vague): {t}" for d, t in dims if t]
    return "\n".join(lines)


def params(key: tuple) -> MessageCreateParamsNonStreaming:
    prompt, dims = key
    high = any(d in HIGH_EFFORT_DIMS for d, _ in dims)
    return MessageCreateParamsNonStreaming(
        model=MODEL, max_tokens=16000 if high else 8000, system=SYSTEM,
        output_config={"effort": "high" if high else "medium"},
        messages=[{"role": "user", "content": user_msg(prompt, dims)}])


def parse(text: str, dims: tuple):
    """{dim: note} if every requested dimension has exactly one non-empty line, else None."""
    out = {}
    names = {DIM_DEF[d][0]: d for d, _ in dims}
    for line in text.splitlines():
        head, sep, body = line.strip().lstrip("-*• ").partition(":")
        d = names.get(head.strip().strip("*").lower()) if sep else None
        if d is None:
            continue
        body = " ".join(body.replace("**", " ").split())
        if not body or d in out:
            return None
        out[d] = body
    return out if len(out) == len(dims) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/diag/prompts_sub.jsonl")
    ap.add_argument("--out", default="data/diag/subprompts_sub.jsonl")
    ap.add_argument("--poll", type=int, default=60, help="seconds between batch status checks")
    args = ap.parse_args()

    records = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
    keys = sorted({request_key(r) for r in records if request_key(r)[1]})
    cid = {k: f"k{i}" for i, k in enumerate(keys)}            # custom_id: short, stable for this prompt file
    by_cid = {v: k for k, v in cid.items()}
    state_path = args.out + ".state.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"batches": [], "answers": {}}
    answers = state["answers"]                                 # custom_id -> {dim: note}

    def save():
        with open(state_path + ".tmp", "w") as f:
            json.dump(state, f, ensure_ascii=False)
        os.replace(state_path + ".tmp", state_path)

    client = anthropic.Anthropic()
    while True:
        for b in [b for b in state["batches"] if not b.get("collected")]:   # wait for and collect open batches
            while (batch := client.messages.batches.retrieve(b["id"])).processing_status != "ended":
                c = batch.request_counts
                print(f"[subprompts] {b['id']}: processing={c.processing} succeeded={c.succeeded} errored={c.errored}", flush=True)
                time.sleep(args.poll)
            bad = {}
            for res in client.messages.batches.results(b["id"]):
                r = res.result
                why = r.type if r.type != "succeeded" else (
                    r.message.stop_reason if r.message.stop_reason in ("refusal", "max_tokens") else None)
                if why is None:
                    got = parse(next((x.text for x in r.message.content if x.type == "text"), ""), by_cid[res.custom_id][1])
                    if got:
                        answers[res.custom_id] = got
                        continue
                    why = "unparsable"
                bad[why] = bad.get(why, 0) + 1
            b["collected"] = True
            save()
            print(f"[subprompts] collected {b['id']}; not usable: {bad or 'none'}", flush=True)

        missing = [k for k in keys if cid[k] not in answers]
        print(f"[subprompts] answered {len(keys) - len(missing)}/{len(keys)}", flush=True)
        if not missing:
            break
        if len(state["batches"]) >= 3:
            sys.exit(f"[subprompts] {len(missing)} requests still failing after {len(state['batches'])} batches; "
                     f"inspect them, e.g. {missing[0][0][:80]}")
        batch = client.messages.batches.create(requests=[Request(custom_id=cid[k], params=params(k)) for k in missing])
        state["batches"].append({"id": batch.id, "n": len(missing)})
        save()
        print(f"[subprompts] submitted {batch.id} with {len(missing)} requests", flush=True)

    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        for r in records:
            k = request_key(r)
            f.write(json.dumps({"data_id": r["data_id"], "subprompts": answers[cid[k]] if k[1] else {}}, ensure_ascii=False) + "\n")
    os.replace(args.out + ".tmp", args.out)
    print(f"[subprompts] wrote {args.out} ({len(records)} prompts)", flush=True)


if __name__ == "__main__":
    main()
