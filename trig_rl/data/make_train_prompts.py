"""Training-only prompts for the 21 pairs, built the way the TRIG text-to-image benchmark was.

The benchmark has six source pairs (all IQ-R_x); the other fifteen reuse a source pair's prompts,
verbatim, with a style phrase appended, or rewritten to add the second dimension. This script
repeats that recipe with new material, so training and test prompts have the same make-up:

  source pair   benchmark                               here
  IQ-R_IQ-A     250 DOCCI + 250 Flickr captions          250 DOCCI (train split) + 250 short captions
  IQ-R_TA-C     250 DOCCI + 250 Flickr captions          same, other DOCCI images
  IQ-R_TA-R     405 DOCCI + 95 short spatial prompts     405 DOCCI + 95 short spatial captions
  IQ-R_TA-S     500 COCO/Flickr captions + style         500 short captions + style
  IQ-R_IQ-O     300 hand-written creative briefs         300 written by Claude, same 12 categories
  IQ-R_D-K      300 knowledge prompts                    300 written by Claude, topics not in the benchmark

Every short caption is condensed by Claude from a DOCCI description (no COCO / Flickr). Rewritten
pairs (IQ-O_D-K, IQ-O_TA-R, TA-R_D-K, TA-R_TA-S) are rewritten by Claude with benchmark
parent -> child examples in the request. Output records have the benchmark's fields (`data_id`,
`prompt`, `dimensions`, `dimension_prompt`, `parent_dataset`), so scripts/diag/make_subprompts.py
and make_grpo_dataset.py read them unchanged.

Claude Sonnet 5.5 through the Message Batches API; needs ANTHROPIC_API_KEY. Resumable: answers and
batch ids are kept in <out>.state.json. Two rounds (sources, then rewrites of those sources).

    python trig_rl/data/make_train_prompts.py --out trig_rl/data/train_prompts/train_prompts.jsonl
    ... --limit 3 --sync      # a few real requests per kind, answered directly: look before paying
    ... --fake                # no API: stub answers, checks the plumbing and the counts
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

MODEL = "claude-sonnet-5-5"
# source pair -> number of prompts (the benchmark's counts)
SOURCES = {"IQ-R_IQ-A": 500, "IQ-R_TA-C": 500, "IQ-R_TA-R": 500, "IQ-R_TA-S": 500, "IQ-R_IQ-O": 300, "IQ-R_D-K": 300}
N_LONG = {"IQ-R_IQ-A": 250, "IQ-R_TA-C": 250, "IQ-R_TA-R": 405, "IQ-R_TA-S": 0}     # DOCCI descriptions used verbatim
# derived pair -> (how, source pair)
DERIVED = {
    "IQ-A_TA-C": ("copy", "IQ-R_IQ-A"), "IQ-A_TA-R": ("copy", "IQ-R_TA-R"), "IQ-A_TA-S": ("copy", "IQ-R_TA-S"),
    "IQ-A_D-K": ("copy", "IQ-R_D-K"), "TA-C_D-K": ("copy", "IQ-R_D-K"), "TA-C_TA-R": ("copy", "IQ-R_TA-R"),
    "TA-C_TA-S": ("copy", "IQ-R_TA-S"), "IQ-O_IQ-A": ("copy", "IQ-R_IQ-O"), "IQ-O_TA-C": ("copy", "IQ-R_IQ-O"),
    "IQ-O_TA-S": ("style", "IQ-R_IQ-O"), "TA-S_D-K": ("style", "IQ-R_D-K"),
    "IQ-O_D-K": ("rewrite", "IQ-R_D-K"), "IQ-O_TA-R": ("rewrite", "IQ-R_IQ-O"), "TA-R_D-K": ("rewrite", "IQ-R_D-K"),
    "TA-R_TA-S": ("condense", "IQ-R_TA-R"),
}
KNOWLEDGE_FIELDS = ["biology and life cycles", "human anatomy and medicine", "earth science, weather and geology",
                    "astronomy and space exploration", "physics and chemistry", "technology and engineering processes",
                    "ancient and medieval history", "modern history and politics", "architecture and landmarks",
                    "culture, religion and mythology"]
SHORT = {   # flavour of a condensed DOCCI caption -> (instruction, word range)
    "plain": ("one plain sentence saying who or what is in the picture and what is happening, like a photo caption "
              "written by a passer-by. Only the one or two main things; no camera or viewpoint words.", (6, 12)),
    "scene": ("one plain sentence naming the main objects and where the scene is, like a COCO caption. No style, "
              "camera or viewpoint words. Only the one or two main things.", (6, 10)),
    "spatial": ("one short phrase or sentence naming two or three objects with their visible attributes and one clear "
                "spatial relation between them (left of, on top of, below, behind, inside ...). Nothing else.", (8, 14)),
}
EXTRA = 1.25   # list requests ask for this many times the number needed (duplicates and bad lines are dropped)
SPARE = 10     # extra DOCCI descriptions condensed per source pair, to replace captions that fail the checks


def words(s):
    return len(s.split())


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def clean(s):
    s = " ".join(s.replace("**", " ").split())
    return s[1:-1].strip() if len(s) > 1 and s[0] in '"“' and s[-1] in '"”' and s.count('"') + s.count("“") <= 2 else s


# ----------------------------------------------------------------------------- benchmark material
class Bench:
    """The benchmark prompts: examples for the requests, the style phrases, what to avoid."""

    def __init__(self, path):
        self.by_pair = defaultdict(dict)
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            self.by_pair["_".join(r["dimensions"])][int(r["data_id"].rsplit("_", 1)[1])] = r
        self.texts = {norm(r["prompt"]) for rows in self.by_pair.values() for r in rows.values()}
        ts = [r["dimension_prompt"][r["dimensions"].index("TA-S")] for r in self.by_pair["IQ-R_TA-S"].values()]
        self.styles = sorted(set(ts))
        self.iqo_tags = Counter(r["dimension_prompt"][1] for r in self.by_pair["IQ-R_IQ-O"].values())

    def tag(self, r, dim):
        return r["dimension_prompt"][r["dimensions"].index(dim)]

    def sample(self, pair, k, rng, where=lambda r: True):
        rows = [r for _, r in sorted(self.by_pair[pair].items()) if where(r)]
        return rng.sample(rows, min(k, len(rows)))

    def sample_rewrites(self, pair, k, rng, where=lambda parent, child: True):
        """(parent record, child record) with the same index in the source pair and the derived pair."""
        src = self.by_pair[DERIVED[pair][1]]
        both = [(src[i], r) for i, r in sorted(self.by_pair[pair].items()) if i in src and where(src[i], r)]
        return rng.sample(both, min(k, len(both)))


# ----------------------------------------------------------------------------- requests
SYSTEM = ("You write text prompts for a text-to-image benchmark. Follow the requested format exactly and write "
          "nothing else: no preamble, no numbering, no quotation marks, no markdown.")


def req_short(desc, flavour, bench, rng):
    how, (lo, hi) = SHORT[flavour]
    ex = {"plain": bench.sample("IQ-R_IQ-A", 5, rng, lambda r: words(r["prompt"]) <= 22),
          "scene": bench.sample("IQ-R_TA-S", 5, rng),
          "spatial": bench.sample("IQ-R_TA-R", 5, rng, lambda r: words(r["prompt"]) <= 25)}[flavour]
    ex = [r["prompt"].split(",in ")[0].split(" ,in ")[0].strip() for r in ex]
    return ("Below is a long description of a photograph. Write a short text-to-image prompt for the same scene: "
            f"{how} {lo} to {hi} words; {hi} is a hard limit, so leave most of the description out. Invent nothing.\n\n"
            "Examples of the length and tone wanted (other scenes):\n" + "\n".join(f"- {e}" for e in ex) +
            f"\n\nDescription: {desc}\n\nReply with the prompt only, on one line.")


def parse_short(text, flavour):
    lines = [clean(l.lstrip("-*• ")) for l in text.splitlines() if l.strip()]
    lo, hi = SHORT[flavour][1]
    return lines[0] if len(lines) == 1 and lo - 2 <= words(lines[0]) <= hi + 6 else None


def req_iqo(tag, n, bench, rng):
    ex = bench.sample("IQ-R_IQ-O", 12, rng, lambda r: r["dimension_prompt"][1] == tag)
    return (f"Write {n} new prompts for the category \"{tag}\". Each prompt asks an image model for an original, "
            "imaginative design or scene in that category, in one sentence of 10 to 14 words (14 is a hard limit), in the same voice as the "
            "examples (some start with \"Design\", \"Create\", \"Imagine\" or \"Generate\", some just describe the thing). "
            "Every prompt must have a different subject from the others and from the examples; cover the category "
            "broadly. No art style or medium words (no \"watercolor\", \"3D render\" ...).\n\nExamples:\n" +
            "\n".join(f"- {r['prompt']}" for r in ex) + "\n\nReply with one prompt per line.")


def parse_lines(text, lo, hi):
    out = []
    for l in text.splitlines():
        l = clean(re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", l))
        if l and lo <= words(l) <= hi:
            out.append(l)
    return out or None


def req_dk(field, n, bench, rng):
    ex = bench.sample("IQ-R_D-K", 14, rng)
    used = sorted({bench.tag(r, "D-K").split(",")[0].strip() for r in bench.by_pair["IQ-R_D-K"].values()})
    return (f"Write {n} new prompts in the field \"{field}\". Each prompt asks an image model to depict a specific piece "
            "of knowledge (a structure, a process, a cycle, an event, a monument, a device) that a correct picture "
            "must get right, in one sentence of 9 to 13 words (13 is a hard limit), in the same voice as the examples (mostly \"A depiction of\", \"An illustration of\", \"A scene from\", \"An accurate model of\"). Never ask for labels, captions or any text in the picture, and do not call it a diagram. After each prompt "
            "give 2 to 4 keywords naming the knowledge tested. Every prompt must have a different topic. Only topics "
            "that are well documented and can be shown in a single picture.\n\nExamples (prompt ||| keywords):\n" +
            "\n".join(f"- {r['prompt']} ||| {bench.tag(r, 'D-K')}" for r in ex) +
            "\n\nTopics already used, do not repeat them: " + "; ".join(used) +
            "\n\nReply with one line per prompt: prompt ||| keywords")


def parse_dk(text):
    out = []
    for l in text.splitlines():
        p, sep, k = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", l).partition("|||")
        p, k = clean(p), clean(k)
        if sep and 8 <= words(p) <= 18 and k:
            out.append([p, k])
    return out or None


REWRITE = {   # derived pair -> (what to add, name of the tag line, what the tag holds, word range, dimension the tag belongs to)
    "IQ-O_D-K": ("Add one original, imaginative element (fantasy, futuristic, cross-over ...) to the scene while every "
                 "fact of the original stays required. You may restate the subject, but keep the same knowledge.",
                 "originality", "one sentence saying what creative element was added", (15, 20), "IQ-O"),
    "IQ-O_TA-R": ("Append one sentence of at most 13 words that fixes how the parts are arranged in space (what is above, beside, "
                  "in front of, around what; which way things face or move). Keep the original text unchanged.",
                  "relations", "the spatial words you used, comma-separated", (22, 30), "TA-R"),
    "TA-R_D-K": ("Add explicit spatial relations or interactions between the elements a correct picture would contain "
                 "(what is where, what acts on what), consistent with the facts. Keep the same knowledge.",
                 "relations", "the relation words you used, comma-separated", (19, 26), "TA-R"),
}


def req_rewrite(pair, parent, bench, rng):
    what, tag_name, tag_what, (lo, hi), tag_dim = REWRITE[pair]
    ex = bench.sample_rewrites(pair, 4, rng)
    shots = "\n\n".join(f"Original: {p['prompt']}\nprompt: {c['prompt']}\n{tag_name}: {bench.tag(c, tag_dim)}" for p, c in ex)
    return (f"Rewrite a text-to-image prompt. {what} The whole result is {lo} to {hi} words; {hi} is a hard limit. Then give {tag_what}.\n\n"
            f"Examples:\n\n{shots}\n\nOriginal: {parent}\n\nReply with exactly two lines:\nprompt: ...\n{tag_name}: ...")


def parse_rewrite(text, pair):
    tag_name, (lo, hi) = REWRITE[pair][1], REWRITE[pair][3]
    got = {}
    for l in text.splitlines():
        head, sep, body = l.strip().lstrip("-*• ").partition(":")
        head = head.strip().strip("*").lower()
        if sep and head in ("prompt", tag_name) and head not in got and clean(body):
            got[head] = clean(body)
    ok = len(got) == 2 and lo - 4 <= words(got["prompt"]) <= hi + 8
    return [got["prompt"], got[tag_name]] if ok else None


def req_condense(desc, bench, rng):
    ex = bench.sample_rewrites("TA-R_TA-S", 3, rng, lambda p, c: words(p["prompt"]) > 60 and words(c["prompt"]) > 25)
    strip = lambda s: re.sub(r"^In [^.,]*style[.,]\s*", "", s)
    shots = "\n\n".join(f"Description: {p['prompt']}\nprompt: {strip(c['prompt'])}" for p, c in ex)
    return ("Condense a long description of a photograph into a text-to-image prompt of 18 to 35 words (35 is a hard limit). Keep the main "
            "objects and, above all, their spatial relations (left, right, behind, in front of, on, facing ...). Drop "
            "camera, lighting and minor details. Invent nothing and name no art style.\n\n"
            f"Examples:\n\n{shots}\n\nDescription: {desc}\n\nReply with the prompt only, on one line.")


def parse_condense(text):
    lines = [clean(re.sub(r"^prompt:\s*", "", l.strip(), flags=re.I)) for l in text.splitlines() if l.strip()]
    return lines[0] if len(lines) == 1 and 14 <= words(lines[0]) <= 58 else None   # the benchmark reaches 59 words


# ----------------------------------------------------------------------------- the two rounds
def load_docci(path, bench, seed):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    desc = sorted(" ".join(r["description"].split()) for r in rows if r["split"] == "train")
    desc = [d for d in desc if norm(d) not in bench.texts and 60 <= words(d) <= 200]
    random.Random(seed).shuffle(desc)
    return desc


def round1(docci, bench, limit):
    """Requests for the source pairs, and the DOCCI descriptions set aside for verbatim use."""
    it = iter(docci)
    take = lambda n: [next(it) for _ in range(n)]
    plan, reqs = {}, {}
    for pair, n in SOURCES.items():
        if pair in N_LONG:
            flavour = {"IQ-R_TA-R": "spatial", "IQ-R_TA-S": "scene"}.get(pair, "plain")
            plan[pair] = {"long": take(N_LONG[pair]), "short": take(n - N_LONG[pair]), "flavour": flavour}
    for pair, pl in plan.items():                         # spares come after every pair's own draw
        pl["short"] += take(SPARE)
        for i, d in enumerate(pl["short"][:limit]):
            reqs[f"short|{pair}|{i}"] = ("short", pl["flavour"], d)
    need = lambda n: n if limit is None else min(n, limit)
    for tag, n in sorted(bench.iqo_tags.items()):
        reqs[f"iqo|{tag}"] = ("iqo", tag, need(round(n * EXTRA)))
    per = round(SOURCES["IQ-R_D-K"] * EXTRA / len(KNOWLEDGE_FIELDS))
    for f in KNOWLEDGE_FIELDS:
        reqs[f"dk|{f}"] = ("dk", f, need(per))
    return plan, reqs


def build_sources(plan, answers, bench, seed, strict=True):
    """{source pair: [{"prompt", "tags": {dim: tag}, "src"}]} from round-1 answers."""
    rng = random.Random(seed)
    seen, out = set(bench.texts), {}

    def fresh(p):
        k = norm(p)
        if k in seen:
            return False
        seen.add(k)
        return True

    for pair, pl in plan.items():
        shorts = [answers.get(f"short|{pair}|{i}") for i in range(len(pl["short"]))]
        shorts = [s for s in shorts if s and fresh(s)][:SOURCES[pair] - len(pl["long"])]
        rows = [{"prompt": d, "tags": {}, "src": "DOCCI"} for d in pl["long"]] + [{"prompt": s, "tags": {}, "src": "DOCCI-short"} for s in shorts]
        if pair == "IQ-R_TA-R":
            for r in rows:
                r["tags"]["TA-R"] = "Complex spatial relation" if r["src"] == "DOCCI" else "Spatial relation"
        if pair == "IQ-R_TA-S":
            styles = bench.styles * (len(rows) // len(bench.styles) + 1)
            rng.shuffle(styles)
            for r, st in zip(rows, styles):
                r["prompt"], r["tags"]["TA-S"] = f"{r['prompt'].rstrip(' .')}, {st}", st
        out[pair] = rows
    out["IQ-R_IQ-O"] = []
    for tag, n in sorted(bench.iqo_tags.items()):
        got = [p for p in (answers.get(f"iqo|{tag}") or []) if fresh(p)]
        out["IQ-R_IQ-O"] += [{"prompt": p, "tags": {"IQ-O": tag}, "src": "New"} for p in got[:n]]
    dk = [x for f in KNOWLEDGE_FIELDS for x in (answers.get(f"dk|{f}") or [])]
    rng.shuffle(dk)
    out["IQ-R_D-K"] = [{"prompt": p, "tags": {"D-K": k}, "src": "New"} for p, k in dk if fresh(p)][:SOURCES["IQ-R_D-K"]]
    short = {p: (len(out[p]), n) for p, n in SOURCES.items() if len(out[p]) < n}
    if short and strict:
        sys.exit(f"[train-prompts] too few usable source prompts (have, need): {short}; raise EXTRA or rerun")
    return out


def round2(sources, limit):
    reqs = {}
    for pair, (how, src) in DERIVED.items():
        if how not in ("rewrite", "condense"):
            continue
        for i, r in enumerate(sources[src][:limit] if limit else sources[src]):
            if how == "rewrite":
                reqs[f"rw|{pair}|{i}"] = ("rewrite", pair, r["prompt"])
            elif r["src"] == "DOCCI":                      # short spatial prompts only get the style prefix
                reqs[f"cd|{pair}|{i}"] = ("condense", pair, r["prompt"])
    return reqs


def build_all(sources, answers, bench, seed, strict=True):
    rng = random.Random(seed + 1)
    records, missing = [], Counter()

    def emit(pair, i, prompt, tags, origin):
        a, b = pair.split("_")
        records.append({"data_id": f"train_{pair}_{i + 1}", "prompt": prompt, "dimensions": [a, b],
                        "dimension_prompt": [tags.get(a, ""), tags.get(b, "")], "parent_dataset": origin})

    for pair, rows in sources.items():
        for i, r in enumerate(rows):
            emit(pair, i, r["prompt"], r["tags"], [r["src"], "Origin" if r["src"] == "DOCCI" else "Auto"])
    for pair, (how, src) in DERIVED.items():
        a, b = src.split("_")
        origin = [f"<{a}, {b}>", {"copy": "Origin"}.get(how, "Auto")]
        styles = bench.styles * (len(sources[src]) // len(bench.styles) + 1)
        rng.shuffle(styles)
        for i, r in enumerate(sources[src]):
            tags, prompt = dict(r["tags"]), r["prompt"]
            if how == "style":
                prompt, tags["TA-S"] = f"{prompt.rstrip(' .')}, the picture is {styles[i]}", styles[i]
            elif how == "rewrite":
                got = answers.get(f"rw|{pair}|{i}")
                if not got:
                    missing[pair] += 1
                    continue
                prompt, tags[REWRITE[pair][4]] = got
            elif how == "condense":
                body = answers.get(f"cd|{pair}|{i}") if r["src"] == "DOCCI" else prompt
                if not body:
                    missing[pair] += 1
                    continue
                st = styles[i]
                prompt, tags["TA-S"], tags["TA-R"] = f"{st[0].upper()}{st[1:].rstrip('.')}. {body}", st, "Spatial relation"
            emit(pair, i, prompt, tags, origin)
    if missing:
        print(f"[train-prompts] rewrites dropped (no usable answer): {dict(missing)}", flush=True)
        if strict and any(n > 0.02 * len(sources[DERIVED[p][1]]) for p, n in missing.items()):
            sys.exit("[train-prompts] more than 2% of a pair's rewrites are missing; rerun to retry them")
    return records


# ----------------------------------------------------------------------------- talking to Claude
def render(job, bench, cid):
    rng = random.Random(cid)                              # the examples shown depend only on the request id
    kind = job[0]
    if kind == "short":
        return req_short(job[2], job[1], bench, rng), "low", 300
    if kind == "iqo":
        return req_iqo(job[1], job[2], bench, rng), "medium", 8000
    if kind == "dk":
        return req_dk(job[1], job[2], bench, rng), "medium", 8000
    if kind == "rewrite":
        return req_rewrite(job[1], job[2], bench, rng), "low", 600
    return req_condense(job[2], bench, rng), "low", 400


def parse(job, text):
    kind = job[0]
    if kind == "short":
        return parse_short(text, job[1])
    if kind == "iqo":
        return parse_lines(text, 9, 19)
    if kind == "dk":
        return parse_dk(text)
    if kind == "rewrite":
        return parse_rewrite(text, job[1])
    return parse_condense(text)


def fake_answer(job):
    """Stub replies in the requested format, for --fake."""
    kind = job[0]
    h = abs(hash(json.dumps(job))) % 10 ** 6
    if kind == "short":
        return f"A stub {job[1]} caption {h} with a red box left of a vase"
    if kind == "iqo":
        return "\n".join(f"Design a stub concept number {h} {i} with glowing panels and folding wings for city use" for i in range(job[2]))
    if kind == "dk":
        return "\n".join(f"A depiction of stub process {h} {i} showing its main stages in order ||| stub {h} {i}, stages" for i in range(job[2]))
    if kind == "rewrite":
        tag = REWRITE[job[1]][1]
        return f"prompt: {job[2]} with one part above the other\n{tag}: above"
    return "A stub condensed scene with a brown fence behind a blue car, a tree on the left and bushes in front of the wall on the right side"


def run(jobs, bench, state, save, args, label):
    """Fill state['answers'] for every job id: batches by default, direct calls with --sync, stubs with --fake."""
    answers = state["answers"]
    todo = lambda: [c for c in jobs if c not in answers]
    if args.fake:
        for c in todo():
            answers[c] = parse(jobs[c], fake_answer(jobs[c]))
        return
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()

    def params(c):
        text, effort, max_tokens = render(jobs[c], bench, c)
        return MessageCreateParamsNonStreaming(model=MODEL, max_tokens=max_tokens, system=SYSTEM, output_config={"effort": effort},
                                               messages=[{"role": "user", "content": text}])

    def take(c, message):
        if message.stop_reason in ("refusal", "max_tokens"):
            return message.stop_reason
        got = parse(jobs[c], next((x.text for x in message.content if x.type == "text"), ""))
        if got is None:
            return "unparsable"
        answers[c] = got

    if args.sync:
        for c in todo():
            why = take(c, client.messages.create(**params(c)))
            print(f"[train-prompts] {c}: {why or 'ok'}", flush=True)
        save()
        return
    ids = {c: f"r{i}" for i, c in enumerate(sorted(jobs))}       # batch custom_id: short and stable
    back = {v: k for k, v in ids.items()}
    batches = state["batches"].setdefault(label, [])
    tries = 0                                                    # new batches submitted by this run
    while True:
        for b in [b for b in batches if not b.get("collected")]:
            while (batch := client.messages.batches.retrieve(b["id"])).processing_status != "ended":
                n = batch.request_counts
                print(f"[train-prompts] {label} {b['id']}: processing={n.processing} succeeded={n.succeeded} errored={n.errored}", flush=True)
                time.sleep(args.poll)
            bad = Counter()
            for res in client.messages.batches.results(b["id"]):
                why = res.result.type if res.result.type != "succeeded" else take(back[res.custom_id], res.result.message)
                if why:
                    bad[why] += 1
            b["collected"] = True
            save()
            print(f"[train-prompts] {label}: collected {b['id']}; not usable: {dict(bad) or 'none'}", flush=True)
        left = todo()
        print(f"[train-prompts] {label}: answered {len(jobs) - len(left)}/{len(jobs)}", flush=True)
        if not left or tries >= 3:
            return
        tries += 1
        batch = client.messages.batches.create(requests=[Request(custom_id=ids[c], params=params(c)) for c in left])
        batches.append({"id": batch.id, "n": len(left)})
        save()
        print(f"[train-prompts] {label}: submitted {batch.id} with {len(left)} requests", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="data/diag/prompts_full.jsonl", help="the benchmark prompts (examples, styles, what to avoid)")
    ap.add_argument("--docci", default="data/sources/docci_descriptions.jsonlines")
    ap.add_argument("--out", default="trig_rl/data/train_prompts/train_prompts.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--limit", type=int, default=None, help="pilot: at most this many requests per pair and kind")
    ap.add_argument("--sync", action="store_true", help="answer with direct calls instead of a batch (for --limit)")
    ap.add_argument("--fake", action="store_true", help="no API: stub answers")
    ap.add_argument("--show", action="store_true", help="print one request of each kind and exit")
    args = ap.parse_args()

    bench = Bench(args.bench)
    docci = load_docci(args.docci, bench, args.seed)
    plan, jobs1 = round1(docci, bench, args.limit)
    if args.show:
        for kind in ("short", "iqo", "dk"):
            c = next(c for c in sorted(jobs1) if c.startswith(kind))
            print(f"===== {c}\n{render(jobs1[c], bench, c)[0]}\n")
        for pair in ("IQ-O_D-K", "IQ-O_TA-R", "TA-R_D-K"):
            ex = bench.by_pair[DERIVED[pair][1]][1]["prompt"]
            print(f"===== rewrite {pair}\n{req_rewrite(pair, ex, bench, random.Random(pair))}\n")
        print(f"===== condense\n{req_condense(docci[0], bench, random.Random(0))}\n")
        print(f"round 1: {dict(Counter(j[0] for j in jobs1.values()))}; DOCCI descriptions available: {len(docci)}")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    state_path = args.out + ".state.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"batches": {}, "answers": {}}

    def save():
        with open(state_path + ".tmp", "w") as f:
            json.dump(state, f, ensure_ascii=False)
        os.replace(state_path + ".tmp", state_path)

    pilot = args.limit is not None
    run(jobs1, bench, state, save, args, "sources")
    sources = build_sources(plan, state["answers"], bench, args.seed, strict=not pilot)
    jobs2 = round2(sources, args.limit)
    run(jobs2, bench, state, save, args, "rewrites")
    save()
    records = build_all(sources, state["answers"], bench, args.seed, strict=not pilot)
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(args.out + ".tmp", args.out)
    print(f"[train-prompts] wrote {args.out}: {len(records)} prompts, {dict(Counter('_'.join(r['dimensions']) for r in records))}", flush=True)


if __name__ == "__main__":
    main()
