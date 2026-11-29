"""The TRIGScore judge: one place for the rating scale, the judge prompts, endpoint resolution
and the client. Everything that talks to the judge (trig.metrics.trig_api, scripts/diag,
trig_rl.rewards) imports from here.

Protocols:
  v0        the paper's prompts (trig/config.py) on an OpenAI-compatible server, prompt text + image
  criteria  per-dimension criteria (+ optional per-prompt sub-prompt), five rating words with first-token
            logprobs; the judge for trig_rl, served as Qwen3.8-27B
"""
from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Union

from PIL import Image

from trig.dimensions import DIMS, EXCLUDED_DIMS, pair_allowed  # noqa: F401
from trig.config import gpt_logit_dimension_msg, gpt_logit_system_msg
from trig.utils.utils import image_data_url

# ----------------------------------------------------------------------------- rating scale
RATING_WORDS = ["terrible", "bad", "medium", "good", "excellent"]   # worst -> best
RATING_WEIGHTS = {w: i / (len(RATING_WORDS) - 1) for i, w in enumerate(RATING_WORDS)}
PROTOCOLS = ("v0", "criteria")
_LEADING_SPACE_MARKS = ("Ġ", "▁", " ", "_")


def normalize_token(token: str) -> str:
    t = token
    while t and t[0] in _LEADING_SPACE_MARKS:
        t = t[1:]
    return "".join(ch for ch in t.lower() if ch.isalpha())


def token_to_rating_word(token: str) -> Optional[str]:
    """Prefix-match a (possibly partial) token to a rating word: ``ex`` -> excellent,
    ``ter`` -> terrible, ``good.`` -> good. Single letters are ambiguous and ignored."""
    n = normalize_token(token)
    if len(n) < 2:
        return None
    m = [w for w in RATING_WORDS if w.startswith(n) or n.startswith(w)]
    return m[0] if len(m) == 1 else None


def logprobs_to_score(top_logprobs) -> Tuple[float, Dict[str, float]]:
    """Expected rating in [0, 1] and the normalised word probabilities, from objects with
    ``.token`` / ``.logprob`` (the first generated token's top-logprobs)."""
    probs: Dict[str, float] = {}
    for item in top_logprobs:
        w = token_to_rating_word(item.token)
        if w is None:
            continue
        try:
            p = math.exp(float(item.logprob))
        except OverflowError:
            p = 0.0
        probs[w] = probs.get(w, 0.0) + p
    if not probs:
        return 0.0, {}
    z = sum(probs.values()) + 1e-10
    probs = {w: p / z for w, p in probs.items()}
    return sum(RATING_WEIGHTS[w] * p for w, p in probs.items()), probs


# ----------------------------------------------------------------------------- prompts
_PROMPT_LABEL = {"t2i": "Prompt", "p2p": "Editing prompt", "s2p": "Subject-driven Prompt"}


def build_messages(protocol: str, dim: str, prompt: str, image_url: str, task: str = "t2i",
                   item: Optional[str] = None, hint: Optional[str] = None) -> list:
    """OpenAI chat messages for one (image, dimension) judgement. ``hint`` (criteria only) is the
    per-prompt sub-prompt for this dimension (scripts/diag/make_subprompts.py)."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown judge protocol {protocol!r}; expected one of {PROTOCOLS}")
    image_part = {"type": "image_url", "image_url": {"url": image_url}}
    if protocol == "criteria":
        if task != "t2i":
            raise ValueError("protocol criteria is defined for t2i only")
        text = _PROMPT_LINE.format(prompt) + (f"\n{_HINT_LINE.format(hint)}" if hint else "")
        return [{"role": "system", "content": _dimension_question(dim, _WORD_SCALE)},
                {"role": "user", "content": [image_part, {"type": "text", "text": text}]}]
    criteria = gpt_logit_dimension_msg[task][dim]
    system = gpt_logit_system_msg[task].format(*([item, criteria] if task == "s2p" else [criteria]))
    text = f"{_PROMPT_LABEL[task]} for generating this image: {prompt}"
    return [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": text}, image_part]}]


# ----------------------------------------------------------------------------- endpoint
@dataclass(frozen=True)
class JudgeConfig:
    endpoint: str
    model: str
    api_key: str = "EMPTY"


def resolve_judge(endpoint: Optional[str] = None, model: Optional[str] = None,
                  api_key: Optional[str] = None) -> JudgeConfig:
    """Precedence: explicit argument > TRIG_JUDGE_* environment variable > default."""
    return JudgeConfig(
        endpoint=endpoint or os.environ.get("TRIG_JUDGE_ENDPOINT", "http://127.0.0.1:8000/v1/"),
        model=model or os.environ.get("TRIG_JUDGE_MODEL", "Qwen/Qwen3.5-9B"),
        api_key=api_key or os.environ.get("TRIG_JUDGE_API_KEY", "EMPTY"),
    )


# ----------------------------------------------------------------------------- client
ImageLike = Union[str, Image.Image]


class JudgeClient:
    """Scores (image, prompt, dim) items in parallel through an OpenAI-compatible server.

    One forward pass per item (first-token logprobs), thinking disabled for Qwen3 chat
    templates, a score cache keyed by image content + dim + protocol, and a hard failure when
    any item could not be scored: a dead judge must stop a run, not reward everything 0.
    """

    def __init__(self, endpoint: Optional[str] = None, model: Optional[str] = None, api_key: Optional[str] = None,
                 protocol: str = "v0", task: str = "t2i", top_logprobs: int = 10, max_concurrent: int = 32,
                 max_retries: int = 3, timeout: float = 120.0, max_side: Optional[int] = None,
                 max_cache_size: int = 50000):
        import openai

        self.cfg = resolve_judge(endpoint, model, api_key)
        self.client = openai.Client(api_key=self.cfg.api_key, base_url=self.cfg.endpoint, timeout=timeout, max_retries=0)
        self.task, self.top_logprobs = task, top_logprobs
        self._setup(protocol, max_concurrent, max_retries, max_side, max_cache_size)

    def _setup(self, protocol, max_concurrent, max_retries, max_side, max_cache_size):
        self.protocol = protocol
        self.max_concurrent, self.max_retries, self.max_side = max_concurrent, max_retries, max_side
        self._cache: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._max_cache = max_cache_size

    @property
    def model(self) -> str:
        return self.cfg.model

    def _extra_body(self):
        # Qwen3/Qwen3.5 templates honour enable_thinking; OpenAI rejects unknown fields.
        return None if "gpt" in self.cfg.model.lower() else {"chat_template_kwargs": {"enable_thinking": False}}

    def score_one(self, image_url: str, prompt: str, dim: str, item: Optional[str] = None,
                  return_details: bool = False, hint: Optional[str] = None):
        """Score one already-encoded image. Raises after ``max_retries`` failures."""
        messages = build_messages(self.protocol, dim, prompt, image_url, task=self.task, item=item, hint=hint)

        def call():
            c = self.client.chat.completions.create(
                model=self.cfg.model, messages=messages, logprobs=True, top_logprobs=self.top_logprobs,
                temperature=1.0, max_tokens=8, extra_body=self._extra_body())
            first = c.choices[0].logprobs.content[0]
            score, probs = logprobs_to_score(first.top_logprobs)
            return (score, {"first_token": first.token, "word_probs": probs}) if return_details else score

        return self._retry(call)

    def _retry(self, call):
        err = None
        for attempt in range(self.max_retries):
            try:
                return call()
            except Exception as e:  # transient server errors
                err = e
                if attempt + 1 < self.max_retries:
                    time.sleep(0.5 * 2 ** attempt)
        raise RuntimeError(f"judge failed after {self.max_retries} attempts ({self.cfg.model} @ {self.cfg.endpoint}): {err}")

    @staticmethod
    def _image_key(img: ImageLike) -> str:
        if isinstance(img, str):
            return os.path.abspath(img)
        return hashlib.md5(img.tobytes()).hexdigest() + f"_{img.size[0]}x{img.size[1]}"

    def score(self, items: Iterable[tuple]) -> List[float]:
        """items: (image path or PIL image, prompt, dim[, hint]). One encode per distinct image."""
        items = list(items)
        urls: Dict[str, str] = {}
        keys = []
        for img, *_ in items:
            k = self._image_key(img)
            keys.append(k)
            if k not in urls:
                urls[k] = image_data_url(img, max_side=self.max_side)

        def run(i):
            img, prompt, dim, hint = (*items[i], None)[:4]
            ck = f"{keys[i]}|{dim}|{self.protocol}|{hint or ''}"
            with self._lock:
                if ck in self._cache:
                    return self._cache[ck]
            s = self.score_one(urls[keys[i]], prompt, dim, hint=hint)
            with self._lock:
                if len(self._cache) >= self._max_cache:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[ck] = s
            return s

        with ThreadPoolExecutor(max_workers=max(1, self.max_concurrent)) as pool:
            return list(pool.map(run, range(len(items))))


# ----------------------------------------------------------------------------- criteria prompts
_PROMPT_LINE = "This is an AI generated image. Prompt used to generate it: {}"
_WORD_SCALE = """Answer with exactly one of these words and nothing else:
excellent - nothing to fault on this dimension.
good - only minor problems that do not affect the main content.
medium - basically met, with one noticeable problem.
bad - only partly met, with several noticeable problems.
terrible - very little of it is met, or not met at all."""
# dim -> (what it asks, what to look at, what does not count)
_CRITERIA = {
    "IQ-R": ("Realism: within the visual style the image is rendered in (photo, painting, 3D, cartoon and so on), is everything structurally and physically coherent?",
             "hands and fingers, faces, limbs and body structure, proportions, perspective and depth, light and shadow, reflections, contact between objects, legibility of any text; melted, duplicated, fused or floating parts.",
             "whether the style is photographic (a coherent watercolour can score excellent), beauty, whether it follows the prompt."),
    "IQ-O": ("Originality: the prompt gives a creative direction; how the idea is realised is up to the model. How much creativity does the model itself add?",
             "distinctive composition, viewpoint, colour, lighting, materials, combinations of elements or interpretation, compared with the most generic rendering that would satisfy the prompt.",
             "creative elements the prompt already spells out, technical quality, beauty, realism. Errors and random artifacts are flaws, not creativity."),
    "IQ-A": ("Aesthetics: judged as a picture, how visually appealing is the image?",
             "composition and balance, a clear focal point, colour harmony and contrast, use of light, clutter or emptiness, overall finish and visual impact.",
             "whether it follows the prompt, whether it is realistic or original."),
    "TA-C": ("Content alignment: are the objects, subjects and attributes the prompt asks for present and correct?",
             "each requested element, counts, and attributes such as colour, size, material, clothing and state; nothing requested is missing or replaced.",
             "where elements are placed or how they interact (an element in the wrong place still counts as present), style, image quality, beauty."),
    "TA-R": ("Relation alignment: are the relations the prompt asks for realised among the elements that are drawn?",
             "each requested spatial relation (left, right, on, under, behind, inside, facing), action or interaction, relative size, order, arrangement and grouping, checked one by one. Correct elements in the wrong arrangement score low.",
             "an element being missing or poorly drawn, style, image quality, beauty."),
    "TA-S": ("Style alignment: is the image rendered in the style the prompt asks for?",
             "medium (oil, watercolour, pixel art, photograph, 3D render and so on), artist or movement traits, era or genre, palette and mood; the style holds across the whole image.",
             "whether the depicted objects are correct, beauty."),
    "D-K": ("Knowledge: is the specialised scientific, technical, historical or cultural knowledge the prompt relies on depicted correctly?",
            "correct structure and parts, how a mechanism or process actually works, what a species, artifact, symbol, uniform, instrument or landmark actually looks like. Showing the named subject without the correct facts scores low; wrong facts and invented details count against the image.",
            "ordinary content that needs no special knowledge, beauty, style, rendering quality."),
}
_HINT_LINE = "For this dimension, this prompt asks for: {}"


def _dimension_question(dim: str, scale: str) -> str:
    asks, look_at, excluded = _CRITERIA[dim]
    return (f"Evaluate this generated image on ONE dimension only and ignore all other qualities.\n{asks}\n"
            f"Look at: {look_at}\nDoes not count: {excluded}\n"
            f"If a note lists what the prompt asks for on this dimension, check those points; the prompt itself has the final say.\n{scale}")


def make_judge(protocol: str, endpoint: Optional[str] = None, model: Optional[str] = None,
               api_key: Optional[str] = None, **kwargs) -> JudgeClient:
    """The judge client for a protocol name."""
    return JudgeClient(endpoint, model, api_key, protocol=protocol, **kwargs)
