"""Deterministic, local capability checks independent of edit search and calibration."""

import json
import math
import random
import unicodedata
from typing import Literal

from pydantic import Field, model_validator

from .recipes import Label, Schema, Text

FAMILIES = (
    "Arithmetic",
    "Logic",
    "Code reading",
    "Retrieval",
    "Instructions",
    "Structured data",
    "Languages",
    "Context",
)
REVISION = "axon-skills-1"


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key")
    return result


def _finite(value):
    raise ValueError("Only finite JSON numbers are allowed")


def canonical_json(text):
    """Key order is immaterial. Types and duplicate keys are significant."""
    obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_finite)
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class Case(Schema):
    family: Label
    prompt: Text
    expected: str = Field(min_length=1, max_length=512)
    rule: Literal["exact", "normalized", "json"] = "exact"

    @model_validator(mode="after")
    def check_case(self):
        if any("\0" in s for s in (self.prompt, self.family, self.expected)):
            raise ValueError("Use text without null characters")
        if self.rule == "json":
            try:
                canonical_json(self.expected)
            except (ValueError, RecursionError) as e:
                raise ValueError("Expected answer must be valid JSON with unique keys") from e
        return self

    def format_only(self, text):
        """Report a single outer Markdown wrapper separately without altering the grade."""
        clean = text.strip()
        if self.accepts(clean):
            return False
        lines = clean.splitlines()
        fence = chr(96) * 3
        if (
            len(lines) >= 3
            and lines[0].lower() in (fence, fence + "json", fence + "text")
            and lines[-1] == fence
        ):
            return self.accepts("\n".join(lines[1:-1]))
        return any(
            len(clean) > 2 * len(mark)
            and clean.startswith(mark)
            and clean.endswith(mark)
            and self.accepts(clean[len(mark) : -len(mark)])
            for mark in ("**", "__", chr(96))
        )

    def accepts(self, text):
        if self.rule == "exact":
            return text.strip() == self.expected
        if self.rule == "normalized":
            return normal(text) == normal(self.expected)
        try:
            return canonical_json(text) == canonical_json(self.expected)
        except (ValueError, RecursionError):
            return False


def generate(seed, rounds):
    rng = random.Random(seed)
    tasks = []
    seen = set()

    def put(family, prompt, answer, rule="exact"):
        tasks.append(Case(family=FAMILIES[family], prompt=prompt, expected=str(answer), rule=rule))

    names = "Ada Bo Carl Dao Erin Fiona Gus Hiro Ivan Jade Kai Lina Mira Nia Omar Paul Quinn Rosa Sara Theo Uma Vera Will Xena Yara Zuri".split()
    words = "elm lake pea star blue tan sage mint plum gold oak jade sky gray tide cloud red navy fox moon reef ant sun crow beam silk rain".split()
    while len(tasks) < rounds * len(FAMILIES):
        v = (len(tasks) // len(FAMILIES)) % 4
        a, b, c = rng.randrange(12, 85), rng.randrange(3, 10), rng.randrange(1, 8)
        expression, total = [
            (f"{a} + {b} * {c}", a + b * c),
            (f"({a} - {c}) * {b}", (a - c) * b),
            (f"{a * b} / {b} + {c}", a + c),
            (f"{a} * {b} - {c}", a * b - c),
        ][v]
        put(
            0,
            f"Using the standard order of operations, compute {expression}. Return only the integer.",
            total,
        )
        x, y, z = rng.sample(names, 3)
        word = ["taller", "older", "faster", "younger"][v]
        select = ["shortest", "oldest", "second fastest", "youngest"][v]
        statements = [f"{x} is {word} than {y}.", f"{y} is {word} than {z}."]
        rng.shuffle(statements)
        answer = [z, x, y, x][v]
        put(
            1,
            f"{' '.join(statements)} Who is the {select}? Return the name only.",
            answer,
            "normalized",
        )
        nums = rng.sample(range(1, 22), 5)
        code, answer = [
            ("sum(x % 3 for x in a)", sum(x % 3 for x in nums)),
            ("a[-2] + a[1]", nums[-2] + nums[1]),
            ("len([x for x in a if x % 2])", sum(x % 2 for x in nums)),
            ("sum(a[1:4:2])", sum(nums[1:4:2])),
        ][v]
        put(
            2,
            f"What integer does this Python 3 snippet print? Return only the number.\na = {nums}\nprint({code})",
            answer,
        )
        records = dict(zip(rng.sample(names, 6), rng.sample(range(100, 999), 6), strict=True))
        who = rng.choice(list(records))
        table = "\n".join(f"{key},{value}" for key, value in records.items())
        put(
            3,
            f"Find the order for {who} in this CSV. Reply only with its numeric ID.\nname,order_id\n{table}",
            records[who],
        )
        parts = rng.sample(words, 4)
        sep = ["-", "/", "|", "+"][v]
        instruction = [
            "in reverse order",
            "in alphabetical order",
            "in uppercase in the original order",
            "in the original order, skipping the first word",
        ][v]
        result = [parts[::-1], sorted(parts), [s.upper() for s in parts], parts[1:]][v]
        put(
            4,
            f"Join the following words {instruction} with '{sep}' and no spaces. Return only the result.\n{' '.join(parts)}",
            sep.join(result),
        )
        name = rng.choice(names)
        n = rng.randrange(12, 96)
        key = ["owner", "person", "buyer", "host"][v]
        put(
            5,
            f'The {key} is {name}. The count is {n}. Reply only with a JSON object with exactly two keys, "{key}" (string) and "count" (integer).',
            json.dumps({key: name, "count": n}, separators=(",", ":")),
            "json",
        )
        n, m = rng.sample(range(11, 99), 2)
        prompt = [
            f"¿Cuánto es {n} más {m}? Responde solo con el número.",
            f"Combien font {n} plus {m} ? Réponds uniquement par un nombre.",
            f"计算 {n} 加 {m}，只输出数字。",
            f"ما ناتج جمع {n} و{m}؟ اكتب العدد فقط بالأرقام الإنجليزية.",
        ][v]
        put(6, prompt, n + m)
        keys = rng.sample(range(1000, 9999), 24)
        people = rng.sample(names, len(keys))
        target = rng.randrange(1, 23)
        directory = " ".join(
            f"{k} uses locker {locker}." for k, locker in zip(people, keys, strict=True)
        )
        put(
            7,
            f"Use this directory to answer the question.\n{directory}\nWhich locker does {people[target]} use? Output only its four digits.",
            keys[target],
        )
        # Draw a replacement for a rare repeated prompt without changing earlier rounds.
        current = [normal(t.prompt) for t in tasks[-len(FAMILIES) :]]
        if any(p in seen for p in current):
            del tasks[-len(FAMILIES) :]
            continue
        seen.update(current)
    return tasks


def paired(reference, other, cases):
    """Count regressions even when unrelated gains leave aggregate accuracy unchanged."""
    if len(reference) != len(cases) or len(other) != len(cases):
        raise ValueError("Incomplete scores cannot be compared")
    lost = [
        i
        for i, (a, b) in enumerate(zip(reference, other, strict=True))
        if a["passed"] and not b["passed"]
    ]
    gained = [
        i
        for i, (a, b) in enumerate(zip(reference, other, strict=True))
        if not a["passed"] and b["passed"]
    ]
    n = len(lost) + len(gained)
    tail = sum(math.comb(n, k) for k in range(len(lost), n + 1)) / 2**n if n else 1.0
    return dict(
        losses=lost,
        gains=gained,
        delta=sum(t["passed"] for t in other) - sum(t["passed"] for t in reference),
        one_sided_p=tail,
    )
