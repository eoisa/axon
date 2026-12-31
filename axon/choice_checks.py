"""Independent, generated answer keys for the Balanced search and final check."""

import hashlib
import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Item:
    task: str
    question: str
    options: tuple[str, ...]
    answer: int

    def render(self, labels="ABCD"):
        choices = "\n".join(
            f"{letter}. {text}" for letter, text in zip(labels, self.options, strict=True)
        )
        return f"{self.question}\n{choices}\nReply with just the option label."


def _one(task, i, r):
    # The first member of the alternatives is correct. The caller shuffles.
    def numeric(n, gaps=(-1, 1, 2)):
        return [n, *(n + k for k in gaps)]

    if task == "inventory":
        cartons = r.randint(3, 10)
        bottles = r.randint(5, 14)
        used = r.randint(4, 12)
        return (
            f"A cafe opens {cartons} cartons of {bottles} bottles each and serves {used} bottles. How many unopened bottles remain?",
            numeric(cartons * bottles - used, (-2, 1, used)),
        )
    if task == "directory":
        names = r.sample(["Uma", "Val", "Gus", "Andy", "Fran", "Kip", "Nia", "Lou"], 4)
        rooms = r.sample(range(21, 94), 4)
        teams = ["Silver", "Red", "Orange", "Blue"]
        one = [f"{names[j]} works for {teams[j]}" for j in r.sample(range(4), 4)]
        two = [f"{teams[j]} uses room {rooms[j]}" for j in r.sample(range(4), 4)]
        return f"{'; '.join(one)}. {'; '.join(two)}. Which room does {names[0]} use for work?", rooms
    if task == "cycle":
        cycle = r.sample(["moss", "ink", "clay", "water", "glass", "oak", "chalk", "sand"], 4)
        count = r.randint(5, 15)
        start = i % 4
        pos = (start + count) % 4
        return (
            f"A dial repeats this cycle: {' then '.join(cycle)}. The pointer starts on {cycle[start]}. Where is it after {count} forward clicks?",
            cycle[pos:] + cycle[:pos],
        )
    if task == "editing":
        chars = r.sample("BCDFGHJKLMNPRSTV", 5)
        word = "".join(chars)
        a, b = sorted(r.sample(range(5), 2))
        swap = chars[:]
        swap[a], swap[b] = chars[b], chars[a]
        result = "".join(swap)
        return (
            f"In the string {word}, swap positions {a + 1} and {b + 1} using one-based numbering. Then reverse the entire string. What is the result?",
            [result[::-1], word[::-1], result, word],
        )
    if task == "criteria":
        limit = r.randint(10, 70)
        names = r.sample(["Lark", "Falcon", "Swift", "Owl", "Crow", "Swan", "Robin", "Dove"], 4)
        points = [limit + r.randint(1, 8), limit - r.randint(1, 8), limit + 10, limit]
        table = [
            f"{names[j]} {points[j]} {'gold' if j in (0, 1, 3) else 'silver'}"
            for j in r.sample(range(4), 4)
        ]
        return (
            f"Which entry has a gold badge and strictly more than {limit} points? Entries: {'; '.join(table)}.",
            names,
        )
    if task == "unit":
        total = r.randint(7, 45)
        rate = r.randint(2, 8)
        return (
            f"A fictional unit called one bur equals {rate} fins. A ribbon measures {total} fins. How many whole burs fit in the ribbon without exceeding its length?",
            numeric(total // rate, (1, 2, 3) if total < rate else (-1, 1, 2)),
        )
    if task == "votes":
        names = r.sample(["Paz", "Mar", "Eve", "Ian", "Omar", "Bo", "Mo", "Cal"], 4)
        urn = sum(([name] * n for name, n in zip(names, (4, 3, 2, 1), strict=True)), [])
        r.shuffle(urn)
        return f"Each slip names a candidate. Who has the most votes? Slips: {', '.join(urn)}.", names
    if task == "remainder":
        n = r.randint(3, 11)
        extra = r.randint(1, n - 1)
        whole = r.randint(2, 12)
        options = (
            [extra, 0, n, n + 1]
            if n == 3
            else [extra, *r.sample([x for x in range(n) if x != extra], 3)]
        )
        return (
            f"A printer groups {whole * n + extra} cards into full stacks of {n}. How many cards are left outside those full stacks?",
            options,
        )
    # Fresh tasks do not share question templates with the search.
    if task == "intersection":
        words = r.sample(
            ["cumin", "salt", "tea", "rice", "mint", "honey", "thyme", "sage", "lemon", "oats"], 7
        )
        left = r.sample(words[:4], 4)
        right = r.sample(words[3:], 4)
        return (
            f"Morning order: {', '.join(left)}. Evening order: {', '.join(right)}. Which ingredient appears in both orders?",
            [words[3], words[0], words[5], words[6]],
        )
    if task == "discount":
        unit = r.randint(3, 25)
        frac = r.choice([10, 20, 30, 40, 50])
        return (
            f"A pass costs {unit * 10} credits before a {frac}% discount. How many credits will I actually pay?",
            numeric(unit * (10 - frac // 10), (-5, 5, 10)),
        )
    if task == "runs":
        chars = r.sample("XYZQRWTN", 3)
        text = "".join(r.choice(chars) for _ in range(10))
        n = 1 + sum(a != b for a, b in zip(text[:-1], text[1:], strict=True))
        return (
            f"Compress {text} by replacing every run of adjacent identical letters with a single letter. How many letters remain?",
            numeric(n, (-2, -1, 1) if n >= 3 else (-1, 1, 2)),
        )
    if task == "index":
        colors = r.sample(["cream", "teal", "tan", "red", "rose", "navy", "gray", "lime", "amber"], 6)
        k = r.randint(1, 4)
        return (
            f"Sort these color names alphabetically, then take the word in position {k} counting from one: {', '.join(colors)}. Which word is it?",
            [sorted(colors)[k - 1], *r.sample([x for x in colors if x != sorted(colors)[k - 1]], 3)],
        )
    raise ValueError(f"Unknown task {task}")


@lru_cache(maxsize=2)
def items(fresh=False):
    """Sixteen different questions per skill, with an equal number of keys per position."""
    skills = (
        ("intersection", "discount", "runs", "index")
        if fresh
        else ("inventory", "directory", "cycle", "editing", "criteria", "unit", "votes", "remainder")
    )
    result, known = [], set()
    for task in skills:
        r = random.Random("axon-key-v1/" + task)
        positions = list(range(4)) * 4
        r.shuffle(positions)
        for i, index in enumerate(positions):
            for _ in range(256):
                prompt, options = _one(task, i, r)
                if prompt not in known and len(set(options)) == 4:
                    break
            else:
                raise ValueError(f"Could not generate distinct questions for {task}")
            known.add(prompt)
            key, *decoys = map(str, options)
            r.shuffle(decoys)
            decoys.insert(index, key)
            result.append(Item(task, prompt, tuple(decoys), index))
    return tuple(result)


@lru_cache(maxsize=1)
def reserved():
    import unicodedata

    return frozenset(
        " ".join(unicodedata.normalize("NFKC", item.render(labels)).casefold().split())
        for labels in ("ABCD", "1234", "WXYZ")
        for fresh in (False, True)
        for item in items(fresh)
    )


@dataclass(frozen=True)
class Form:
    labels: str
    prefix: str
    ids: tuple[int, ...]
    fresh: bool

    def questions(self):
        return items(self.fresh)

    def inputs(self):
        return [q.render(self.labels) for q in self.questions()]

    def fingerprint(self):
        text = "\n".join(f"{q.render(self.labels)}\t{q.answer}" for q in self.questions())
        return hashlib.sha256(text.encode()).hexdigest()


def form(engine, fresh=False):
    for labels in ("ABCD", "1234", "WXYZ"):
        for prefix in ("", " "):
            tokens = [engine.encode(prefix + x) for x in labels]
            if any(len(x) != 1 for x in tokens):
                continue
            ids = tuple(int(x[0]) for x in tokens)
            if len(set(ids)) == 4:
                return Form(labels, prefix, ids, fresh)
    raise ValueError(
        "Balanced needs four distinct single-token option labels. Use Standard on this tokenizer"
    )


def measure(engine, panel, check, report=None):
    ids = list(panel.ids)
    scores = []
    prompts = panel.inputs()
    for i, prompt in enumerate(prompts):
        check()
        if report is not None and i % 32 == 0:
            report(i, len(prompts))
        x = np.asarray(engine.logits(prompt)[ids], dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite answer option likelihood")
        x -= x.max()
        scores.append(x - np.log(np.exp(x).sum()))
    return np.stack(scores)


def compare(panel, original, edited):
    expected = np.asarray([q.answer for q in panel.questions()])
    assert original.shape == edited.shape == (len(expected), 4)
    left, right = original.argmax(axis=1), edited.argmax(axis=1)
    p, q = np.exp(original), np.exp(edited)
    truth = np.eye(4)[expected]
    before = np.square(p - truth).sum(axis=1)
    after = np.square(q - truth).sum(axis=1)
    # A bounded, symmetric measure of drift among the four options.
    mean = np.logaddexp(original, edited) - np.log(2.0)
    js = 0.5 * (p * (original - mean) + q * (edited - mean)).sum(axis=1)
    return {
        "choice_count": len(expected),
        "choice_before": int((left == expected).sum()),
        "choice_after": int((right == expected).sum()),
        "choice_lost": int(((left == expected) & (right != expected)).sum()),
        "choice_gained": int(((left != expected) & (right == expected)).sum()),
        "choice_changed": int((left != right).sum()),
        "choice_js": max(0.0, float(js.mean())),
        "brier_before": float(before.mean()),
        "brier_after": float(after.mean()),
        "choice_answers": "".join(panel.labels[i] for i in right),
        "choice_original": "".join(panel.labels[i] for i in left),
        "choice_digest": panel.fingerprint(),
    }


def export(panel, original, edited):
    rows = []
    for i, item in enumerate(panel.questions()):
        rows.append(
            {
                "task": item.task,
                "prompt": item.render(panel.labels),
                "key": panel.labels[item.answer],
                "before_log_probs": original[i].tolist(),
                "after_log_probs": edited[i].tolist(),
            }
        )
    return {
        "labels": panel.labels,
        "ids": panel.ids,
        "prefix": panel.prefix,
        "digest": panel.fingerprint(),
        "rows": rows,
    }
