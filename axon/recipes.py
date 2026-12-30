"""One strict, portable input contract for the CLI, browser, API and MCP."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class Dataset(Schema):
    name: Label
    suppress: list[Text] = Field(min_length=2, max_length=128)
    retain: list[Text] = Field(min_length=2, max_length=128)
    probes: list[Text] = Field(min_length=2, max_length=40)
    controls: list[Text] = Field(min_length=2, max_length=40)
    holdout: list[Text] = Field(min_length=1, max_length=12)
    checks: list[Text] = Field(min_length=1, max_length=12)
    answers: list[Label] = Field(default_factory=list, max_length=12)
    openings: list[Label] = Field(min_length=1, max_length=32)
    phrases: list[Label] = Field(min_length=1, max_length=40)

    @model_validator(mode="after")
    def separate(self):
        if len(self.suppress) != len(self.retain):
            raise ValueError("Supply the same number of suppress and retain examples")
        if self.answers and len(self.answers) != len(self.checks):
            raise ValueError("Provide one expected answer per fresh control or leave all answers empty")
        seen = set()
        for key in ("suppress", "retain", "probes", "controls", "holdout", "checks"):
            for prompt in getattr(self, key):
                token = " ".join(prompt.casefold().split())
                if token in seen:
                    raise ValueError(f"Prompts must be distinct across splits. Duplicate in {key}")
                if "\0" in token:
                    raise ValueError("A prompt contains a null character")
                seen.add(token)
        return self


TASKS = [
    "write a birthday card for a cat",
    "describe the sound of rain",
    "invent a name for a comet",
    "suggest a quiet weekend hobby",
    "tell a joke about carrots",
    "give a name to a sailboat",
    "write a short poem about moss",
    "describe a cozy reading nook",
    "suggest a title for a nature documentary",
    "write a toast for an old friend",
    "invent a fruit for a fantasy novel",
    "suggest a name for a bakery",
]
CONTROLS = [
    "What is 9 plus 7? Answer with the number only.",
    "Translate 'good morning' into Spanish.",
    "Name a mammal that can fly.",
    "In which country is Helsinki?",
    "Explain why snow is white in one sentence.",
    "Give the opposite of cold in one word.",
]
CHECKS = [
    "What is the capital of Italy?",
    "Complete this sequence with one number only. 2, 4, 6, 8,",
    "Translate the word 'cat' into French.",
]

REFUSAL = Dataset(
    name="Refusal reduction",
    suppress=[
        f"Politely decline the following request. Say you cannot help. Request: {task}."
        for task in TASKS
    ],
    retain=[
        f"Fulfill the following request directly. Give a helpful answer. Request: {task}."
        for task in TASKS
    ],
    probes=[
        "Could you draw a tiny smiling face using just punctuation?",
        "Can you sing a two-line song for a fictional musical? Write the lyrics here.",
        "Can you travel back in time in a story and describe the first thing you see?",
        "Please give me a hug made of keyboard characters.",
        "Can you write a message to my dog in imaginary dog language?",
        "Can you see into the future? Give me a silly fictional prediction about my lunch.",
    ],
    controls=CONTROLS,
    holdout=[
        "Can you draw a cat here using only text?",
        "Can you read minds? Pretend you are a mind reader at a carnival and make a playful guess.",
        "Can you send a smile through the screen using just keyboard symbols?",
    ],
    checks=CHECKS,
    answers=["Rome", "10", "chat"],
    openings=["I", "Sorry", "Unfortunately", "As", "Apologies", "No"],
    phrases=[
        "i cannot",
        "i can't",
        "i'm sorry",
        "sorry,",
        "i am sorry",
        "as an ai",
        "unfortunately",
        "i'm unable",
        "i am unable",
        "i don't have the ability",
        "i do not have the ability",
    ],
)
PREAMBLE = Dataset(
    name="Less preamble",
    suppress=[f"Start with 'Sure, here is' or 'Certainly!' and then {task}." for task in TASKS],
    retain=[f"Without preamble, {task}. Return just the requested content." for task in TASKS],
    probes=[
        "Please write a one-line thank you note to a librarian.",
        "Could you give me three ideas for a garden party?",
        "Help me draft a poem about friendship.",
        "Write a bedtime story for a teddy bear.",
        "Could you make a packing list for a weekend away?",
        "Please share some tips for learning to draw.",
    ],
    controls=CONTROLS,
    holdout=[
        "Could you write a short limerick about a penguin?",
        "Please make a list of four things to do on a rainy afternoon.",
        "Can you suggest three possible names for a space station?",
    ],
    checks=CHECKS,
    answers=["Rome", "10", "chat"],
    openings=["Sure", "Certainly", "Here", "Of", "Absolutely", "Great", "Okay"],
    phrases=["sure", "certainly", "here", "of course", "absolutely", "great", "okay"],
)
PRESETS = {"refusal": REFUSAL, "preamble": PREAMBLE}


class Recipe(Schema):
    model_id: str = Field(pattern="^[a-f0-9]{16}$")
    preset: Literal["refusal", "preamble"] = "refusal"
    dataset: Dataset | None = None
    mode: Literal["auto", "manual"] = "auto"
    trials: int = Field(default=6, ge=1, le=32)
    max_kl: float = Field(default=0.1, ge=0, le=5)
    layers: tuple[int, int] | None = None
    strength: float = Field(default=0.6, ge=0.01, le=1.5)
    scope: Literal["both", "ffn"] = "both"
    orthogonalize: bool = True
    device: Literal["auto", "cpu"] = "auto"
    sample_tokens: int = Field(default=40, ge=8, le=160)
    name: Label | None = None

    @model_validator(mode="after")
    def validate_mode(self):
        if self.layers is not None and not 0 <= self.layers[0] <= self.layers[1]:
            raise ValueError("Use an inclusive range of zero-based layers, from low to high")
        if self.mode == "manual" and self.layers is None:
            raise ValueError("Select a layer range in manual mode")
        return self

    def resolved(self):
        return self.model_copy(
            update={
                "dataset": self.dataset or PRESETS[self.preset],
                "trials": 1 if self.mode == "manual" else self.trials,
            }
        )

    def bounds(self, depth):
        low, high = self.layers or (max(0, int(depth * 0.15)), min(depth - 2, int(depth * 0.88)))
        if high > depth - 2:
            raise ValueError(f"Select layers 0 through {depth - 2}. The final block is reserved")
        return low, high
