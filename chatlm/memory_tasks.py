"""Harder, context-dependent memory drills for Milltron.

The earlier "remember my name" examples reused a small pool of names and
preferences, which lets a small model memorize likely answers instead of
actually copying from the conversation.  These drills generate fresh names and
words, place random Q&A turns between the fact and the question, and mix
multi-fact / name-change cases.  A model can only solve them by reading the
context.
"""

from __future__ import annotations

import random
import string
from typing import Sequence

from .synthetic import (
    DIVERSE_NAMES,
    DIVERSE_PREFERENCE_CATEGORIES,
    msg,
    qa_conv,
)

# Values used by the memory holdout checks.  They must never be generated into
# the training stream.
HELDOUT_NAMES = frozenset(
    {
        "Xavier",
        "Priya",
        "Mateo",
        "Thalia",
        "Ronan",
        "Saoirse",
        "Idris",
        "Keiko",
        "Elara",
        "Noor",
        "Zephyr",
        "Ambrose",
        "Linnea",
        "Tobias",
        "Zinnia",
        "Gideon",
        "Marisol",
    }
)
HELDOUT_VALUES = frozenset(
    {
        "teal",
        "lasagna",
        "kayaking",
        "olives",
        "cerulean",
        "ratatouille",
        "fencing",
        "coriander",
        "lantern",
        "chartreuse",
        "baklava",
        "orienteering",
        "pickles",
        "saffron",
        "falconry",
    }
)

_ONSETS = [
    "Al", "Ar", "Bel", "Bran", "Bri", "Cal", "Cor", "Dain", "El", "Fen",
    "Gal", "Har", "Is", "Jor", "Kael", "Lor", "Mar", "Ner", "Or", "Per",
    "Quin", "Ral", "Sael", "Tor", "Ul", "Val", "Wen", "Xan", "Yar", "Zel",
    "Ced", "Dalen", "Eir", "Fara", "Gwen", "Hel", "Ith", "Juna", "Kira",
    "Lys", "Mirai", "Nilo", "Orin", "Pia", "Rhea", "Soren", "Talin", "Vera",
    "Wynn", "Yara", "Zora", "Bren", "Caro", "Dara", "Eno", "Fio", "Gia",
    "Hale", "Ivo", "Jace", "Kori", "Lane", "Miro", "Nova", "Oren", "Ravi",
    "Sena", "Toma", "Vio", "Yuki", "Zane",
]
_SUFFIXES = [
    "a", "an", "en", "ia", "o", "ie", "is", "on", "elle", "ander", "ina",
    "ita", "ora", "ius", "yn", "ah", "ey", "ric", "son", "ton", "ley",
    "na", "ne", "ra", "ro", "la", "li", "dor", "mir", "nor", "val", "ren",
    "lith", "wen", "ara", "essa", "eth", "iel", "on", "ys",
]
_MIDDLES = [
    "a", "e", "i", "o", "ia", "ara", "ora", "eli", "ani", "ena", "ova",
    "ira", "ula", "ys", "iel", "or", "an", "en", "ari", "onia", "elle",
]

_ALPHABET = string.ascii_lowercase
_VOWELS = "aeiou"


def build_name_pool(
    count: int, seed: int, excluded: frozenset[str] = HELDOUT_NAMES
) -> list[str]:
    """Real-ish names, mostly generated, excluding all evaluation names."""

    rng = random.Random(seed)
    fixed_exclusions = set(excluded) | {"Milltron", "Lumi"}
    names: list[str] = []
    seen: set[str] = set()
    for name in DIVERSE_NAMES:
        if name not in fixed_exclusions and name not in seen:
            names.append(name)
            seen.add(name)
    rng.shuffle(names)
    attempts = 0
    while len(names) < count:
        attempts += 1
        if attempts > count * 200:
            raise RuntimeError("could not generate enough unique names")
        candidate = rng.choice(_ONSETS) + rng.choice(_SUFFIXES)
        if rng.random() < 0.4:
            candidate = rng.choice(_ONSETS) + rng.choice(_MIDDLES) + rng.choice(_SUFFIXES)
        if not (4 <= len(candidate) <= 15):
            continue
        if candidate in fixed_exclusions or candidate in seen:
            continue
        names.append(candidate)
        seen.add(candidate)
    return names[:count]


def _word(rng: random.Random) -> str:
    while True:
        word = rng.choice(_ONSETS).lower() + rng.choice(_SUFFIXES) + rng.choice(
            ["", "a", "en", "or", "is"]
        )
        if 4 <= len(word) <= 12 and word not in HELDOUT_VALUES:
            return word


def _random_letters(rng: random.Random, length: int) -> str:
    chars = []
    for _ in range(length):
        if rng.random() < 0.32:
            chars.append(rng.choice(_VOWELS))
        else:
            chars.append(rng.choice(_ALPHABET))
    return "".join(chars)


def build_random_name_pool(
    count: int, seed: int, excluded: frozenset[str] = HELDOUT_NAMES
) -> list[str]:
    """Unpredictable name-like strings; copying, not name priors, is required."""

    rng = random.Random(seed)
    names: list[str] = []
    seen: set[str] = set(excluded) | {"Milltron", "Lumi"}
    while len(names) < count:
        raw = _random_letters(rng, rng.randint(5, 10))
        name = raw[0].upper() + raw[1:]
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def build_random_word_pool(
    count: int, seed: int, excluded: frozenset[str] = HELDOUT_VALUES
) -> list[str]:
    rng = random.Random(seed)
    words: list[str] = []
    seen: set[str] = set(excluded) | {"milltron", "lumi"}
    while len(words) < count:
        word = _random_letters(rng, rng.randint(4, 9))
        if word not in seen:
            seen.add(word)
            words.append(word)
    return words


def _preference_pools() -> list[dict]:
    """Filter held-out values out of the broad preference word lists."""

    pools = []
    for category in DIVERSE_PREFERENCE_CATEGORIES:
        values = [v for v in category["values"] if v.lower() not in HELDOUT_VALUES]
        pools.append({"label": category["label"], "values": values})
    return pools


PREFERENCE_POOLS = _preference_pools()


DISTRACTORS: list[tuple[str, str]] = [
    ("How are you?", "I'm doing well, thanks! How about you?"),
    ("What's the capital of France?", "The capital of France is Paris."),
    ("What's the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What's the capital of Italy?", "The capital of Italy is Rome."),
    ("What's the capital of Canada?", "The capital of Canada is Ottawa."),
    ("What's the capital of Germany?", "The capital of Germany is Berlin."),
    ("How many days are in a week?", "There are 7 days in a week."),
    ("How many months are in a year?", "There are 12 months in a year."),
    ("Which planet is called the Red Planet?", "Mars is called the Red Planet."),
    ("What do pandas eat?", "Pandas mainly eat bamboo."),
    ("How many legs does a spider have?", "A spider has 8 legs."),
    ("What is the largest ocean?", "The Pacific Ocean is the largest ocean."),
    ("What is the largest planet?", "Jupiter is the largest planet in our solar system."),
    ("What is the largest animal on Earth?", "The blue whale is the largest animal on Earth."),
    ("What is the fastest land animal?", "The cheetah is the fastest land animal."),
    ("What is the tallest animal?", "The giraffe is the tallest animal."),
    ("What is the chemical formula for water?", "The chemical formula for water is H2O."),
    ("At what temperature does water boil?", "At sea level, water boils at 100 degrees Celsius."),
    ("How many minutes are in an hour?", "There are 60 minutes in an hour."),
    ("How many hours are in a day?", "There are 24 hours in a day."),
    ("What is the currency of Japan?", "The currency of Japan is the yen."),
    ("What is 2 + 2?", "2 + 2 = 4."),
    ("What is 3 + 5?", "3 + 5 = 8."),
    ("What is 4 + 4?", "4 + 4 = 8."),
    ("What is 7 + 3?", "7 + 3 = 10."),
    ("What is 10 minus 4?", "10 - 4 = 6."),
    ("What is 5 times 3?", "5 * 3 = 15."),
    ("Tell me a fun fact.", "Octopuses have three hearts and blue blood."),
    ("What's the weather like?", "I don't know the weather. I can't see outside or go online."),
    ("Can you use the internet?", "No, I can't go online. I can only use what I learned during training."),
    ("You're welcome.", "Thank you!"),
    ("What did you do today?", "I spent the day waiting to chat with someone like you. How was your day?"),
    ("What do you like to do for fun?", "I like chatting with people and learning from text. What do you do for fun?"),
    ("Do you have feelings?", "I don't have real feelings. I can talk about emotions, but I don't experience them."),
    ("What can you do?", "I can have simple English conversations and answer easy questions. I'm still learning!"),
    ("I went to the park today.", "That sounds nice! Did you have fun?"),
    ("I watched a movie yesterday.", "What did you watch?"),
    ("I'm learning to cook.", "That's a useful skill! What do you like to make?"),
    ("I read a book yesterday.", "What kind of book was it?"),
]


def _distractor(rng: random.Random) -> list[dict[str, str]]:
    q, a = rng.choice(DISTRACTORS)
    return [msg("user", q), msg("assistant", a)]


def _distractor_count(rng: random.Random, long_bias: float = 0.18) -> int:
    if rng.random() < long_bias:
        return rng.randint(4, 8)
    return rng.choices([0, 1, 2, 3], weights=[0.28, 0.28, 0.25, 0.19])[0]


def _intro_name(rng: random.Random, name: str) -> tuple[str, str]:
    first = rng.choice(
        [
            f"Hi, my name is {name}.",
            f"My name is {name}.",
            f"I'm {name}.",
            f"Please call me {name}.",
            f"You can call me {name}.",
            f"My name's {name}.",
        ]
    )
    ack = rng.choice(
        [
            f"Nice to meet you, {name}! I'm Milltron.",
            f"Hi {name}! It's nice to meet you.",
            f"Hello {name}, I'm Milltron. It's nice to meet you!",
            f"Got it, {name}. Nice to meet you!",
            f"Thanks for telling me, {name}.",
        ]
    )
    return first, ack


def _ask_name(rng: random.Random) -> str:
    return rng.choice(
        [
            "What's my name?",
            "What is my name?",
            "Do you remember my name?",
            "What did I say my name was?",
            "What did I tell you my name was?",
            "Who am I?",
        ]
    )


def _answer_name(rng: random.Random, name: str) -> str:
    return rng.choice(
        [
            f"Your name is {name}.",
            f"You're {name}.",
            f"You told me your name is {name}.",
            f"Your name is {name}. I remember!",
        ]
    )


def _preference_fact(rng: random.Random) -> dict:
    pool = rng.choice(PREFERENCE_POOLS)
    label = pool["label"]
    value = rng.choice(pool["values"])
    mode = rng.choices(["favorite", "like", "dislike"], weights=[0.34, 0.44, 0.22])[0]
    if label == "animal" and mode == "favorite":
        mode = "like"
    if mode == "favorite":
        first = rng.choice(
            [
                f"My favorite {label} is {value}.",
                f"My favorite {label} is {value}.",
                f"I think my favorite {label} is {value}.",
            ]
        )
        ack = rng.choice(
            [
                f"Nice! I'll remember that your favorite {label} is {value}.",
                f"Got it. Your favorite {label} is {value}.",
                f"Thanks for telling me! I'll remember that you love {value}.",
            ]
        )
        question = rng.choice(
            [
                f"What's my favorite {label}?",
                f"Do you remember my favorite {label}?",
                f"What is my favorite {label}?",
            ]
        )
        answer = rng.choice(
            [
                f"Your favorite {label} is {value}.",
                f"You told me your favorite {label} is {value}.",
                f"Your favorite {label} is {value}!",
            ]
        )
    elif mode == "like":
        first = rng.choice(
            [f"I like {value}.", f"I really like {value}.", f"I love {value}."]
        )
        ack = rng.choice(
            [
                f"That's nice! I'll remember that you like {value}.",
                f"Got it. You like {value}!",
                f"I'll remember that you like {value}.",
            ]
        )
        question = rng.choice(
            [
                "What do I like?",
                "Do you remember what I like?",
                "What did I say I like?",
            ]
        )
        answer = rng.choice([f"You like {value}.", f"You told me you like {value}."])
    else:
        first = rng.choice(
            [f"I don't like {value}.", f"I really don't like {value}.", f"I dislike {value}."]
        )
        ack = rng.choice(
            [
                f"Okay, I'll remember that you don't like {value}.",
                f"Got it. You don't like {value}.",
                f"Thanks for telling me. I'll remember that you dislike {value}.",
            ]
        )
        question = rng.choice(
            [
                "What don't I like?",
                "Do you remember what I don't like?",
                "What do I dislike?",
            ]
        )
        answer = rng.choice(
            [f"You don't like {value}.", f"You told me you don't like {value}."]
        )
    return {
        "first": first,
        "ack": ack,
        "question": question,
        "answer": answer,
        "label": label,
        "value": value,
    }


def _name_drill(rng: random.Random, names: Sequence[str]) -> list[dict[str, str]]:
    name = rng.choice(names)
    first, ack = _intro_name(rng, name)
    pairs: list[tuple[str, str]] = [(first, ack)]
    for _ in range(_distractor_count(rng)):
        q, a = rng.choice(DISTRACTORS)
        pairs.append((q, a))
    pairs.append((_ask_name(rng), _answer_name(rng, name)))
    return qa_conv(pairs)


def _preference_drill(rng: random.Random, names: Sequence[str]) -> list[dict[str, str]]:
    fact = _preference_fact(rng)
    pairs: list[tuple[str, str]] = [(fact["first"], fact["ack"])]
    for _ in range(_distractor_count(rng)):
        q, a = rng.choice(DISTRACTORS)
        pairs.append((q, a))
    pairs.append((fact["question"], fact["answer"]))
    return qa_conv(pairs)


def _multi_fact_drill(rng: random.Random, names: Sequence[str]) -> list[dict[str, str]]:
    name = rng.choice(names)
    pool = rng.choice([p for p in PREFERENCE_POOLS if p["label"] != "animal"])
    label = pool["label"]
    value = rng.choice(pool["values"])
    first, ack = _intro_name(rng, name)
    pairs: list[tuple[str, str]] = [(first, ack)]
    pairs.append(
        (
            f"My favorite {label} is {value}.",
            f"Got it. Your favorite {label} is {value}.",
        )
    )
    for _ in range(rng.choices([0, 1, 2, 3], weights=[0.25, 0.3, 0.3, 0.15])[0]):
        q, a = rng.choice(DISTRACTORS)
        pairs.append((q, a))
    pairs.append(
        (
            rng.choice(["What's my name?", "What is my name?", "Who am I?"]),
            _answer_name(rng, name),
        )
    )
    pairs.append(
        (
            rng.choice(
                [
                    f"What's my favorite {label}?",
                    f"Do you remember my favorite {label}?",
                ]
            ),
            f"Your favorite {label} is {value}.",
        )
    )
    return qa_conv(pairs)


def _word_drill(rng: random.Random, names: Sequence[str]) -> list[dict[str, str]]:
    word = _word(rng)
    first = rng.choice(
        [f"Remember this word: {word}.", f"Please remember the word: {word}."]
    )
    pairs: list[tuple[str, str]] = [
        (first, rng.choice([f"Okay, I'll remember {word}.", f"Got it: {word}."]))
    ]
    for _ in range(_distractor_count(rng, long_bias=0.2)):
        q, a = rng.choice(DISTRACTORS)
        pairs.append((q, a))
    pairs.append(
        (
            rng.choice(
                [
                    "What word did I ask you to remember?",
                    "What was the word I asked you to remember?",
                ]
            ),
            rng.choice([f"The word was {word}.", f"You asked me to remember {word}."]),
        )
    )
    return qa_conv(pairs)


def _name_change_drill(rng: random.Random, names: Sequence[str]) -> list[dict[str, str]]:
    first_name, new_name = rng.sample(list(names), 2)
    first, ack = _intro_name(rng, first_name)
    pairs: list[tuple[str, str]] = [(first, ack)]
    for _ in range(rng.choices([0, 1, 2], weights=[0.2, 0.45, 0.35])[0]):
        q, a = rng.choice(DISTRACTORS)
        pairs.append((q, a))
    pairs.append(
        (
            rng.choice(
                [
                    f"Actually, please call me {new_name}.",
                    f"Please call me {new_name} instead.",
                    f"I'd rather be called {new_name}.",
                ]
            ),
            rng.choice(
                [f"Got it, {new_name}. I'll call you {new_name} from now on.", f"Okay, {new_name}!"]
            ),
        )
    )
    for _ in range(rng.choices([0, 1, 2], weights=[0.2, 0.45, 0.35])[0]):
        q, a = rng.choice(DISTRACTORS)
        pairs.append((q, a))
    pairs.append((_ask_name(rng), _answer_name(rng, new_name)))
    return qa_conv(pairs)


def generate_memory_examples(
    count: int,
    seed: int,
    names: Sequence[str],
    start_index: int = 0,
) -> list[dict]:
    """Generate context-dependent memory dialogues.

    Weights favour immediate name/preference recall and add delayed,
    multi-fact, word-copy and name-change cases.
    """

    rng = random.Random(seed)
    examples: list[dict] = []
    for i in range(start_index, start_index + count):
        kind = rng.choices(
            ["name", "preference", "multi_fact", "word", "name_change"],
            weights=[0.34, 0.30, 0.14, 0.12, 0.10],
        )[0]
        if kind == "name":
            messages = _name_drill(rng, names)
        elif kind == "preference":
            messages = _preference_drill(rng, names)
        elif kind == "multi_fact":
            messages = _multi_fact_drill(rng, names)
        elif kind == "word":
            messages = _word_drill(rng, names)
        else:
            messages = _name_change_drill(rng, names)
        examples.append(
            {
                "id": f"memory-{seed}-{i:07d}",
                "source": "memory-curriculum",
                "kind": kind,
                "messages": messages,
            }
        )
    return examples


# ---------------------------------------------------------------------------
# Copy-first curriculum with unpredictable strings
# ---------------------------------------------------------------------------


def _pick_name(
    rng: random.Random,
    names: Sequence[str],
    natural_names: Sequence[str] | None = None,
) -> str:
    if natural_names and rng.random() < 0.12:
        return rng.choice(list(natural_names))
    return rng.choice(list(names))


def _copy_preference_fact(
    rng: random.Random,
    words: Sequence[str],
    natural_pools: Sequence[dict] | None = None,
) -> dict:
    """A preference statement whose value is usually an unpredictable string."""

    use_natural = bool(natural_pools) and rng.random() < 0.25
    if use_natural:
        pool = rng.choice(list(natural_pools))
        label = pool["label"]
        value = rng.choice(pool["values"])
        mode = rng.choices(["favorite", "like", "dislike"], weights=[0.34, 0.44, 0.22])[0]
        if label == "animal" and mode == "favorite":
            mode = "like"
    else:
        label = rng.choice(["color", "food", "hobby", "drink", "sport", "subject", "movie genre"])
        value = rng.choice(list(words))
        mode = rng.choices(["favorite", "like", "dislike"], weights=[0.34, 0.44, 0.22])[0]

    if mode == "favorite":
        first = rng.choice(
            [f"My favorite {label} is {value}.", f"My favorite {label} is {value}."]
        )
        ack = rng.choice(
            [
                f"Got it. Your favorite {label} is {value}.",
                f"Nice! I'll remember that your favorite {label} is {value}.",
            ]
        )
        question = f"What's my favorite {label}?"
        answer = rng.choice(
            [f"Your favorite {label} is {value}.", f"{value}.", f"You told me {value}."]
        )
    elif mode == "like":
        first = rng.choice([f"I like {value}.", f"I really like {value}."])
        ack = rng.choice([f"Got it. You like {value}.", f"I'll remember that you like {value}."])
        question = rng.choice(["What do I like?", "What did I say I like?"])
        answer = rng.choice([f"You like {value}.", f"{value}.", f"You told me {value}."])
    else:
        first = rng.choice([f"I don't like {value}.", f"I dislike {value}."])
        ack = rng.choice(
            [f"Got it. You don't like {value}.", f"I'll remember that you dislike {value}."]
        )
        question = rng.choice(["What don't I like?", "What do I dislike?"])
        answer = rng.choice([f"You don't like {value}.", f"{value}."])
    return {
        "first": first,
        "ack": ack,
        "question": question,
        "answer": answer,
        "label": label,
        "value": value,
        "mode": mode,
    }


def _copy_name_drill(
    rng: random.Random,
    names: Sequence[str],
    natural_names: Sequence[str] | None,
) -> list[dict[str, str]]:
    name = _pick_name(rng, names, natural_names)
    first, ack = _intro_name(rng, name)
    pairs: list[tuple[str, str]] = [(first, ack)]
    for _ in range(_distractor_count(rng)):
        pairs.append(rng.choice(DISTRACTORS))
    answer = rng.choice([_answer_name(rng, name), f"{name}.", f"{name}!"])
    pairs.append((_ask_name(rng), answer))
    return qa_conv(pairs)


def _copy_preference_drill(
    rng: random.Random,
    words: Sequence[str],
    natural_pools: Sequence[dict] | None,
) -> list[dict[str, str]]:
    fact = _copy_preference_fact(rng, words, natural_pools)
    pairs: list[tuple[str, str]] = [(fact["first"], fact["ack"])]
    for _ in range(_distractor_count(rng)):
        pairs.append(rng.choice(DISTRACTORS))
    pairs.append((fact["question"], fact["answer"]))
    return qa_conv(pairs)


def _copy_word_drill(
    rng: random.Random, words: Sequence[str]
) -> list[dict[str, str]]:
    word = rng.choice(list(words))
    pairs: list[tuple[str, str]] = [
        (
            rng.choice([f"Remember this word: {word}.", f"Please remember: {word}."]),
            rng.choice([f"Got it: {word}.", f"Okay, I'll remember {word}."]),
        )
    ]
    for _ in range(_distractor_count(rng, long_bias=0.2)):
        pairs.append(rng.choice(DISTRACTORS))
    pairs.append(
        (
            rng.choice(["What word did I ask you to remember?", "What was the word?"]),
            rng.choice([f"{word}.", f"The word was {word}."]),
        )
    )
    return qa_conv(pairs)


def _copy_same_turn_drill(
    rng: random.Random,
    names: Sequence[str],
    words: Sequence[str],
    natural_names: Sequence[str] | None,
    natural_pools: Sequence[dict] | None,
) -> list[dict[str, str]]:
    if rng.random() < 0.42:
        name = _pick_name(rng, names, natural_names)
        first, ack = _intro_name(rng, name)
        question = _ask_name(rng)
        answer = rng.choice([_answer_name(rng, name), f"{name}.", f"{name}!"])
        return qa_conv([(f"{first} {question}", answer)])
    fact = _copy_preference_fact(rng, words, natural_pools)
    return qa_conv([(f"{fact['first']} {fact['question']}", fact["answer"])])


def _copy_direct_drill(
    rng: random.Random,
    names: Sequence[str],
    words: Sequence[str],
    natural_names: Sequence[str] | None,
) -> list[dict[str, str]]:
    if rng.random() < 0.5:
        value = _pick_name(rng, names, natural_names)
        first = rng.choice([f"Repeat after me: {value}.", f"Say this name: {value}.", f"Copy this name: {value}."])
        answer = value + "."
    else:
        value = rng.choice(list(words))
        first = rng.choice([f"Repeat this word: {value}.", f"Say this word: {value}.", f"Copy this word: {value}."])
        answer = value + "."
    pairs: list[tuple[str, str]] = [(first, answer)]
    # A delayed repeat, so the task is not only local copying.
    if rng.random() < 0.45:
        pairs.append(rng.choice(DISTRACTORS))
        pairs.append(
            (rng.choice(["What did I ask you to repeat?", "Say it again:"]), answer)
        )
    return qa_conv(pairs)


def _copy_multi_fact_drill(
    rng: random.Random,
    names: Sequence[str],
    words: Sequence[str],
    natural_names: Sequence[str] | None,
    natural_pools: Sequence[dict] | None,
) -> list[dict[str, str]]:
    name = _pick_name(rng, names, natural_names)
    fact = _copy_preference_fact(rng, words, natural_pools)
    first, ack = _intro_name(rng, name)
    pairs: list[tuple[str, str]] = [
        (first, ack),
        (fact["first"], fact["ack"]),
    ]
    for _ in range(rng.choices([0, 1, 2, 3], weights=[0.25, 0.3, 0.3, 0.15])[0]):
        pairs.append(rng.choice(DISTRACTORS))
    pairs.append((_ask_name(rng), rng.choice([_answer_name(rng, name), f"{name}.", f"{name}!"])))
    pairs.append((fact["question"], fact["answer"]))
    return qa_conv(pairs)


def generate_copy_examples(
    count: int,
    seed: int,
    names: Sequence[str],
    words: Sequence[str],
    natural_names: Sequence[str] | None = None,
    natural_pools: Sequence[dict] | None = None,
    start_index: int = 0,
) -> list[dict]:
    """Generate a copy-first curriculum using unpredictable names/words."""

    rng = random.Random(seed)
    if not names or not words:
        raise ValueError("names and words pools must not be empty")
    examples: list[dict] = []
    for i in range(start_index, start_index + count):
        kind = rng.choices(
            [
                "direct_copy",
                "same_turn",
                "name",
                "preference",
                "word",
                "multi_fact",
                "name_change",
            ],
            weights=[0.14, 0.10, 0.27, 0.24, 0.08, 0.09, 0.08],
        )[0]
        if kind == "direct_copy":
            messages = _copy_direct_drill(rng, names, words, natural_names)
        elif kind == "same_turn":
            messages = _copy_same_turn_drill(
                rng, names, words, natural_names, natural_pools
            )
        elif kind == "name":
            messages = _copy_name_drill(rng, names, natural_names)
        elif kind == "preference":
            messages = _copy_preference_drill(rng, words, natural_pools)
        elif kind == "word":
            messages = _copy_word_drill(rng, words)
        elif kind == "multi_fact":
            messages = _copy_multi_fact_drill(
                rng, names, words, natural_names, natural_pools
            )
        else:
            messages = _name_change_drill(rng, names)
        examples.append(
            {
                "id": f"copy-{seed}-{i:07d}",
                "source": "copy-curriculum",
                "kind": kind,
                "messages": messages,
            }
        )
    return examples
