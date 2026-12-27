import json

from chatlm.memory_tasks import (
    HELDOUT_NAMES,
    HELDOUT_VALUES,
    PREFERENCE_POOLS,
    build_name_pool,
    generate_memory_examples,
)


def test_name_pool_is_large_unique_and_excludes_holdouts():
    names = build_name_pool(3000, seed=123)
    assert len(names) == 3000
    assert len(set(names)) == 3000
    assert HELDOUT_NAMES.isdisjoint(names)


def test_preference_pools_exclude_holdout_values():
    values = {v.lower() for pool in PREFERENCE_POOLS for v in pool["values"]}
    assert HELDOUT_VALUES.isdisjoint(values)


def test_generated_memory_examples_are_clean_alternating_dialogues():
    names = build_name_pool(2000, seed=55)
    examples = generate_memory_examples(400, seed=99, names=names)
    kinds = {e["kind"] for e in examples}
    assert {"name", "preference", "multi_fact", "word", "name_change"} <= kinds
    assert any(len(e["messages"]) >= 8 for e in examples)
    for example in examples:
        messages = example["messages"]
        assert len(messages) >= 4 and len(messages) % 2 == 0
        assert [m["role"] for m in messages] == [
            "user" if i % 2 == 0 else "assistant" for i in range(len(messages))
        ]
        assert all(m["content"].strip() for m in messages)
        text = json.dumps(example)
        assert "Lumi" not in text
        assert not any(v in text for v in HELDOUT_NAMES | HELDOUT_VALUES)
