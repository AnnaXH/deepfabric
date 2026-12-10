"""Smoke-test exact topic allocation and completed-checkpoint resume with a real provider.

Run from a source checkout, with the provider's credentials already configured:
    uv run python tools/smoke_test_topic_generation.py \
        --provider openai --model YOUR_MODEL --output-dir /tmp/deepfabric-smoke

Makes real generation requests for five samples across two saved topics. The output
folder must not exist; it is retained for inspection on success or failure. Provider
retries may make more than five API calls. Completed resume is guarded against any
new sample generation. This does not test interrupted or partial-checkpoint resume.
"""
# ruff: noqa: E402 - source-checkout bootstrap must precede DeepFabric imports

import argparse
import asyncio
import json
import sys

from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepfabric import DataSetGenerator, Tree
from deepfabric.checkpoint import read_jsonl, validate_checkpoint
from deepfabric.constants import (
    CHECKPOINT_FAILURES_SUFFIX,
    CHECKPOINT_METADATA_SUFFIX,
    CHECKPOINT_SAMPLES_SUFFIX,
)

TARGET = 5
BATCH_SIZE = 2


def checkpoint_state(checkpoint_dir: Path, metadata_path: Path) -> dict:
    """Capture checkpoint contents, excluding values a rewrite legitimately changes.

    Samples and failures are append-only, so they compare byte for byte. Metadata is
    rewritten whenever accounting is persisted: its timestamp and accounting differ by
    design, and completed slots are serialized from a set, so only membership is
    meaningful. Resume reads those slots back into a set.
    """
    state: dict = {}
    for path in checkpoint_dir.iterdir():
        if not path.is_file():
            continue
        if path == metadata_path:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            metadata.pop("created_at", None)
            metadata.pop("token_accounting", None)
            metadata["completed"] = sorted(map(tuple, metadata["completed"]))
            state[path] = metadata
        else:
            state[path] = path.read_bytes()
    return state


def require(condition: bool, message: str) -> None:
    """Fail the smoke test even if Python assertions are disabled."""
    if not condition:
        raise RuntimeError(message)


async def run_smoke(args: argparse.Namespace) -> None:
    """Generate through the real provider, inspect persisted slots, then resume offline."""
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    topics_file = output_dir / "topics.jsonl"
    saved_topics = [
        {"path": ["Python fundamentals", "Lists"]},
        {"path": ["Python fundamentals", "Dictionaries"]},
    ]
    topics_file.write_text(
        "".join(json.dumps(topic) + "\n" for topic in saved_topics), encoding="utf-8"
    )
    options = {"provider": args.provider, "model_name": args.model}
    if args.base_url:
        options["base_url"] = args.base_url
    tree = Tree(topic_prompt="Python fundamentals", **options)
    tree.from_dict_list(read_jsonl(topics_file))
    topics = tree.get_unique_topics()
    checkpoint_dir = output_dir / "checkpoints"
    generator_options = {
        **options,
        "generation_system_prompt": "Generate a concise, correct Python question and answer.",
        "conversation_type": "basic",
        "checkpoint_interval": 1,
        "checkpoint_path": str(checkpoint_dir),
        "output_save_as": str(output_dir / "samples.jsonl"),
        "topics_file": str(topics_file),
    }
    engine = DataSetGenerator(**generator_options)
    print(f"Generating {TARGET} samples across two topics; artifacts: {output_dir}")
    dataset = await engine.create_data_async(
        num_samples=TARGET, batch_size=BATCH_SIZE, topic_model=tree
    )
    metadata_path = checkpoint_dir / ("samples" + CHECKPOINT_METADATA_SUFFIX)
    samples_path = checkpoint_dir / ("samples" + CHECKPOINT_SAMPLES_SUFFIX)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    failures_path = checkpoint_dir / ("samples" + CHECKPOINT_FAILURES_SUFFIX)
    validate_checkpoint(metadata, samples_path, failures_path)
    require(
        len(dataset) == TARGET and metadata["total_failures"] == 0,
        f"Expected {TARGET} successes; got {len(dataset)} rows and "
        f"{metadata['total_failures']} terminal failures. Inspect {checkpoint_dir}.",
    )
    quotas = {topics[0].uuid: 3, topics[1].uuid: 2}
    require(metadata["plan"]["target"] == TARGET, "Target was rounded or changed")
    require(
        Counter(uuid for uuid, _ in metadata["sample_slots"]) == quotas,
        "Persisted successful rows do not have the expected 3/2 topic split",
    )
    expected_slots = {(uuid, ordinal) for uuid, quota in quotas.items() for ordinal in range(quota)}
    require(
        {tuple(slot) for slot in metadata["sample_slots"]} == expected_slots,
        "Missing or duplicate successful slots",
    )
    rows = dataset.to_list()
    for row in rows:
        messages = row.get("messages", [])
        require(
            all(
                any(m.get("role") == role and m.get("content") for m in messages)
                for role in ("user", "assistant")
            ),
            "Generated row lacks a nonempty user/assistant conversation",
        )
    dataset.to_json(str(output_dir / "samples.jsonl"))
    before = checkpoint_state(checkpoint_dir, metadata_path)
    resumed = DataSetGenerator(**generator_options)
    require(resumed.load_checkpoint(), "Could not load the completed checkpoint")
    # The first run above uses real requests. Only resume is guarded: any attempt
    # to generate another sample fails the test before it can contact the provider.
    with patch.object(
        resumed, "_generate_sample_outcome", side_effect=AssertionError("Unexpected resume request")
    ) as generation:
        restored = await resumed.create_data_async(
            num_samples=TARGET, batch_size=BATCH_SIZE, topic_model=tree
        )
        require(generation.call_count == 0, "Completed resume attempted new sample generation")
    require(restored.to_list() == rows, "Completed resume changed the dataset rows or order")
    require(
        checkpoint_state(checkpoint_dir, metadata_path) == before,
        "Completed resume modified checkpoint contents",
    )
    print("PASS: exactly 5 valid rows, quotas 3/2, validated checkpoint, and zero-request resume.")


def main(argv=None) -> None:
    """Parse provider options and return a nonzero exit code on a smoke-test failure."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", help="Optional custom provider endpoint")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="New directory for retained artifacts"
    )
    args = parser.parse_args(argv)
    try:
        asyncio.run(run_smoke(args))
    except Exception as exc:  # noqa: BLE001 - user-facing command failure
        parser.exit(1, f"Smoke test failed: {exc}\n")


if __name__ == "__main__":
    main()
