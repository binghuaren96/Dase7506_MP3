"""Build Qwen repair examples from only the official train split."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from mp3_sql.common import digest, load_bank, write_json, write_jsonl
from mp3_sql.environment import Episode, Tools, rollout
from e2 import parse_query
from frequency_repair import FrequencyRepairAgent
from qwen_repair import needs_model, prompt_data


SEED = 750608


def training_example(row, episode, target, context):
    if parse_query(target) is None:
        return None
    data = prompt_data(episode.observation())
    episode.step({"tool": "check", "sql": target})
    if not episode.trace[-1]["observation"]["matches_example"]:
        return None
    return {"id": row["id"], "context": context, "data": data, "target": target}


def fallback_episode(row, tools, prediction):
    episode = Episode(row, tools)
    for event in prediction["trace"][:-1]:
        episode.step({key: value for key, value in event.items() if key != "observation"})
        if episode.trace[-1] != event:
            raise ValueError("Nonreproducible train tool observation")
    if not needs_model(episode.observation()):
        return None
    if not any(event["tool"] == "schema" for event in episode.trace):
        episode.step({"tool": "schema"})
    return episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, manifest, folder = load_bank("train", args.data_dir)
    tools = Tools(folder, manifest, cache={})
    targets = {item["id"]: item["gold_sql"] for item in tools.library}
    if set(targets) != {row["id"] for row in rows}:
        raise ValueError("Training target IDs must match the official train bank")

    counts = Counter(row["db_id"] for row in rows)
    db_order = sorted(counts, key=lambda db: hashlib.sha256(f"{SEED}:{db}".encode()).digest())
    dev_dbs = set()
    dev_count = 0
    for db in db_order:
        dev_dbs.add(db)
        dev_count += counts[db]
        if dev_count >= len(rows) * 0.20:
            break

    def prepare(row):
        if row["db_id"] in dev_dbs:
            return []

        # The fit input must not depend on a retrieval donor from a held-out database.
        prediction = rollout(row, tools, FrequencyRepairAgent())
        examples = []
        draft = Episode(row, tools)
        draft.step({"tool": "check", "sql": row["issue_sql"]})
        draft.step({"tool": "schema"})
        target = targets[row["id"]]
        if target != row["issue_sql"]:
            example = training_example(row, draft, target, "draft")
            if example is not None:
                examples.append(example)
        fallback = fallback_episode(row, tools, prediction)
        if fallback is not None and not any(
            item.get("sql") == target for item in fallback.trace if item["tool"] == "check"
        ):
            example = training_example(row, fallback, target, "fallback")
            if example is not None and all(item["data"] != example["data"] for item in examples):
                examples.append(example)
        return examples

    with ThreadPoolExecutor(max_workers=4) as pool:
        examples = [item for items in pool.map(prepare, rows) for item in items]
    dev_ids = [row["id"] for row in rows if row["db_id"] in dev_dbs]
    if not examples or not set(dev_ids).isdisjoint(item["id"] for item in examples):
        raise ValueError("Training examples and internal development tasks must be disjoint")
    args.output.mkdir(parents=True, exist_ok=True)
    samples_path = args.output / "samples.jsonl"
    write_jsonl(samples_path, examples)
    provenance = {
        "split": "train", "seed": SEED, "partition_unit": "database",
        "train_sha256": digest(folder / "train.jsonl"),
        "train_memory_sha256": digest(folder / "train_memory.jsonl"),
        "manifest_sha256": digest(folder / "manifest.json"),
        "samples_sha256": digest(samples_path),
        "train_ids": [row["id"] for row in rows if row["id"] not in dev_ids],
        "dev_ids": dev_ids,
        "dev_databases": sorted(dev_dbs),
        "examples": dict(Counter(item["context"] for item in examples)),
        "source": "Official train-memory gold SQL and official public tool feedback on train only. "
                  "Fit fallbacks come from frequency_repair without retrieval. "
                  "Internal dev uses the unchanged official retrieve tool with the 87-point policy.",
    }
    write_json(args.output / "data-provenance.json", provenance)
    print(json.dumps({"fit_tasks": len(provenance["train_ids"]), "dev_tasks": len(dev_ids),
                      "examples": provenance["examples"]}), flush=True)


if __name__ == "__main__":
    main()
