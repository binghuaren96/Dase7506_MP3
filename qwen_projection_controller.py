"""Checked output projection before the shared-ledger fallback. All decisions use public observations."""

from collections import Counter
import json
import os
from pathlib import Path

from e2 import matches
from qwen_guarded_controller import GuardedController, has_match, missing_setup
from qwen_pool_agent import load_model
from qwen_repair import canonical_sql
from semantic_projection import header_action, heading, infer


class ProjectionController(GuardedController):
    def __init__(self, model):
        super().__init__(model)
        self.previously_seen_match = False
        self.checking_alignment = False
        self.checking_header = False
        self.finished_header = False
        self.metrics = Counter()

    def act(self, observation):
        action = self.next_action(observation)
        if action["tool"] == "submit" and (path := os.environ.get("MP3_PROJECTION_LOG")):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"id": observation["task"]["id"], **self.metrics}) + "\n")
        return action

    def next_action(self, observation):
        history = observation["history"]
        remaining = observation["remaining"]
        latest = history[-1] if history else None
        if self.checking_alignment:
            if matches(latest):
                self.metrics["row_accepted"] += 1
            sql = latest["sql"] if matches(latest) else observation["issue_sql"]
            return {"tool": "submit", "sql": sql}
        if latest and latest["tool"] == "check":
            self.previously_seen_match |= matches(latest)
            if remaining and not self.previously_seen_match:
                sql = infer(latest, observation)
                if sql:
                    key = canonical_sql(sql)
                    if all(canonical_sql(e["sql"]) != key for e in history if e["tool"] == "check"):
                        self.metrics["row_checks"] += 1
                        self.checking_alignment = True
                        return {"tool": "check", "sql": sql}
        if self.fallback is None:
            action = self.parent.act(observation)
            if action["tool"] != "submit":
                return action
            self.fallback = action
        if self.checking_header:
            self.checking_header = False
            if matches(latest):
                self.metrics["header_accepted"] += 1
                return {"tool": "submit", "sql": latest["sql"]}
        if not self.finished_header:
            heads = [heading(label) for label in observation["example"]["columns"]]
            action = header_action(history, remaining, self.fallback["sql"], heads)
            if action and action["tool"] == "schema":
                self.metrics["header_schema"] += 1
                return action
            self.finished_header = True
            if action:
                self.checking_header = action["tool"] == "check"
                self.metrics["header_checks" if self.checking_header else "header_reused"] += 1
                return action
        # A successful check from the guarded pool is handled by the base
        # controller. An earlier public match retains the original fallback.
        if self.candidates is None and (has_match(history) or remaining <= len(missing_setup(history))):
            return self.fallback
        return super().act(observation)


def create_agent(checkpoint=None):
    if checkpoint is not None:
        raise ValueError("Set MP3_ADAPTER_DIR in the environment")
    return ProjectionController(load_model())
