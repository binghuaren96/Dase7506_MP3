"""E2 repair policy and its two controlled ablations."""

import json
from pathlib import Path

from mp3_sql.sqlite_tool import validate_sql

from e2_rules import identifier_error, intent_edit, question_intent, schema_edit, simple_select


def parse_query(sql):
    if not isinstance(sql, str):
        return None
    try:
        return validate_sql(sql)
    except (ValueError, RecursionError):
        return None


def matches(event):
    return event["observation"]["ok"] and event["observation"]["matches_example"]


class RepairAgent:
    def __init__(self, mode):
        self.mode = mode
        self.candidates = None

    def build_candidates(self, draft_query, draft_edit, intent, draft_matches, problem, schema, hints):
        seen = {draft_query.sql(dialect="sqlite", comments=False)} if draft_query else set()
        candidates = []
        suggestions = list(hints)
        if self.mode != "a1":
            edits = [draft_edit, schema_edit(draft_query, problem, schema)]
            suggestions.extend(edit.sql(dialect="sqlite") for edit in edits if edit is not None)
        for sql in suggestions:
            query = parse_query(sql)
            if query is None:
                continue
            key = query.sql(dialect="sqlite", comments=False)
            if key in seen:
                continue
            seen.add(key)
            state, _ = intent_edit(query, intent)
            if not draft_matches or state == -1:
                candidates.append((state, sql))
        # Stable sort leaves the supplied hint order as the default ordering.
        candidates.sort(key=lambda pair: pair[0])
        return [sql for _, sql in candidates]

    def act(self, observation):
        draft = observation["issue_sql"]
        history = observation["history"]
        remaining = observation["remaining"]
        submit_draft = {"tool": "submit", "sql": draft}
        if not history:
            return {"tool": "check", "sql": draft} if remaining else submit_draft

        checked = [event for event in history[1:] if event["tool"] == "check"]
        for event in checked:
            if matches(event):
                return {"tool": "submit", "sql": event["sql"]}
        if not remaining and self.mode != "a2":
            return submit_draft

        if self.candidates is None:
            draft_matches = matches(history[0])
            intent = question_intent(observation["task"]["question"])
            draft_query = parse_query(draft)
            state, draft_edit = intent_edit(draft_query, intent)
            if draft_matches and state != 1:
                return submit_draft
            problem = identifier_error(history[0]["observation"]) if simple_select(draft_query) else None
            feedback = {event["tool"]: event["observation"] for event in history}
            if "repair_hint" not in feedback:
                return {"tool": "repair_hint"} if remaining else submit_draft
            if problem is not None and "schema" not in feedback:
                return {"tool": "schema"} if remaining else submit_draft

            self.candidates = self.build_candidates(
                draft_query, draft_edit, intent, draft_matches, problem,
                feedback.get("schema"), feedback["repair_hint"],
            )

        if self.mode == "a2":
            return {"tool": "submit", "sql": self.candidates[0]} if self.candidates else submit_draft
        checked_sql = {event["sql"] for event in checked}
        for sql in self.candidates:
            if sql not in checked_sql:
                return {"tool": "check", "sql": sql}
        return submit_draft


def create_agent(checkpoint=None):
    mode = "e2" if checkpoint is None else json.loads(Path(checkpoint).read_text(encoding="utf-8"))["mode"]
    if mode not in ("e2", "a1", "a2"):
        raise ValueError(f"Unsupported E2 experiment mode: {mode!r}")
    return RepairAgent(mode)
