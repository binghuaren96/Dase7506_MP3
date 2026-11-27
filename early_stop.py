"""Reopen E2's matched-draft early stop on a narrow, explicit SQL cue."""

from itertools import islice
import re

from sqlglot import exp

from e2 import RepairAgent, matches, parse_query
from e2_rules import simple_select


EXPLICIT_DISTINCT = re.compile(r"\b(?:distinct|unique)\b")
ASCENDING = re.compile(r"\b(?:ascending|in increasing order|from (?:lowest to highest|smallest to largest))\b")
DESCENDING = re.compile(r"\b(?:descending|in decreasing order|from (?:highest to lowest|largest to smallest))\b")
LIST_REQUEST = re.compile(r"^(?:please\s+)?(?:list|show|find|return|give me|what (?:are|is))\s+(.+)")
LIST_END = re.compile(r"\b(?:of|from|for|who|whose|where|with|that|which|when|by)\b")
QUOTED_TEXT = re.compile(r'''"[^"]*"|(?<!\w)'[^']*'(?!\w)''')


def sql_key(query):
    return query.sql(dialect="sqlite", comments=False, normalize=True)


def required_fields(text, count):
    request = LIST_REQUEST.match(text.strip())
    if count < 2 or request is None:
        return ()
    projection = LIST_END.split(request[1], maxsplit=1)[0]
    items = [tuple(re.findall(r"[a-z0-9]+", part.removeprefix("the ")))
             for item in re.split(r",|\band\b", projection) if (part := item.strip())]
    return tuple(items) if len(items) == count and all(items) else ()


def column_matches(column, field):
    label = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", column.name)
    words = tuple(re.findall(r"[a-z0-9]+", label.lower()))
    return words == field or (len(field) >= 2 and len(words) == len(field) + 1 and words[1:] == field)


def order_item(query):
    order = query.args.get("order")
    if order is not None and len(order.expressions) == 1 and isinstance(order.expressions[0], exp.Ordered):
        return order.expressions[0]
    return None


def early_stop_cues(draft, question):
    if not simple_select(draft):
        return {}
    text = QUOTED_TEXT.sub(" ", question.lower())
    cues = {}
    request = LIST_REQUEST.match(text.strip())
    projection = LIST_END.split(request[1], maxsplit=1)[0] if request else ""
    if EXPLICIT_DISTINCT.search(projection) and not draft.args.get("distinct") and not draft.args.get("group"):
        if all(isinstance(column, exp.Column) and not column.is_star for column in draft.expressions):
            cues["distinct"] = True
    asc, desc = bool(ASCENDING.search(text)), bool(DESCENDING.search(text))
    key = order_item(draft)
    if key is not None and asc != desc and bool(key.args.get("desc")) != desc:
        cues["order"] = desc
    columns = draft.expressions
    if all(isinstance(column, exp.Column) and not column.is_star for column in columns):
        fields = required_fields(text, len(columns))
        if fields and any(column_matches(col, field) for col in columns for field in fields):
            if not all(column_matches(col, field) for col, field in zip(columns, fields, strict=True)):
                cues["expressions"] = fields
    return cues


def supports_replacement(draft, candidate, cues):
    """Require one changed SQL clause and explicit evidence for that clause."""
    if not simple_select(candidate):
        return False
    diffs = [name for name in draft.args.keys() | candidate.args.keys()
             if draft.args.get(name) != candidate.args.get(name)]
    if len(diffs) != 1 or (clause := diffs[0]) not in cues:
        return False
    if clause == "distinct":
        distinct = candidate.args.get("distinct")
        return isinstance(distinct, exp.Distinct) and not distinct.args.get("on")
    if clause == "order":
        old, new = order_item(draft), order_item(candidate)
        if new is None or bool(new.args.get("desc")) != cues["order"]:
            return False
        if any(item.args.get("nulls_first") != (not bool(item.args.get("desc"))) for item in (old, new)):
            return False
        return old.this == new.this

    old, new = draft.expressions, candidate.expressions
    if len(old) != len(new) or not all(isinstance(col, exp.Column) and not col.is_star for col in new):
        return False
    old_keys, new_keys = {sql_key(col) for col in old}, {sql_key(col) for col in new}
    if len(old_keys) != len(old) or len(new_keys) != len(new) or len(new_keys - old_keys) > 1:
        return False
    for left, right, field in zip(old, new, cues[clause], strict=True):
        if sql_key(left) != sql_key(right) and (left.table != right.table or not column_matches(right, field)):
            return False
    return any(column_matches(right, field) and not column_matches(left, field)
               for left, right, field in zip(old, new, cues[clause], strict=True))


def unique_hints(draft, hints):
    seen = {draft.sql(dialect="sqlite", comments=False)}
    for sql in hints:
        query = parse_query(sql)
        if query is not None and (key := query.sql(dialect="sqlite", comments=False)) not in seen:
            seen.add(key)
            yield sql, query


class EarlyStopAgent:
    def __init__(self):
        self.baseline = RepairAgent("e2")
        self.reopened = False

    def act(self, observation):
        history = observation["history"]
        remaining = observation["remaining"]
        draft_sql = observation["issue_sql"]
        if not self.reopened:
            action = self.baseline.act(observation)
            if (len(history) != 1 or action != {"tool": "submit", "sql": draft_sql}
                    or not matches(history[0]) or remaining < 2):
                return action
            draft = parse_query(draft_sql)
            self.cues = early_stop_cues(draft, observation["task"]["question"])
            if not self.cues:
                return action
            self.reopened = True
            return {"tool": "repair_hint"}

        draft = parse_query(draft_sql)
        checked = {event["sql"]: event for event in history[2:]}
        for sql, query in islice(unique_hints(draft, history[1]["observation"]), 2):
            if sql not in checked and supports_replacement(draft, query, self.cues):
                # An unchecked eligible candidate prevents breaking a potential tie.
                return {"tool": "check", "sql": sql} if remaining else {"tool": "submit", "sql": draft_sql}
        confirmed = [sql for sql, event in checked.items() if matches(event)]
        return {"tool": "submit", "sql": confirmed[0] if len(confirmed) == 1 else draft_sql}


def create_agent(checkpoint=None):
    if checkpoint is not None:
        raise ValueError("The early-stop comparison does not use a checkpoint")
    return EarlyStopAgent()
