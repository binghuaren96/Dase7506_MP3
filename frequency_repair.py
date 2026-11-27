"""Try a bounded COUNT ranking candidate for explicitly frequency-based questions."""

from itertools import islice
import re

from sqlglot import exp

from e2 import matches, parse_query
from e2_rules import simple_select
from early_stop import QUOTED_TEXT
from schema_retry import SchemaRetryAgent


FREQUENCY = re.compile(
    r"\b(?:most\s+(?:common|frequent(?:ly)?|popular|often)"
    r"|(?:most|greatest|highest|largest)\s+number\s+of)\b"
)
MAX_NEW_CHECKS = 2


def asks_for_frequency(question):
    return bool(FREQUENCY.search(QUOTED_TEXT.sub(" ", question.lower())))


def _count_key(query, order_item):
    if order_item is None:
        return None
    key = order_item.this
    if isinstance(key, exp.Count):
        return key
    if isinstance(key, exp.Column) and not key.table:
        aliases = [item.this for item in query.expressions
                   if isinstance(item, exp.Alias) and item.alias.casefold() == key.name.casefold()]
        if len(aliases) == 1 and isinstance(aliases[0], exp.Count):
            return key
    return None


def _projection(item):
    return item.this if isinstance(item, exp.Alias) else item


def frequency_candidate(query, expected_columns):
    """Preserve the input relation and row filters while repairing the ranking."""
    if not simple_select(query) or query.args.get("having") or query.args.get("offset"):
        return None
    group, limit, order = (query.args.get(part) for part in ("group", "limit", "order"))
    if limit is not None and (not isinstance(limit.expression, exp.Literal) or limit.expression.this != "1"):
        return None
    if order is not None and len(order.expressions) != 1:
        return None
    order_item = order.expressions[0] if order and order.expressions else None
    existing_count = _count_key(query, order_item)

    projections = query.expressions
    if expected_columns and len(projections) == expected_columns + 1:
        if group and isinstance(_projection(projections[-1]), exp.Count):
            projections = projections[:-1]
            if isinstance(existing_count, exp.Column):
                # ORDER BY must preserve the count expression if its alias is removed.
                if existing_count.name.casefold() == query.expressions[-1].alias.casefold():
                    existing_count = _projection(query.expressions[-1])
        else:
            return None
    if not expected_columns or len(projections) != expected_columns:
        return None
    if any(not isinstance(_projection(item), (exp.Column, exp.Count)) or _projection(item).is_star
           for item in projections):
        return None
    if (existing_count is not None and group and limit and order_item.args.get("desc")
            and len(projections) == len(query.expressions)):
        return None

    if group is None:
        source = query.args.get("from")
        if (len(projections) != 1 or not isinstance(_projection(projections[0]), exp.Column)
                or not isinstance(source.this if source else None, exp.Table)
                or query.args.get("joins") or query.args.get("distinct")):
            return None
        group = exp.Group(expressions=[_projection(projections[0]).copy()])
    elif not group.expressions or any(not isinstance(item, exp.Column) for item in group.expressions):
        return None

    edited = query.copy()
    edited.set("expressions", [item.copy() for item in projections])
    edited.set("group", group.copy())
    count = existing_count.copy() if existing_count is not None else exp.Count(this=exp.Star())
    edited.set("order", exp.Order(expressions=[exp.Ordered(this=count, desc=True, nulls_first=False)]))
    edited.set("limit", exp.Limit(expression=exp.Literal.number(1)))
    return edited.sql(dialect="sqlite")


def _candidate_sqls(chosen, checks, expected_columns):
    seen = set()
    parsed = []
    for sql in [chosen, *(event["sql"] for event in reversed(checks))]:
        query = parse_query(sql)
        if query is None:
            continue
        key = query.sql(dialect="sqlite", comments=False, normalize=True)
        if key not in seen:
            seen.add(key)
            parsed.append(query)
    for query in parsed:
        new_sql = frequency_candidate(query, expected_columns)
        new = parse_query(new_sql)
        if new is None:
            continue
        key = new.sql(dialect="sqlite", comments=False, normalize=True)
        if key not in seen:
            seen.add(key)
            yield new_sql


class FrequencyRepairAgent:
    def __init__(self):
        self.baseline = SchemaRetryAgent()
        self.candidates = None

    def act(self, observation):
        history = observation["history"]
        remaining = observation["remaining"]
        if self.candidates is None:
            action = self.baseline.act(observation)
            if (action["tool"] != "submit" or not remaining
                    or not asks_for_frequency(observation["task"]["question"])):
                return action
            checks = [event for event in history if event["tool"] == "check"]
            expected_columns = len(observation["example"].get("columns", []))
            chosen = parse_query(action["sql"])
            if any(event["sql"] == action["sql"] and matches(event) for event in checks):
                # A public match can be reconsidered only for the chosen SQL's own explicit conflict.
                if frequency_candidate(chosen, expected_columns) is None:
                    return action
                checks = []
            self.candidates = list(islice(_candidate_sqls(action["sql"], checks, expected_columns), MAX_NEW_CHECKS))
            self.original_choice = action
            self.retry_start = len(history)

        tried = history[self.retry_start:]
        if tried and matches(tried[-1]):
            return {"tool": "submit", "sql": tried[-1]["sql"]}
        if remaining and len(tried) < len(self.candidates):
            return {"tool": "check", "sql": self.candidates[len(tried)]}
        return self.original_choice


def create_agent(checkpoint=None):
    if checkpoint is not None:
        raise ValueError("Frequency repair does not use a checkpoint")
    return FrequencyRepairAgent()
