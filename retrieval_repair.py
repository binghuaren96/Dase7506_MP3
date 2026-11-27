"""Transfer local SQL edits from retrieved training pairs onto checked SQL."""

from collections import Counter, defaultdict
from itertools import islice
import re

from sqlglot import exp

from e2 import matches, parse_query
from e2_rules import simple_select
from frequency_repair import FrequencyRepairAgent


CLAUSE_GROUPS = (
    ("expressions", "distinct"),
    ("where",),
    ("group", "having", "order", "limit"),
)
MAX_CHECKS = 2


def _slot(node):
    if isinstance(node, exp.Column):
        return ("column", node.name.casefold())
    if isinstance(node, exp.Literal):
        return ("literal", node.is_string, node.this)
    return None


def _bind(source, target, slots):
    """Match clause shapes and bind donor leaves to the current query's leaves."""
    if isinstance(source, (exp.Alias, exp.Paren)):
        return _bind(source.this, target, slots)
    if isinstance(target, (exp.Alias, exp.Paren)):
        return _bind(source, target.this, slots)
    if type(source) is not type(target):
        return False
    if isinstance(source, list):
        return len(source) == len(target) and all(
            _bind(left, right, slots) for left, right in zip(source, target)
        )
    if not isinstance(source, exp.Expression):
        return source == target
    key = _slot(source)
    if key is not None:
        if isinstance(source, exp.Literal) and source.is_string != target.is_string:
            return False
        previous = slots.setdefault(key, target)
        return previous == target
    return all(
        _bind(source.args.get(key), target.args.get(key), slots)
        for key in source.args.keys() | target.args.keys()
    )


def _clause(query, keys):
    return [query.args.get(key) for key in keys]


def _qualifiers_are_unambiguous(query):
    owners = defaultdict(set)
    for column in query.find_all(exp.Column):
        if column.table:
            owners[column.name.casefold()].add(column.table.casefold())
    return all(len(names) == 1 for names in owners.values())


def _replacement(node, slots):
    for child in node.walk():
        if (key := _slot(child)) is not None and key not in slots:
            return None
    return node.transform(lambda child: slots[_slot(child)].copy()
                          if _slot(child) is not None else child)


def _numbers(question):
    return set(re.findall(r"(?<![\w.])\d+(?!\w|\.\d)", question))


def _transfer(donor_draft, donor_fix, seed, expected_columns, shared_numbers):
    # SELECT aliases from the donor must not become names in the current query.
    for keys in CLAUSE_GROUPS:
        before, after, current = (_clause(query, keys) for query in (donor_draft, donor_fix, seed))
        if before == after:
            continue
        bindings = {}
        if not _bind(before, current, bindings):
            continue
        # Other clauses provide additional slots only when their shapes agree.
        for anchors in CLAUSE_GROUPS:
            if anchors == keys:
                continue
            trial = dict(bindings)
            if _bind(_clause(donor_draft, anchors), _clause(seed, anchors), trial):
                bindings = trial
        for number in shared_numbers:
            value = exp.Literal.number(number)
            bindings.setdefault(_slot(value), value)

        edited = seed.copy()
        for key, value in zip(keys, after, strict=True):
            if key == "expressions":
                projections = [_replacement(item.this if isinstance(item, exp.Alias) else item, bindings)
                               for item in value]
                if any(item is None or item.is_star for item in projections):
                    break
                edited.set(key, projections)
            elif value is None:
                edited.set(key, None)
            elif (replacement := _replacement(value, bindings)) is not None:
                edited.set(key, replacement)
            else:
                break
        else:
            if (len(edited.expressions) == expected_columns
                    and not any(item.is_star for item in edited.expressions)):
                yield edited


def _query_key(query):
    return query.sql(dialect="sqlite", comments=False, normalize=True)


def _unaliased(node):
    return node.this if isinstance(node, exp.Alias) else node


def _projection_template(donor_fix, seed, expected_columns):
    """Use the donor's output roles to select or reorder current expressions."""
    if expected_columns != len(donor_fix.expressions):
        return None
    roles = [type(_unaliased(item)) for item in donor_fix.expressions]
    if any(not issubclass(role, (exp.Column, exp.AggFunc)) for role in roles):
        return None

    projections = list(seed.expressions)
    if len(projections) == expected_columns + 1:
        order = seed.args.get("order")
        sort_keys = [item.this for item in order.expressions] if order is not None else []
        extras = [item for item in projections if _unaliased(item) in sort_keys]
        if len(extras) == 1:
            projections.remove(extras[0])
    elif len(projections) + 1 == expected_columns and seed.args.get("group"):
        aggregates = []
        for key in ("having", "order"):
            clause = seed.args.get(key)
            if clause is None:
                continue
            for item in clause.find_all(exp.Count):
                if item not in aggregates:
                    aggregates.append(item)
        if len(aggregates) == 1:
            projections.extend(aggregates)

    source_roles = [type(_unaliased(item)) for item in projections]
    if Counter(roles) != Counter(source_roles):
        return None
    if source_roles != roles and any(roles.count(role) > 1 for role in roles):
        # The donor cannot tell two current expressions of the same role apart.
        return None
    if source_roles != roles:
        projections = [projections[source_roles.index(role)] for role in roles]
    if projections == seed.expressions or any(_unaliased(item).is_star for item in projections):
        return None
    edited = seed.copy()
    edited.set("expressions", [item.copy() for item in projections])
    return edited


def retrieval_candidates(donors, checks, question, expected_columns):
    """Prefer repairs that also retain the target's existing projection expressions."""
    seeds = []
    seen = set()
    # Prefer queries SQLite could execute, then preserve their original check order.
    for event in sorted(checks, key=lambda item: not item["observation"]["ok"]):
        seed = parse_query(event["sql"])
        if seed is None or (key := _query_key(seed)) in seen:
            continue
        seen.add(key)
        if simple_select(seed) and not seed.args.get("offset"):
            seeds.append(seed)

    templates = []
    for donor in donors:
        draft, fix = (parse_query(donor[key]) for key in ("issue_sql", "gold_sql"))
        if simple_select(fix):
            templates.append((donor, draft, fix))
    for donor, _, fix in templates:
        for seed in seeds:
            if (query := _projection_template(fix, seed, expected_columns)) is not None:
                sql = _query_key(query)
                if sql not in seen and parse_query(sql) is not None:
                    seen.add(sql)
                    yield sql, donor["id"]
    for donor, draft, fix in templates:
        if not simple_select(draft) or any(
            not _qualifiers_are_unambiguous(query) or query.args.get("offset")
            for query in (draft, fix)
        ):
            continue
        shared_numbers = _numbers(question) & _numbers(donor["question"])
        for seed in seeds:
            for query in _transfer(draft, fix, seed, expected_columns, shared_numbers):
                sql = _query_key(query)
                if sql not in seen and parse_query(sql) is not None:
                    seen.add(sql)
                    yield sql, donor["id"]


class RetrievalRepairAgent:
    def __init__(self):
        self.baseline = FrequencyRepairAgent()
        self.retrieval_index = None
        self.candidates = None

    def act(self, observation):
        history = observation["history"]
        remaining = observation["remaining"]
        question = observation["task"]["question"]
        if self.retrieval_index is None:
            action = self.baseline.act(observation)
            if action["tool"] != "submit" or remaining < 2:
                return action
            checks = [event for event in history if event["tool"] == "check"]
            if any(matches(event) for event in checks):
                return action
            if not any(simple_select(parse_query(event["sql"])) for event in checks):
                return action
            self.original_choice = action
            self.retrieval_index = len(history)
            return {"tool": "retrieve", "query": question[:2000]}

        if self.candidates is None:
            checks = [event for event in history[:self.retrieval_index] if event["tool"] == "check"]
            donors = history[self.retrieval_index]["observation"]
            expected_columns = len(observation["example"].get("columns", []))
            self.candidates = list(islice(
                retrieval_candidates(donors, checks, question, expected_columns),
                min(MAX_CHECKS, remaining),
            ))

        tried = history[self.retrieval_index + 1:]
        if tried and matches(tried[-1]):
            return {"tool": "submit", "sql": tried[-1]["sql"]}
        if remaining and len(tried) < len(self.candidates):
            return {"tool": "check", "sql": self.candidates[len(tried)][0]}
        return self.original_choice


def create_agent(checkpoint=None):
    if checkpoint is not None:
        raise ValueError("Retrieval repair does not use a checkpoint")
    return RetrievalRepairAgent()
