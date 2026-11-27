"""Generate checked SQL repairs for missing columns after the baseline falls back."""

from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.scope import find_all_in_scope, traverse_scope

from e2 import matches, parse_query
from e2_rules import identifier_error
from early_stop_first import FirstLegalHintAgent


MAX_RETRY_CHECKS = 3


def _column(owner, name):
    return exp.Column(this=exp.to_identifier(name, quoted=True),
                      table=exp.to_identifier(owner, quoted=True))


def _columns(table):
    return {column["name"].casefold(): column["name"] for column in table["columns"]}


def _owner_paths(sources, tables, qualifier, name):
    existing = {table["name"].casefold() for _, table in sources.values()}
    targets = {key: table for key, table in tables.items()
               if key not in existing and key not in sources and name in _columns(table)}
    for alias_key, (alias, source) in sources.items():
        if qualifier in sources and alias_key != qualifier:
            continue
        for link in source["foreign_keys"]:
            target = targets.get(link["table"].casefold())
            if target is not None and link["to"] and (not qualifier or qualifier in sources
                                                       or qualifier == target["name"].casefold()):
                yield alias, link["from"], target, link["to"]
        for key, target in targets.items():
            if qualifier and qualifier not in sources and qualifier != key:
                continue
            for link in target["foreign_keys"]:
                if link["table"].casefold() == source["name"].casefold() and link["to"]:
                    yield alias, link["to"], target, link["from"]


def _resolved_columns(scope, sources, tables, qualifier, name):
    if qualifier in sources:
        alias, owner = sources[qualifier]
        names = _columns(owner)
        if name in names:
            return
        for prefix in dict.fromkeys((owner["name"].casefold(), qualifier)):
            composite = f"{prefix}_{name}"
            if composite in names:
                yield alias, names[composite], None

    exact = [(alias, _columns(table)[name]) for alias, table in sources.values()
             if name in _columns(table)]
    if qualifier and len(exact) == 1:
        yield (*exact[0], None)
    if exact:
        return

    if any(item.is_star for item in scope.expression.expressions):
        return
    if any(join.args.get("side") or join.args.get("method") or join.args.get("using")
           for join in scope.expression.args.get("joins", [])):
        return
    paths = list(_owner_paths(sources, tables, qualifier, name))
    if len(paths) == 1:
        source_alias, source_key, target, target_key = paths[0]
        condition = exp.EQ(this=_column(source_alias, source_key),
                           expression=_column(target["name"], target_key))
        join = exp.Join(this=exp.Table(this=exp.to_identifier(target["name"], quoted=True)), on=condition)
        yield target["name"], _columns(target)[name], join


def _collapses_comparison(column, owner, name):
    comparison = column.parent
    if not isinstance(comparison, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Is)):
        return False
    sibling = comparison.expression if comparison.this is column else comparison.this
    return (isinstance(sibling, exp.Column) and sibling.table.casefold() == owner.casefold()
            and sibling.name.casefold() == name.casefold())


def missing_column_edits(query, identifier, schema):
    """Rebind a column to its unique owner or attach one declared FK."""
    qualifier, _, name = identifier.casefold().rpartition(".")
    query = query.copy()
    tables = {table["name"].casefold(): table for table in schema}
    locations = []
    for scope in traverse_scope(query):
        if not isinstance(scope.expression, exp.Select):
            continue
        try:
            bindings = scope.selected_sources
        except OptimizeError:
            continue
        if not bindings or any(not isinstance(node, exp.Table) or node.name.casefold() not in tables
                               for _, node in bindings.values()):
            continue
        sources = {alias.casefold(): (alias, tables[node.name.casefold()])
                   for alias, (_, node) in bindings.items()}
        ancestor = scope.parent
        outer_aliases = set()
        while ancestor is not None:
            outer_aliases.update(alias.casefold() for alias in ancestor.sources)
            ancestor = ancestor.parent
        if qualifier in outer_aliases and qualifier not in sources:
            continue
        affected = [column for column in find_all_in_scope(scope.expression, exp.Column)
                    if column.table.casefold() == qualifier and column.name.casefold() == name]
        if affected:
            locations.append((scope, sources, affected))
    if len(locations) != 1:
        return

    scope, sources, affected = locations[0]
    original = [column.copy() for column in affected]
    for owner, new_name, join in _resolved_columns(scope, sources, tables, qualifier, name):
        if any(_collapses_comparison(column, owner, new_name) for column in affected):
            continue
        for column in affected:
            column.set("this", exp.to_identifier(new_name, quoted=True))
            column.set("table", exp.to_identifier(owner, quoted=True))
        if join is not None:
            scope.expression.append("joins", join)
        yield query.sql(dialect="sqlite")
        if join is not None:
            scope.expression.set("joins", scope.expression.args["joins"][:-1])
        for column, previous in zip(affected, original, strict=True):
            column.set("this", previous.this.copy())
            column.set("table", previous.args["table"].copy() if previous.args.get("table") else None)


def _missing_column(event):
    if event["tool"] == "check":
        problem = identifier_error(event["observation"])
        if problem and problem[0].casefold() == "column":
            return problem[1]
    return None


def _key(query):
    return query.sql(dialect="sqlite", comments=False, normalize=True)


class SchemaRetryAgent:
    def __init__(self):
        self.baseline = FirstLegalHintAgent()
        self.retry_start = None

    def act(self, observation):
        history = observation["history"]
        remaining = observation["remaining"]
        draft = observation["issue_sql"]
        fallback = {"tool": "submit", "sql": draft}
        if self.retry_start is None:
            action = self.baseline.act(observation)
            if (action != fallback or not remaining or not history or matches(history[0])
                    or not any(_missing_column(event) for event in history)):
                return action
            self.retry_start = len(history)

        retries = [event for event in history[self.retry_start:] if event["tool"] == "check"]
        if retries and matches(retries[-1]):
            return {"tool": "submit", "sql": retries[-1]["sql"]}
        if not remaining or len(retries) >= MAX_RETRY_CHECKS:
            return fallback
        schema = next((event["observation"] for event in history if event["tool"] == "schema"), None)
        if schema is None:
            return {"tool": "schema"} if remaining >= 2 else fallback

        checked = [(event, query) for event in history if event["tool"] == "check"
                   and (query := parse_query(event["sql"])) is not None]
        seen = {_key(query) for _, query in checked}
        # Follow the newest SQLite error before revisiting the original draft and hints.
        draft_and_hints = [pair for pair in checked if pair[0] not in retries]
        retry_seeds = [pair for pair in reversed(checked) if pair[0] in retries]
        for event, query in retry_seeds + draft_and_hints:
            name = _missing_column(event)
            if name is None:
                continue
            for sql in missing_column_edits(query, name, schema):
                candidate = parse_query(sql)
                if candidate is not None and _key(candidate) not in seen:
                    return {"tool": "check", "sql": sql}
        return fallback


def create_agent(checkpoint=None):
    if checkpoint is not None:
        raise ValueError("Schema retry does not use a checkpoint")
    return SchemaRetryAgent()
