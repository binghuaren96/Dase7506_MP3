"""Local SQL edits supported by a question, SQLite error, or visible schema."""

from difflib import SequenceMatcher
import re

from sqlglot import exp


MISSING_IDENTIFIER = re.compile(r"^no such (table|column): ([^\r\n]+)$", re.I)
TOP_K = re.compile(r"\b(top|bottom)\s+([1-9][0-9]*)\b", re.I)
AGGREGATE_ORDER = re.compile(r"\b(minimum|maximum|average)\b", re.I)
AGGREGATES = {"minimum": exp.Min, "maximum": exp.Max, "average": exp.Avg}


def simple_select(query):
    return (
        isinstance(query, exp.Select)
        and not query.args.get("with_")
        and not any(select is not query for select in query.find_all(exp.Select))
    )


def question_intent(question):
    rankings = TOP_K.findall(question)
    aggregates = [AGGREGATES[word.lower()] for word in AGGREGATE_ORDER.findall(question)]
    if len(rankings) == 1 and len(rankings[0][1]) <= 4:
        direction, count = rankings[0]
        return direction.lower() == "top", int(count)
    if len(aggregates) >= 2 and len(aggregates) == len(set(aggregates)):
        return tuple(aggregates)
    return ()


def intent_edit(query, intent):
    """Return (-1, None) for a match, (1, edit) for a conflict, or (0, None)."""
    if not intent or not simple_select(query):
        return 0, None
    if isinstance(intent[0], bool):
        desc, count = intent
        sort, limit = query.args.get("order"), query.args.get("limit")
        if sort is None or len(sort.expressions) != 1 or limit is None:
            return 0, None
        order_item, amount = sort.expressions[0], limit.expression
        if not isinstance(order_item, exp.Ordered) or not isinstance(amount, exp.Literal) or not amount.is_int:
            return 0, None
        if bool(order_item.args.get("desc")) == desc and amount.this == str(count):
            return -1, None
        edited = query.copy()
        target = edited.args["order"].expressions[0]
        if bool(target.args.get("desc")) != desc:
            target.set("desc", desc)
            target.set("nulls_first", not desc)
        edited.args["limit"].set("expression", exp.Literal.number(count))
        return 1, edited

    if query.args.get("order") or query.args.get("group"):
        return 0, None
    values = [item.this if isinstance(item, exp.Alias) else item for item in query.expressions]
    operators = [type(value) for value in values]
    if len(operators) != len(intent) or set(operators) != set(intent):
        return 0, None
    if not all(isinstance(value.this, exp.Column) and value.this == values[0].this for value in values):
        return 0, None
    if tuple(operators) == intent:
        return -1, None
    projections = dict(zip(operators, query.expressions))
    edited = query.copy()
    edited.set("expressions", [projections[operator].copy() for operator in intent])
    return 1, edited


def identifier_error(feedback):
    error = feedback.get("error") or {}
    match = MISSING_IDENTIFIER.fullmatch(error.get("message", "").strip())
    return match.groups() if match else None


def _similar_name(name, options):
    ranked = sorted(
        ((SequenceMatcher(None, name.casefold(), option.casefold()).ratio(), option)
         for option in options),
        reverse=True,
    )
    if ranked and ranked[0][0] >= 0.86 and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.12):
        return ranked[0][1]
    return None


def _identifier(name):
    return exp.to_identifier(name, quoted=True)


def _columns(table):
    return {column["name"].casefold(): column["name"] for column in table["columns"]}


def _missing_table(query, name, tables):
    refs = [table for table in query.find_all(exp.Table) if table.name.casefold() == name]
    if len(refs) != 1:
        return None
    replacement = _similar_name(name, (table["name"] for table in tables.values()))
    if replacement is None:
        return None
    ref = refs[0]
    original_name = ref.name
    ref.set("this", _identifier(replacement))
    if not ref.alias:
        # Keep existing qualifiers valid when changing the table name.
        ref.set("alias", exp.TableAlias(this=_identifier(original_name)))
    return query


def _join_edges(sources, target):
    target_name = target["name"].casefold()
    for alias, source in sources.values():
        for key in source["foreign_keys"]:
            if key["table"].casefold() == target_name:
                yield alias, key["from"], key["to"]
        for key in target["foreign_keys"]:
            if key["table"].casefold() == source["name"].casefold():
                yield alias, key["to"], key["from"]


def schema_edit(query, problem, schema):
    if not simple_select(query) or not schema or problem is None:
        return None
    kind, identifier = problem
    query = query.copy()
    tables = {table["name"].casefold(): table for table in schema}
    if kind.casefold() == "table":
        return _missing_table(query, identifier.casefold(), tables)

    refs = list(query.find_all(exp.Table))
    if not refs or any(ref.name.casefold() not in tables for ref in refs):
        return None
    sources = {ref.alias_or_name.casefold(): (ref.alias_or_name, tables[ref.name.casefold()]) for ref in refs}
    if len(sources) != len(refs):
        return None
    qualifier, _, name = identifier.casefold().rpartition(".")
    affected = [column for column in query.find_all(exp.Column)
                if column.name.casefold() == name and column.table.casefold() == qualifier]
    if not affected:
        return None

    scoped = [sources[qualifier]] if qualifier in sources else list(sources.values()) if not qualifier else []
    options = [(alias, column) for alias, table in scoped for column in _columns(table).values()]
    replacement = _similar_name(name, (column for _, column in options))
    if replacement is not None:
        alias = next(alias for alias, column in options if column == replacement)
        for column in affected:
            column.set("this", _identifier(replacement))
            column.set("table", _identifier(alias))
        return query

    if qualifier in sources or any(item.is_star for item in query.expressions):
        return None
    if any(join.args.get("side") or join.args.get("method") for join in query.args.get("joins", [])):
        return None
    existing = {table["name"].casefold() for _, table in sources.values()}
    targets = [table for key, table in tables.items() if key not in existing and key not in sources
               and (not qualifier or qualifier == key) and name in _columns(table)]
    linked = [(table, *edge) for table in targets for edge in _join_edges(sources, table)]
    if len(linked) != 1:
        return None
    table, alias, source_key, target_key = linked[0]
    target = table["name"]
    for column in affected:
        column.set("this", _identifier(_columns(table)[name]))
        column.set("table", _identifier(target))
    condition = exp.EQ(
        this=exp.Column(this=_identifier(source_key), table=_identifier(alias)),
        expression=exp.Column(this=_identifier(target_key), table=_identifier(target)),
    )
    query.append("joins", exp.Join(this=exp.Table(this=_identifier(target)), on=condition))
    return query
