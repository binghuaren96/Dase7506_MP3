"""Public SELECT projection repairs from official check, schema, hint and example observations."""

from collections import defaultdict
from itertools import product
import re

from sqlglot import exp

from e2 import matches, parse_query
from mp3_sql.common import result_fingerprint
from qwen_repair import canonical_sql


def normalized(node):
    node = node.unalias().copy()
    for col in node.find_all(exp.Column):
        col.set("table", None)
    return node.sql(dialect="sqlite", normalize=True, comments=False).casefold()


def heading(text):
    # A public label can be an arbitrary alias. Never execute snippets from it.
    if not re.fullmatch(r"\s*(?:[\w]+\.)?[\w]+\s*|\s*(?:count|sum|min|max|avg)\s*\(\s*(?:distinct\s+)?(?:(?:\w+\.)?\w+|\*)\s*\)\s*", text, re.I):
        return None
    parsed = parse_query("SELECT " + text)
    if not parsed or len(parsed.selects) != 1:
        return None
    node = parsed.selects[0]
    return node if isinstance(node, (exp.Column, exp.Count, exp.Sum, exp.Min, exp.Max, exp.Avg)) else None


def projection(sql, headings):
    q = parse_query(sql)
    if not isinstance(q, exp.Select) or any(h is None for h in headings) or not headings:
        return None
    # An ordinal ORDER/GROUP would change meaning when the projection moves.
    for field in ("order", "group"):
        clause = q.args.get(field)
        if clause and any(isinstance(term.this if isinstance(term, exp.Ordered) else term, exp.Literal)
                          for term in clause.expressions):
            return None
    wanted = [normalized(h) for h in headings]
    original = [normalized(x) for x in q.expressions]
    if original == wanted:
        return None
    return q, original, wanted


def schema_route(q, col, schema):
    if not schema:
        return None
    start = q.args.get("from_") or q.args.get("from")
    joins = q.args.get("joins") or []
    sources = ([start.this] if start else []) + [join.this for join in joins]
    if not sources or not all(isinstance(t, exp.Table) for t in sources):
        return None
    names = {t["name"].casefold(): t for t in schema}
    aliases = {t.name.casefold(): t.alias_or_name for t in sources}
    if len(aliases) != len(sources) or not aliases.keys() <= names.keys():
        return None
    targets = {key: c["name"] for key, table in names.items() for c in table["columns"]
               if c["name"].casefold() == col.name.casefold()}
    found = targets.keys() & aliases.keys()
    if len(found) == 1:
        target = next(iter(found))
        return exp.column(targets[target], table=aliases[target], quoted=True)
    if found or not targets:
        return None
    graph = defaultdict(list)
    for left, table in names.items():
        for fk in table["foreign_keys"]:
            right = fk["table"].casefold()
            if right in names and fk["from"] and fk["to"]:
                graph[left].append((right, fk["from"], fk["to"]))
                graph[right].append((left, fk["to"], fk["from"]))
    frontier = [(key, []) for key in aliases]
    # Return only a unique shortest FK route, at most two new tables.
    for _ in range(2):
        next_layer = [(dest, [*path, (base, dest, a, b)]) for base, path in frontier
                      for dest, a, b in graph[base] if dest not in aliases and dest not in {edge[0] for edge in path}]
        hits = [(dest, path) for dest, path in next_layer if dest in targets]
        if hits:
            if len(hits) != 1:
                return None
            dest, path = hits[0]
            for left, right, a, b in path:
                table_name = names[right]["name"]
                if table_name.casefold() in {x.casefold() for x in aliases.values()}:
                    return None
                q.join(exp.table_(table_name, quoted=True), on=exp.column(a, table=aliases[left], quoted=True).eq(
                    exp.column(b, table=table_name, quoted=True)), copy=False)
                aliases[right] = table_name
            return exp.column(targets[dest], table=aliases[dest], quoted=True)
        frontier = next_layer
    return None


def repair(sql, headings, schema):
    parsed = projection(sql, headings)
    if not parsed:
        return None
    q, original, wanted = parsed
    buckets = defaultdict(list)
    for key, node in zip(original, q.expressions):
        buckets[key].append(node)
    output = []
    for key, node in zip(wanted, headings):
        if buckets[key]:
            output.append(buckets[key].pop(0))
            continue
        adapted = node.copy()
        for col in list(adapted.find_all(exp.Column)):
            current = schema_route(q, col, schema)
            if current is None:
                return None
            if col is adapted:
                adapted = current
            else:
                col.replace(current)
        output.append(adapted)
    q.set("expressions", output)
    return q.sql(dialect="sqlite", comments=False)


def carriers(fallback, history):
    check = [e for e in history if e["tool"] == "check"]
    if any(matches(e) for e in check):
        return [fallback]
    hints = next((e["observation"] for e in history if e["tool"] == "repair_hint"), [])
    return list(dict.fromkeys([*hints, *[e["sql"] for e in reversed(check) if e["observation"]["ok"]], fallback]))


def options(sqls, heads, schema):
    found = {}
    for raw in sqls:
        sql = repair(raw, heads, schema)
        if sql and (key := canonical_sql(sql)):
            found.setdefault(key, sql)
    return found


def header_action(history, remaining, fallback_sql, heads):
    """Choose one public check, reuse a match, or request a schema to bind missing columns."""
    sqls = carriers(fallback_sql, history)
    if not any(projection(sql, heads) for sql in sqls):
        return None
    seen = {canonical_sql(e["sql"]): e for e in history if e["tool"] == "check"}
    schema = next((e["observation"] for e in history if e["tool"] == "schema"), None)
    proposals = options(sqls, heads, schema)
    if not proposals and schema is None and remaining >= 2:
        return {"tool": "schema"}
    for key, sql in proposals.items():
        if key in seen:
            if matches(seen[key]):
                return {"tool": "submit", "sql": sql}
        elif remaining:
            return {"tool": "check", "sql": sql}
    return None


def bag(rows, width, ordered):
    return result_fingerprint({"ok": True, "columns": [None] * width, "rows": rows}, ordered)


def infer(event, task):
    feedback = event["observation"]
    example = task["example"]
    if (event["tool"] != "check" or not feedback["ok"] or matches(event)
            or feedback["truncated"] or example["truncated"] or not example["rows"]):
        return None
    query = parse_query(event["sql"])
    if not isinstance(query, exp.Select) or not query.expressions:
        return None
    if len(query.expressions) != len(feedback["columns"]) or len(example["columns"]) > 8:
        return None
    if any(x.is_star for x in query.expressions):
        return None
    # Ordinal or alias-based grouping/sorting can depend on the SELECT list.
    aliases = {x.alias.lower() for x in query.expressions if x.alias}
    for field in ("order", "group", "having"):
        clause = query.args.get(field)
        if clause and (any(x.is_int for x in clause.find_all(exp.Literal))
                       or any(not c.table and c.name.lower() in aliases for c in clause.find_all(exp.Column))):
            return None
    expected = example["rows"]
    supplied = feedback["rows"]
    if len(supplied) < len(expected):
        return None
    expected_fingerprint = bag(expected, len(example["columns"]), task["ordered"])
    options = []
    for i, label in enumerate(example["columns"]):
        target = heading(label)
        wanted = {r[i] for r in expected}
        possible = []
        for j, expr in enumerate(query.expressions):
            if {r[j] for r in supplied} != wanted:
                continue
            explicit = (label.casefold() == feedback["columns"][j].casefold()
                        or (target is not None and normalized(target) == normalized(expr)))
            if explicit or len(wanted) >= 2:
                possible.append((j, int(explicit)))
        if not possible:
            return None
        options.append(possible)
    count = 1
    for choices in options:
        count *= len(choices)
    if count > 256:
        return None
    best, candidates = -1, {}
    for mapping in product(*options):
        indices = [j for j, _ in mapping]
        rows = [tuple(r[j] for j in indices) for r in supplied]
        collapse = len(rows) != len(expected)
        if collapse:
            rows = list(dict.fromkeys(rows))
        if len(rows) != len(expected) or bag(rows, len(indices), task["ordered"]) != expected_fingerprint:
            continue
        tree = query.copy()
        tree.set("expressions", [query.expressions[j].copy() for j in indices])
        if collapse:
            tree = tree.distinct()
        sql = tree.sql(dialect="sqlite", comments=False)
        strength = sum(s for _, s in mapping)
        if strength < best:
            continue
        if strength > best:
            best, candidates = strength, {}
        candidates[canonical_sql(sql)] = sql
    if len(candidates) == 1 and canonical_sql(event["sql"]) not in candidates:
        return next(iter(candidates.values()))
    return None
