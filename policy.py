"""Frozen pre-check intervention. Inputs are the proposed check and its public prefix."""
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.errors import OptimizeError
from e2 import parse_query
from schema_retry import missing_column_edits, _missing_column
from qwen_repair import canonical_sql


def propose(sql, history):
    schema = next((e["observation"] for e in history if e["tool"] == "schema"), None)
    query = parse_query(sql)
    if not schema or not isinstance(query, exp.Select):
        return None
    tables = {t["name"].lower(): {c["name"].lower() for c in t["columns"]} for t in schema}
    edits = set()
    # An undeclared qualifier is repairable when exactly one visible source
    # (including enclosing scopes) owns the column. Skip shadowing and derived sources.
    for scope in traverse_scope(query):
        sources = {}
        node = scope
        while node:
            try:
                bindings = node.selected_sources
            except OptimizeError:
                return None
            for alias, (_, table) in bindings.items():
                if not isinstance(table, exp.Table) or table.name.lower() not in tables:
                    return None
                sources.setdefault(alias.lower(), (alias, tables[table.name.lower()]))
            node = node.parent
        for col in scope.columns:
            owner = col.table.lower()
            name = col.name.lower()
            if not owner or col.db or col.catalog or col.is_star:
                continue
            if owner in sources and name in sources[owner][1]:
                continue
            owners = [alias for alias, cols in sources.values() if name in cols]
            if len(owners) == 1:
                cloned = query.copy()
                for old, new in zip(query.walk(), cloned.walk(), strict=True):
                    if old is col:
                        new.set("table", exp.to_identifier(owners[0], quoted=True))
                        break
                edits.add(cloned.sql(dialect="sqlite"))
    # The existing resolver may add a join via a unique FK. Only consider errors
    # actually observed before this check, and only when the name is absent locally.
    if len(list(query.find_all(exp.Select))) == 1:
        used = [t.name.lower() for t in query.find_all(exp.Table)]
        for identifier in {v for e in history if (v := _missing_column(e))}:
            name = identifier.split(".")[-1].strip('"').lower()
            if any(name in tables.get(t, ()) for t in used):
                continue
            edits.update(missing_column_edits(query, identifier, schema))
    choices = {canonical_sql(s):s for s in sorted(edits)}
    if len(choices) != 1:
        return None
    key, candidate = next(iter(choices.items()))
    seen = {canonical_sql(e["sql"]) for e in history if e["tool"] == "check"}
    return candidate if key and key != canonical_sql(sql) and key not in seen else None
