from qwen_repair import canonical_sql

def valid(sqls):
    values = {}
    for sql in sqls:
        if sql and (key := canonical_sql(sql)) is not None:
            values.setdefault(key, sql)
    return values


