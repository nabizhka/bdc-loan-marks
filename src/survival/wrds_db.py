"""WRDS access over plain PostgreSQL, without the `wrds` package.

The `wrds` package pins pandas<2.3, so it is NOT in requirements.txt.
libpq reads the password from ~/.pgpass itself. This module only reads the USERNAME from that
file, never the password, and never prints or stores either.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd
import psycopg2

HOST = "wrds-pgdata.wharton.upenn.edu"
PORT = 9737
DBNAME = "wrds"


def wrds_username(pgpass: Path | None = None) -> str:
    """The username field of the WRDS line in ~/.pgpass (host:port:db:user:password)."""
    pgpass = pgpass or Path.home() / ".pgpass"
    for line in pgpass.read_text().splitlines():
        fields = line.split(":")
        if len(fields) >= 5 and fields[0] == HOST:
            return fields[3]
    raise RuntimeError(f"no {HOST} line in {pgpass}; "
                       "run the WRDS login in README.md")


def connect() -> psycopg2.extensions.connection:
    connection = psycopg2.connect(host=HOST, port=PORT, dbname=DBNAME, user=wrds_username(),
                                  sslmode="require", connect_timeout=30)
    connection.set_session(readonly=True, autocommit=True)
    return connection


def query_text(path: Path, params: dict[str, str]) -> str:
    """Load a committed .sql file and substitute its {{name}} parameters, refusing leftovers."""
    text = path.read_text()
    for name, value in params.items():
        text = text.replace("{{" + name + "}}", value)
    leftover = re.findall(r"\{\{(\w+)\}\}", text)
    if leftover:
        raise ValueError(f"{path.name}: unfilled parameters {sorted(set(leftover))}")
    return text


def run(path: Path, params: dict[str, str] | None = None) -> pd.DataFrame:
    sql = query_text(path, params or {})
    with connect() as connection, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # pandas warns on non-SQLAlchemy connections
        return pd.read_sql_query(sql, connection)
