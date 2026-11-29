"""Safe SQL execution on DuckDB (pipeline step 5).

Data is copied into an in-memory DuckDB database, then external file access is
switched off and the configuration is locked. User/LLM SQL can then only read
the loaded tables. On top of that, only single SELECT/WITH statements are
accepted, dangerous keywords are blocked, and each query has a timeout.
Every query is logged with its result size and time.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

import duckdb
import pandas as pd

from .config import DatasetConfig
from .loaders import WORKING

BLOCKED = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|export|import|install|load|pragma|"
    r"set|reset|call|checkpoint|vacuum|grant|revoke|truncate|replace\s+into|read_csv\w*|read_parquet|"
    r"read_json\w*|read_text|read_blob|glob|parquet_scan|httpfs|sniff_csv)\b",
    re.IGNORECASE,
)


class UnsafeSQL(ValueError):
    pass


def check_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    s_nocomment = re.sub(r"--[^\n]*|/\*.*?\*/", " ", s, flags=re.S)
    if ";" in s_nocomment:
        raise UnsafeSQL("Only one statement is allowed.")
    if not re.match(r"^\s*(select|with)\b", s_nocomment, re.IGNORECASE):
        raise UnsafeSQL("Only SELECT queries are allowed.")
    m = BLOCKED.search(s_nocomment)
    if m:
        raise UnsafeSQL(f"Keyword '{m.group(0)}' is not allowed.")
    return s


@dataclass
class QueryRecord:
    sql: str
    purpose: str
    rows: int = 0
    ms: float = 0.0
    error: str | None = None


@dataclass
class Dataset:
    """A loaded dataset: config + sandboxed DuckDB connection exposing view `data`."""
    config: DatasetConfig
    con: duckdb.DuckDBPyConnection
    query_log: list[QueryRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def open(cls, config: DatasetConfig, frames: dict[str, pd.DataFrame] | None = None) -> "Dataset":
        con = duckdb.connect(":memory:")
        for table, file in config.tables.items():
            if frames and table in frames:
                con.register("__tmp", frames[table])
                con.execute(f'CREATE TABLE "{table}" AS SELECT * FROM __tmp')
                con.unregister("__tmp")
            else:
                path = (WORKING / file).as_posix()
                con.execute(f"CREATE TABLE \"{table}\" AS SELECT * FROM read_parquet('{path}')")
        con.execute(f"CREATE VIEW data AS {config.view}")
        # sandbox: no more file or network access, settings frozen
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        return cls(config=config, con=con)

    def run(self, sql: str, purpose: str = "", timeout_s: float = 20.0) -> pd.DataFrame:
        sql = check_sql(sql)
        rec = QueryRecord(sql=sql, purpose=purpose)
        t0 = time.perf_counter()
        timer = threading.Timer(timeout_s, self.con.interrupt)
        with self._lock:
            timer.start()
            try:
                df = self.con.execute(sql).df()
            except Exception as e:  # noqa: BLE001
                rec.error = str(e).split("\n")[0]
                rec.ms = (time.perf_counter() - t0) * 1000
                self.query_log.append(rec)
                raise
            finally:
                timer.cancel()
        rec.rows, rec.ms = len(df), (time.perf_counter() - t0) * 1000
        self.query_log.append(rec)
        return df

    # convenience --------------------------------------------------------
    def time_range(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        tc = self.config.time_column
        if not tc:
            return None
        r = self.con.execute(f"SELECT MIN({tc}), MAX({tc}) FROM data").fetchone()
        return pd.Timestamp(r[0]), pd.Timestamp(r[1])

    def distinct_values(self, column: str, limit: int = 60) -> list[str]:
        n = self.con.execute(f"SELECT COUNT(DISTINCT {column}) FROM data").fetchone()[0]
        if n > limit:
            return []
        return [str(v[0]) for v in self.con.execute(
            f"SELECT DISTINCT {column} FROM data WHERE {column} IS NOT NULL").fetchall()]

    def columns(self) -> list[tuple[str, str]]:
        return [(r[0], r[1]) for r in self.con.execute("DESCRIBE data").fetchall()]
