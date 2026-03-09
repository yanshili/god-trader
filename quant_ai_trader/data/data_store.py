from __future__ import annotations

from datetime import datetime
import shutil
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from ..domain import GapRecord, MarketBar
from ..utils import ensure_directory, ensure_utc_datetime, read_jsonl, timeframe_seconds, utc_now, write_jsonl


class DataStore:
    def __init__(self, root_dir: str | Path, duckdb_path: Optional[str | Path] = None):
        self.root_dir = Path(root_dir)
        ensure_directory(self.root_dir)
        self.duckdb_path = Path(duckdb_path) if duckdb_path else self.root_dir.parent / "market.duckdb"
        self._parquet_available = self._check_parquet()
        self._duckdb_available = self._check_duckdb()

    def _symbol_dir(self, exchange: str, symbol: str, timeframe: str) -> Path:
        safe_symbol = symbol.replace("/", "_")
        return self.root_dir / exchange / safe_symbol / timeframe

    def _daily_file(self, exchange: str, symbol: str, timeframe: str, day: str) -> Path:
        return self._symbol_dir(exchange, symbol, timeframe) / f"{day}.jsonl"

    def write_bars(self, bars: Iterable[MarketBar]) -> int:
        grouped = {}
        for bar in bars:
            day = bar.open_time.strftime("%Y-%m-%d")
            key = (bar.exchange, bar.symbol, bar.timeframe, day)
            grouped.setdefault(key, []).append(bar)
        written = 0
        for (exchange, symbol, timeframe, day), day_bars in grouped.items():
            path = self._daily_file(exchange, symbol, timeframe, day)
            existing = {record["open_time"]: record for record in read_jsonl(path)}
            for bar in day_bars:
                existing[bar.open_time.isoformat()] = bar.to_record()
            ordered = [existing[key] for key in sorted(existing)]
            write_jsonl(path, ordered)
            if self._parquet_available:
                self._write_parquet(exchange, symbol, timeframe, day, ordered)
            if self._duckdb_available:
                self._write_duckdb(exchange, symbol, timeframe, day, ordered)
            written += len(day_bars)
        return written

    def read_bars(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> List[MarketBar]:
        if self._duckdb_available and self.duckdb_path.exists():
            duckdb_rows = self._read_duckdb(exchange, symbol, timeframe, start, end)
            if duckdb_rows:
                return duckdb_rows
        symbol_dir = self._symbol_dir(exchange, symbol, timeframe)
        if not symbol_dir.exists():
            return []
        bars: List[MarketBar] = []
        for file_path in sorted(symbol_dir.glob("*.jsonl")):
            for record in read_jsonl(file_path):
                bar = MarketBar(
                    exchange=record["exchange"],
                    symbol=record["symbol"],
                    timeframe=record["timeframe"],
                    open_time=ensure_utc_datetime(datetime.fromisoformat(record["open_time"])),
                    close_time=ensure_utc_datetime(datetime.fromisoformat(record["close_time"])),
                    open=float(record["open"]),
                    high=float(record["high"]),
                    low=float(record["low"]),
                    close=float(record["close"]),
                    volume=float(record["volume"]),
                    source_ts=ensure_utc_datetime(datetime.fromisoformat(record["source_ts"])),
                    ingest_ts=ensure_utc_datetime(datetime.fromisoformat(record["ingest_ts"])),
                    is_closed=bool(record["is_closed"]),
                )
                if start and bar.open_time < start:
                    continue
                if end and bar.open_time >= end:
                    continue
                bars.append(bar)
        bars.sort(key=lambda item: item.open_time)
        deduped = {(bar.exchange, bar.symbol, bar.timeframe, bar.open_time): bar for bar in bars}
        return sorted(deduped.values(), key=lambda item: item.open_time)

    def detect_gaps(self, bars: Iterable[MarketBar], timeframe: str) -> List[GapRecord]:
        ordered = sorted(bars, key=lambda item: item.open_time)
        if len(ordered) < 2:
            return []
        expected_step = timeframe_seconds(timeframe)
        gaps: List[GapRecord] = []
        for previous, current in zip(ordered[:-1], ordered[1:]):
            delta = int((current.open_time - previous.open_time).total_seconds())
            if delta <= expected_step:
                continue
            missing_count = max((delta // expected_step) - 1, 0)
            for offset in range(1, missing_count + 1):
                expected = datetime.fromtimestamp(
                    previous.open_time.timestamp() + expected_step * offset,
                    tz=previous.open_time.tzinfo,
                )
                gaps.append(
                    GapRecord(
                        exchange=previous.exchange,
                        symbol=previous.symbol,
                        timeframe=previous.timeframe,
                        expected_open_time=expected,
                        previous_open_time=previous.open_time,
                    )
                )
        return gaps

    def latest_open_time(self, exchange: str, symbol: str, timeframe: str) -> Optional[datetime]:
        bars = self.read_bars(exchange, symbol, timeframe)
        if not bars:
            return None
        return bars[-1].open_time

    def latest_bars(self, exchange: str, symbol: str, timeframe: str, limit: int = 5) -> List[MarketBar]:
        bars = self.read_bars(exchange, symbol, timeframe)
        if limit <= 0:
            return []
        return bars[-limit:]

    def time_bounds(self, exchange: str, symbol: str, timeframe: str) -> Tuple[Optional[datetime], Optional[datetime]]:
        bars = self.read_bars(exchange, symbol, timeframe)
        if not bars:
            return None, None
        return bars[0].open_time, bars[-1].open_time

    def delete_market_data(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> dict:
        symbol_dir = self._symbol_dir(exchange, symbol, timeframe)
        existing_bars = self.read_bars(exchange, symbol, timeframe)
        if start is None and end is None:
            deleted_files = 0
            if symbol_dir.exists():
                files = list(symbol_dir.glob("*"))
                deleted_files = len(files)
                shutil.rmtree(symbol_dir)
            deleted_rows = 0
            if self._duckdb_available and self.duckdb_path.exists():
                deleted_rows = self._delete_duckdb(exchange, symbol, timeframe)
            return {
                "exchange": exchange,
                "symbol": symbol,
                "timeframe": timeframe,
                "deleted_files": deleted_files,
                "deleted_rows": deleted_rows,
                "remaining_rows": 0,
            }

        kept_bars = []
        removed_bars = []
        for bar in existing_bars:
            in_lower = start is None or bar.open_time >= start
            in_upper = end is None or bar.open_time < end
            if in_lower and in_upper:
                removed_bars.append(bar)
            else:
                kept_bars.append(bar)
        deleted_files = 0
        if symbol_dir.exists():
            files = list(symbol_dir.glob("*"))
            deleted_files = len(files)
            shutil.rmtree(symbol_dir)
        if self._duckdb_available and self.duckdb_path.exists():
            self._delete_duckdb(exchange, symbol, timeframe)
        if kept_bars:
            self.write_bars(kept_bars)
        return {
            "exchange": exchange,
            "symbol": symbol,
            "timeframe": timeframe,
            "deleted_files": deleted_files,
            "deleted_rows": len(removed_bars),
            "remaining_rows": len(kept_bars),
        }

    def persist_metadata(self, name: str, payload: dict) -> Path:
        metadata_dir = ensure_directory(self.root_dir.parent / "metadata")
        target = metadata_dir / f"{name}_{utc_now().strftime('%Y%m%dT%H%M%SZ')}.json"
        from ..utils import write_json

        write_json(target, payload)
        return target

    def _check_parquet(self) -> bool:
        try:
            import pyarrow  # type: ignore
        except ModuleNotFoundError:
            return False
        return True

    def _check_duckdb(self) -> bool:
        try:
            import duckdb  # type: ignore
        except ModuleNotFoundError:
            return False
        return True

    def _parquet_file(self, exchange: str, symbol: str, timeframe: str, day: str) -> Path:
        return self._symbol_dir(exchange, symbol, timeframe) / f"{day}.parquet"

    def _write_parquet(self, exchange: str, symbol: str, timeframe: str, day: str, records: List[dict]) -> None:
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore
        except ModuleNotFoundError:
            return
        path = self._parquet_file(exchange, symbol, timeframe, day)
        ensure_directory(path.parent)
        table = pa.Table.from_pylist(records)
        pq.write_table(table, path)

    def _write_duckdb(self, exchange: str, symbol: str, timeframe: str, day: str, records: List[dict]) -> None:
        try:
            import duckdb  # type: ignore
        except ModuleNotFoundError:
            return
        if not records:
            return
        connection = duckdb.connect(str(self.duckdb_path))
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS market_bars (
              exchange VARCHAR,
              symbol VARCHAR,
              timeframe VARCHAR,
              open_time TIMESTAMP,
              close_time TIMESTAMP,
              open DOUBLE,
              high DOUBLE,
              low DOUBLE,
              close DOUBLE,
              volume DOUBLE,
              source_ts TIMESTAMP,
              ingest_ts TIMESTAMP,
              is_closed BOOLEAN
            )
            """
        )
        day_start = f"{day} 00:00:00"
        day_end = f"{day} 23:59:59"
        connection.execute(
            """
            DELETE FROM market_bars
            WHERE exchange = ? AND symbol = ? AND timeframe = ?
              AND open_time BETWEEN ? AND ?
            """,
            [exchange, symbol, timeframe, day_start, day_end],
        )
        connection.executemany(
            """
            INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    record["exchange"],
                    record["symbol"],
                    record["timeframe"],
                    record["open_time"],
                    record["close_time"],
                    record["open"],
                    record["high"],
                    record["low"],
                    record["close"],
                    record["volume"],
                    record["source_ts"],
                    record["ingest_ts"],
                    record["is_closed"],
                )
                for record in records
            ],
        )
        connection.close()

    def _read_duckdb(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: Optional[datetime],
        end: Optional[datetime],
    ) -> List[MarketBar]:
        try:
            import duckdb  # type: ignore
        except ModuleNotFoundError:
            return []
        connection = duckdb.connect(str(self.duckdb_path))
        query = (
            "SELECT exchange, symbol, timeframe, open_time, close_time, open, high, low, close, volume, source_ts, ingest_ts, is_closed "
            "FROM market_bars WHERE exchange = ? AND symbol = ? AND timeframe = ?"
        )
        params = [exchange, symbol, timeframe]
        if start is not None:
            query += " AND open_time >= ?"
            params.append(start.isoformat())
        if end is not None:
            query += " AND open_time < ?"
            params.append(end.isoformat())
        query += " ORDER BY open_time"
        rows = connection.execute(query, params).fetchall()
        connection.close()
        bars = [
            MarketBar(
                exchange=row[0],
                symbol=row[1],
                timeframe=row[2],
                open_time=row[3],
                close_time=row[4],
                open=float(row[5]),
                high=float(row[6]),
                low=float(row[7]),
                close=float(row[8]),
                volume=float(row[9]),
                source_ts=row[10],
                ingest_ts=row[11],
                is_closed=bool(row[12]),
            )
            for row in rows
        ]
        deduped = {(bar.exchange, bar.symbol, bar.timeframe, bar.open_time): bar for bar in bars}
        return sorted(deduped.values(), key=lambda item: item.open_time)

    def _delete_duckdb(self, exchange: str, symbol: str, timeframe: str) -> int:
        try:
            import duckdb  # type: ignore
        except ModuleNotFoundError:
            return 0
        connection = duckdb.connect(str(self.duckdb_path))
        count = connection.execute(
            "SELECT COUNT(*) FROM market_bars WHERE exchange = ? AND symbol = ? AND timeframe = ?",
            [exchange, symbol, timeframe],
        ).fetchone()[0]
        connection.execute(
            "DELETE FROM market_bars WHERE exchange = ? AND symbol = ? AND timeframe = ?",
            [exchange, symbol, timeframe],
        )
        connection.close()
        return int(count)
