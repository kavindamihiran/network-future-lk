"""Download Sri Lanka's slice of the Ookla Open Data speed-test tiles, every quarter 2019 Q1 onwards.

Ookla publishes one global parquet file per quarter and network type (fixed broadband and mobile),
each 150-330 MB. The files are sorted by quadkey, so Sri Lanka sits in one or two parquet row groups.
Instead of downloading whole files, this script reads the parquet footer with HTTP range requests,
picks the row groups whose quadkey range overlaps Sri Lanka and fetches only those (a few MB each).

Source : https://github.com/teamookla/ookla-open-data (licence CC BY-NC-SA 4.0)
Output : data/raw/ookla/<fixed|mobile>_<year>_Q<q>.parquet
Usage  : python src/collect_ookla.py --workers 4
"""
from __future__ import annotations

import argparse
import io
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import mercantile
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "ookla"
BASE = "https://ookla-open-data.s3.amazonaws.com/parquet/performance"

# Sri Lanka bounding box with a small margin; tiles that fall in India are removed later
LON_MIN, LAT_MIN, LON_MAX, LAT_MAX = 79.4, 5.85, 82.0, 9.95
TYPES = ("fixed", "mobile")
FIRST_YEAR = 2019
COLUMNS = ["quadkey", "avg_d_kbps", "avg_u_kbps", "avg_lat_ms", "tests", "devices"]


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable file object backed by HTTP range requests (lets pyarrow read just the parts it needs)."""

    def __init__(self, url: str):
        self.url, self.pos, self.fetched = url, 0, 0
        self.session = requests.Session()
        r = self.session.head(url, timeout=60)
        if r.status_code != 200:
            raise FileNotFoundError(url)
        self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(5):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=300)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
        self.pos += len(r.content)
        self.fetched += len(r.content)
        return r.content

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def sri_lanka_prefixes(zoom: int = 7) -> list[str]:
    """Quadkey prefixes of the zoom-7 web-mercator tiles that cover Sri Lanka."""
    return sorted(mercantile.quadkey(t) for t in mercantile.tiles(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, zooms=zoom))


def url_for(kind: str, year: int, quarter: int) -> str:
    month = (quarter - 1) * 3 + 1
    return f"{BASE}/type={kind}/year={year}/quarter={quarter}/{year}-{month:02d}-01_performance_{kind}_tiles.parquet"


def fetch_quarter(kind: str, year: int, quarter: int, prefixes: list[str]) -> str:
    out = OUT_DIR / f"{kind}_{year}_Q{quarter}.parquet"
    if out.exists():
        return f"skip {out.name} (already downloaded)"
    try:
        f = HTTPRangeFile(url_for(kind, year, quarter))
    except FileNotFoundError:
        return f"not published yet: {kind} {year} Q{quarter}"

    pf = pq.ParquetFile(f)
    qi = pf.schema_arrow.get_field_index("quadkey")
    lo, hi = prefixes[0], prefixes[-1] + "4"  # "4" sorts after every quadkey digit
    groups = []
    for i in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(i).column(qi).statistics
        if st is None or not st.has_min_max or (st.min <= hi and st.max >= lo):
            groups.append(i)

    table = pf.read_row_groups(groups, columns=[c for c in COLUMNS if c in pf.schema_arrow.names])
    mask = None
    for p in prefixes:
        m = pc.starts_with(table["quadkey"], p)
        mask = m if mask is None else pc.or_(mask, m)
    table = table.filter(mask)
    n = table.num_rows
    table = (table.append_column("net_type", pa.array([kind] * n))
                  .append_column("year", pa.array([year] * n, pa.int16()))
                  .append_column("quarter", pa.array([quarter] * n, pa.int8())))
    pq.write_table(table, out)
    return f"done {out.name}: {n} tiles, {len(groups)} row groups, {f.fetched / 1e6:.1f} MB fetched"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prefixes = sri_lanka_prefixes()
    print("Sri Lanka quadkey prefixes:", prefixes, flush=True)

    today = date.today()
    jobs = [(k, y, q) for y in range(FIRST_YEAR, today.year + 1) for q in (1, 2, 3, 4) for k in TYPES
            if (y, q) <= (today.year, (today.month - 1) // 3 + 1)]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_quarter, k, y, q, prefixes): (k, y, q) for k, y, q in jobs}
        for fut in as_completed(futs):
            try:
                print(fut.result(), flush=True)
            except Exception as e:  # keep going if one file fails; re-running retries it
                print(f"ERROR {futs[fut]}: {e!r}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
