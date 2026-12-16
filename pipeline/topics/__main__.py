"""Write per-topic interview measures for the site, and optionally check them.

    uv run python -m pipeline.topics [--check]

--check compares every count with the Atlas audit tables in fixtures/<topic>/.
Those tables are the independent answer: they were produced by the Atlas
author's own code, which this module does not run.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import duckdb

from pipeline import interviews
from pipeline.topics import count, examples, flag_table, load, site_json
from pipeline.topics.education import TOPIC as EDUCATION
from pipeline.topics.employment import TOPIC as EMPLOYMENT

logger = logging.getLogger(__name__)

TOPICS = [EDUCATION, EMPLOYMENT]
FIXTURES = Path(__file__).with_name("fixtures")
OUT_DIR = interviews.ROOT / "site" / "public" / "data"

SOURCE = {
    "name": "Anthropic, Your thoughts on AI",
    "version": interviews.VERSION,
    "released": interviews.RELEASED,
    "sha256": interviews.SHA256,
    "page": "https://institute.anthropic.com/your-thoughts-on-ai/",
    "license": "CC BY 4.0",
    "measures": "Ewan Simpson, AI Interview Atlas (December 2026)",
}


def check(topic_name: str, keys: list[str], rows: list[dict]) -> int:
    """Compare counts with the Atlas tables. Return the number of mismatched cells."""
    ours = {}
    for r in rows:
        dim = "all" if r["dimension"] == "all" else r["dimension"]
        ours[(dim, r["code"] if dim != "all" else "ALL")] = r
    folder = FIXTURES / topic_name
    bad = checked = 0
    for name in ("locations.csv", "languages.csv", "groups.csv"):
        with (folder / name).open(encoding="utf-8-sig", newline="") as fh:
            for theirs in csv.DictReader(fh):
                dim, code = theirs["dimension"], theirs["code"]
                if dim == "group":
                    if code != "ALL":
                        continue  # audit-only groupings; ALL covers the total
                    dim = "all"
                if dim == "unassigned":
                    dim = "location"
                mine = ours.get((dim, code))
                if mine is None:
                    logger.error("%s: no row for %s %r", name, dim, code)
                    bad += 1
                    continue
                cols = [c for c in theirs if c not in ("dimension", "code", "name")]
                missing = set(cols) - set(keys)
                if missing:
                    raise ValueError(f"{name}: measures not ported: {sorted(missing)}")
                for c in cols:
                    checked += 1
                    if int(theirs[c]) != int(mine[c]):
                        bad += 1
                        if bad <= 20:
                            logger.error("%s %s %r %s: ours %s, Atlas %s", name, dim, code, c, mine[c], theirs[c])
    logger.info("%s: %d cells compared, %d differ", topic_name, checked, bad)
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the Atlas audit tables")
    args = parser.parse_args()
    path = interviews.fetch()
    failures = 0
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        load(con, str(path))
        for topic in TOPICS:
            flag_table(con, topic)
            keys, rows = count(con, topic)
            if args.check:
                failures += check(topic.name, keys, rows)
            out = OUT_DIR / f"voices_{topic.name}.json"
            out.write_text(json.dumps(site_json(topic, keys, rows, SOURCE, examples(con, topic.name)), indent=1, ensure_ascii=False))
            logger.info("Wrote %s", out)
    return 1 if failures else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    sys.exit(main())
