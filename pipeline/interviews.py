"""Build the stated-preference layer from Anthropic's public interview transcripts.

Source: "Your thoughts on AI" (Anthropic, 2026), version 1. Anthropic Interviewer
talked with people on Claude from September 29 to October 7, 2026. Of 490,074
interviews, 187,098 participants agreed to public release. Licence CC BY 4.0.

We use only Anthropic's own tags and the country field, never the transcript
text. Each tag list gives one "main" tag per level of its hierarchy; we keep
the top level. For each country with enough interviews we publish the share
of interviews whose main answer falls in each top-level category, for two
questions:

- "What they'd want Anthropic to do" (asks)
- "The last thing they used AI for" (uses)

The dataset is pinned by SHA-256. Update the constants when a new version
ships, then rerun. The prose on site/src/pages/voices.astro quotes specific
countries from this data; recheck it after an update.

Usage: uv run python -m pipeline.interviews
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import urllib.request
from pathlib import Path

import duckdb
import pycountry

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "site" / "public" / "data" / "interviews.json"
CACHE = ROOT / "pipeline" / "cache" / "interviews_v1.parquet"

VERSION = "1"
RELEASED = "2026-12-10"
URL = "https://institute.anthropic.com/your-thoughts-on-ai/download/transcripts.parquet"
SHA256 = "c6a4adeccad7c77bf381f6081ddfc36222e8c66aa836340e70b9acd4529a6e70"

# Same floor the AEI pipeline applies to conversations per country.
MIN_INTERVIEWS = 200

# The AEI wave the site compares against: the latest before the interviews ran.
CLAUDE_WAVE = "2026_05_01"

QUESTIONS = {
    "asks": "What they want from Anthropic",
    "uses": "What they used AI for",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch() -> Path:
    """Return the cached transcripts file, downloading it if absent."""
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        partial = CACHE.with_suffix(".part")
        logger.info("Downloading %s", URL)
        with urllib.request.urlopen(URL, timeout=600) as resp, partial.open("wb") as out:
            shutil.copyfileobj(resp, out)
        partial.rename(CACHE)
    actual = _sha256(CACHE)
    if actual != SHA256:
        raise ValueError(f"{CACHE} has SHA-256 {actual}, expected {SHA256}. Delete it, or update the pin.")
    return CACHE


def _iso3(code: str) -> str | None:
    if code == "XK":
        return "XKX"
    country = pycountry.countries.get(alpha_2=code)
    return country.alpha_3 if country else None


def shares(path: Path, tag_list: str) -> tuple[dict[str, dict], list[str]]:
    """Per-country interview counts and top-level category shares for one tag list."""
    con = duckdb.connect()
    rows = con.execute(
        """
        WITH answers AS (
            SELECT id, country, t.path[1] AS category
            FROM (SELECT id, country, unnest(tags) AS t FROM read_parquet(?))
            WHERE t.list = ? AND t.rank = 'main' AND len(t.path) = 1
        )
        SELECT country, category, count(*) AS k, sum(count(*)) OVER (PARTITION BY country) AS n
        FROM answers
        WHERE country IS NOT NULL
        GROUP BY country, category
        """,
        [str(path), tag_list],
    ).fetchall()
    if not rows:
        raise ValueError(f"No main top-level tags for list {tag_list!r}; has the schema changed?")
    dupes = con.execute(
        """
        SELECT count(*) FROM (
            SELECT id FROM (SELECT id, unnest(tags) AS t FROM read_parquet(?))
            WHERE t.list = ? AND t.rank = 'main' AND len(t.path) = 1
            GROUP BY id HAVING count(*) > 1
        )
        """,
        [str(path), tag_list],
    ).fetchone()[0]
    if dupes:
        raise ValueError(f"{dupes} interviews have more than one main top-level tag in {tag_list!r}")

    out: dict[str, dict] = {}
    categories: set[str] = set()
    for country, category, k, n in rows:
        categories.add(category)
        if n < MIN_INTERVIEWS:
            continue
        entry = out.setdefault(country, {"n": int(n), "shares": {}})
        entry["shares"][category] = round(k / n, 4)
    return out, sorted(categories)


def build() -> dict:
    path = fetch()
    countries: dict[str, dict] = {}
    categories: dict[str, list[str]] = {}
    unmapped: set[str] = set()
    for key, tag_list in QUESTIONS.items():
        per_country, categories[key] = shares(path, tag_list)
        for code, entry in per_country.items():
            iso3 = _iso3(code)
            if iso3 is None:
                unmapped.add(code)
                continue
            row = countries.setdefault(iso3, {"iso3": iso3})
            row[f"{key}_n"] = entry["n"]
            row[key] = {c: entry["shares"].get(c, 0.0) for c in categories[key]}
        logger.info("%s: %d countries with at least %d interviews", key, len(per_country), MIN_INTERVIEWS)
    if unmapped:
        logger.warning("Dropped country codes with no ISO-3 match: %s", sorted(unmapped))

    return {
        "claude_wave": CLAUDE_WAVE,
        "source": {
            "name": "Anthropic, Your thoughts on AI",
            "version": VERSION,
            "released": RELEASED,
            "period": "2026-09-29 to 2026-10-07",
            "url": URL,
            "sha256": SHA256,
            "page": "https://institute.anthropic.com/your-thoughts-on-ai/",
            "license": "CC BY 4.0",
            "changes": "Country-level shares of Anthropic's top-level main tags; no transcript text is used.",
        },
        "min_interviews": MIN_INTERVIEWS,
        "questions": {key: {"tag_list": QUESTIONS[key], "categories": categories[key]} for key in QUESTIONS},
        "countries": sorted(countries.values(), key=lambda r: r["iso3"]),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    data = build()
    OUTPUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    logger.info("Wrote %d countries to %s", len(data["countries"]), OUTPUT)
