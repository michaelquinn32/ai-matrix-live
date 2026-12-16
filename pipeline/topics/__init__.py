"""Count topic measures from Anthropic's public interview tags.

This engine rebuilds the measures in Ewan Simpson's AI Interview Atlas from the
same pinned release that pipeline/interviews.py uses. A topic module (one per
subject, such as education) declares three things:

- FLAGS: per-interview yes/no flags, each true when a tag list carries a label.
- DERIVED: further per-interview flags, written as DuckDB expressions.
- MEASURES: each measure is a DuckDB condition. Its count is the number of
  interviews that meet it. A measure's base is just another measure.

Counts are summed by interview location, by interview language and over the
whole release. Regions are sums of location rows, so each regional share is a
pooled count over a pooled base. Every interview counts at most once per measure.

Usage:
    uv run python -m pipeline.topics            # write site JSON
    uv run python -m pipeline.topics --check    # also compare with the Atlas audit tables
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pycountry

# Short names for the nine tag lists the Atlas reads.
PROMPTS = {
    "recent": "What they used AI for",
    "memory": "What the moment was about",
    "help": "What the better time was about",
    "problem": "What the worse time was about",
    "issue": "What went wrong",
    "change": "The part of life they'd like changed",
    "goal": "The kind of change they want",
    "preserve": "What they'd keep as it is",
    "reason": "Why they'd keep it",
}

# The four questions about an experience of AI use.
ACTS = ["recent", "memory", "help", "problem"]

EXPECTED_INTERVIEWS = 187_098

# Member lists. Sources: https://european-union.europa.eu and
# https://www.oecd.org/en/about/members-partners.html
REGIONS = {
    "EU": ("European Union (EU-27)", "AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE"),
    "OECD": ("OECD", "AU AT BE CA CL CO CR CZ DK EE FI FR DE GR HU IS IE IL IT JP KR LV LT LU MX NL NZ NO PL PT SK SI ES SE CH TR GB US"),
    "XC": ("Central Asia", "KZ KG TJ UZ"),
}
REGION_TOTALS = {"EU": 40_782, "OECD": 118_609}

_LANGUAGE_NAMES = {"Modern Greek": "Greek", "Pushto": "Pashto", "Haitian": "Haitian Creole"}


@dataclass(frozen=True)
class Measure:
    """A measure the site shows, with the measure that serves as its base."""

    group: str
    key: str
    base: str
    label: str
    definition: str


@dataclass
class Topic:
    name: str
    title: str
    # (flag, questions, labels): true when any of the questions carries any of the labels.
    flags: list[tuple[str, list[str], list[str]]]
    derived: list[tuple[str, str]]
    measures: dict[str, str]
    display: list[Measure] = field(default_factory=list)


def atlas_display(topic: str) -> list[Measure]:
    """The measures the Atlas shows for a topic, with its labels and definitions."""
    data = json.loads((Path(__file__).with_name("atlas_measures.json")).read_text())
    return [Measure(**m) for m in data[topic]]


def lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def load(con: duckdb.DuckDBPyConnection, path: str) -> None:
    """Create the shared per-interview tables: meta and tags."""
    con.execute(f"CREATE OR REPLACE VIEW interviews AS SELECT * FROM read_parquet({lit(path)})")
    total, distinct = con.execute("SELECT count(*), count(DISTINCT id) FROM interviews").fetchone()
    if (total, distinct) != (EXPECTED_INTERVIEWS, EXPECTED_INTERVIEWS):
        raise ValueError(f"Expected {EXPECTED_INTERVIEWS} distinct interviews, found {total} rows and {distinct} IDs")
    con.execute(
        """CREATE OR REPLACE TEMP TABLE meta AS
           SELECT id, country AS place, language AS lang,
                  len(list_filter(turns, lambda t: t.role = 'user')) AS replies
           FROM interviews"""
    )
    question = "CASE t.list " + " ".join(f"WHEN {lit(q)} THEN {lit(k)}" for k, q in PROMPTS.items()) + " END"
    # The Atlas reads the second tag level, and the first level too for the change question.
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE tags AS
            SELECT id, q, t.path[-1] AS lab, t.rank = 'main' AS pri, len(t.path) AS depth
            FROM (SELECT id, t, {question} AS q FROM (SELECT id, unnest(tags) AS t FROM interviews))
            WHERE q IS NOT NULL AND (len(t.path) = 2 OR (q = 'change' AND len(t.path) = 1))"""
    )
    broken = con.execute(
        "SELECT q, depth, count(*) FROM (SELECT id, q, depth FROM tags GROUP BY ALL HAVING countif(pri) <> 1) GROUP BY ALL"
    ).fetchall()
    if broken:
        raise ValueError(f"Answers without exactly one main label: {broken}")


def flag_table(con: duckdb.DuckDBPyConnection, topic: Topic) -> None:
    """Build table f: one row per interview with the topic's flags."""
    agg = [f"max(lab) FILTER (WHERE q = '{q}' AND pri AND depth = 2) AS {q}_main" for q in PROMPTS]
    agg.append("max(lab) FILTER (WHERE q = 'change' AND pri AND depth = 1) AS domain_main")
    for name, questions, labels in topic.flags:
        qs = ", ".join(lit(q) for q in questions)
        ls = ", ".join(lit(lab) for lab in labels)
        agg.append(f"bool_or(q IN ({qs}) AND lab IN ({ls})) AS {name}")
    con.execute("CREATE OR REPLACE TEMP TABLE codes AS SELECT id, " + ", ".join(agg) + " FROM tags GROUP BY id")
    # Interviews with no relevant tag stay in every base as all-false rows.
    flags = ", ".join(f"coalesce(codes.{name}, false) AS {name}" for name, _, _ in topic.flags)
    mains = ", ".join(f"codes.{q}_main" for q in PROMPTS) + ", codes.domain_main"
    con.execute(f"CREATE OR REPLACE TEMP TABLE f0 AS SELECT meta.*, {mains}, {flags} FROM meta LEFT JOIN codes USING (id)")
    # Each derived flag may use the ones before it, so add them one layer at a time.
    for i, (name, expr) in enumerate(topic.derived):
        con.execute(f"CREATE OR REPLACE TEMP TABLE f{i + 1} AS SELECT *, ({expr}) IS TRUE AS {name} FROM f{i}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE f AS SELECT * FROM f{len(topic.derived)}")


def count(con: duckdb.DuckDBPyConnection, topic: Topic) -> tuple[list[str], list[dict]]:
    """Measure counts by location, by language and over all interviews."""
    clauses = ["count(*) AS interviews", "sum(replies) AS participant_replies"]
    clauses += [f'coalesce(countif({expr}), 0)::BIGINT AS "{key}"' for key, expr in topic.measures.items()]
    rel = con.execute(
        f"""SELECT CASE WHEN grouping(place) = 0 THEN 'location'
                        WHEN grouping(lang) = 0 THEN 'language' ELSE 'all' END AS dimension,
                   coalesce(place, lang, '') AS code, {", ".join(clauses)}
            FROM f GROUP BY GROUPING SETS ((place), (lang), ())"""
    )
    columns = [c[0] for c in rel.description]
    rows = [dict(zip(columns, r)) for r in rel.fetchall()]
    keys = columns[2:]
    locs = [r for r in rows if r["dimension"] == "location"]
    langs = [r for r in rows if r["dimension"] == "language"]
    (total,) = [r for r in rows if r["dimension"] == "all"]
    for key in keys:
        if not sum(r[key] for r in locs) == sum(r[key] for r in langs) == total[key]:
            raise AssertionError(f"{key}: location, language and overall totals disagree")
    return keys, rows


def iso3(code: str) -> str | None:
    if code == "XK":
        return "XKX"
    country = pycountry.countries.get(alpha_2=code)
    return country.alpha_3 if country else None


def language_name(code: str) -> str:
    lang = pycountry.languages.get(alpha_2=code) or pycountry.languages.get(alpha_3=code)
    if lang is None:
        return code
    name = re.sub(r" \(.*\)$", "", lang.name)
    return _LANGUAGE_NAMES.get(name, name)


def examples(con: duckdb.DuckDBPyConnection, topic: str) -> dict[str, dict]:
    """The Atlas examples for a topic, checked against the release.

    Each example is the Atlas author's AI-assisted English paraphrase of one
    participant reply. We check that the interview exists, that it took place
    in the stated country (or a member of the stated region), that its
    language matches, and that the cited turn is a participant reply with text.
    Returned keys are ISO-3 codes for countries and region codes for regions.
    """
    pinned = json.loads(Path(__file__).with_name("atlas_examples.json").read_text())[topic]
    ids = [e["id"] for e in pinned.values()]
    found = {
        i: (place, lang, {t["idx"]: t for t in turns})
        for i, place, lang, turns in con.execute(
            "SELECT id, country, language, turns FROM interviews WHERE list_contains(?, id)", [ids]
        ).fetchall()
    }
    out = {}
    for code, e in sorted(pinned.items()):
        if e["id"] not in found:
            raise ValueError(f"{topic} example for {code}: interview {e['id']} not in the release")
        place, lang, turns = found[e["id"]]
        members = REGIONS[code][1].split() if code in REGIONS else [code]
        if place not in members:
            raise ValueError(f"{topic} example for {code}: interview {e['id']} took place in {place}")
        if language_name(lang) != e["l"]:
            raise ValueError(f"{topic} example for {code}: language {lang}, Atlas says {e['l']}")
        turn = turns.get(e["n"])
        if turn is None or turn["role"] != "user" or not turn["text"].strip():
            raise ValueError(f"{topic} example for {code}: turn {e['n']} is not a participant reply")
        key = code if code in REGIONS else iso3(code)
        if key is None:
            raise ValueError(f"{topic} example for {code}: no ISO-3 code")
        out[key] = {"id": e["id"], "reply": e["n"], "language": e["l"], "text": e["p"]}
        if code in REGIONS:
            out[key]["where"] = e["where"]
    return out


def site_json(topic: Topic, keys: list[str], rows: list[dict], source: dict, picked: dict | None = None) -> dict:
    """Shape counts for the site: display measures only, with regions pooled."""
    wanted = ["interviews"] + sorted({k for m in topic.display for k in (m.key, m.base)} - {"interviews"})
    missing = set(wanted) - set(keys)
    if missing:
        raise ValueError(f"Display measures not defined: {sorted(missing)}")

    def pick(r: dict) -> list[int]:
        return [int(r[k]) for k in wanted]

    by_place = {r["code"]: r for r in rows if r["dimension"] == "location"}
    countries = []
    for code, r in sorted(by_place.items()):
        i3 = iso3(code) if code else None
        if i3:
            countries.append({"iso3": i3, "iso2": code, "counts": pick(r)})
    regions = []
    for code, (name, members) in REGIONS.items():
        members = members.split()
        summed = {k: sum(by_place[m][k] for m in members if m in by_place) for k in keys}
        expected = REGION_TOTALS.get(code)
        if expected is not None and summed["interviews"] != expected:
            raise AssertionError(f"{code}: {summed['interviews']} interviews, expected {expected}")
        regions.append({"code": code, "name": name, "members": members, "counts": pick(summed)})
    (total,) = [r for r in rows if r["dimension"] == "all"]
    languages = [
        {"code": r["code"], "name": language_name(r["code"]), "counts": pick(r)}
        for r in sorted(rows, key=lambda r: r["code"])
        if r["dimension"] == "language"
    ]
    return {
        "topic": topic.name,
        "title": topic.title,
        "source": source,
        "fields": wanted,
        "measures": [m.__dict__ for m in topic.display],
        "all": {"name": "All public interviews", "counts": pick(total)},
        "regions": regions,
        "countries": countries,
        "languages": languages,
        "examples": picked or {},
    }
