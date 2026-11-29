"""Build the cross-vendor comparison data for the Beyond Claude page.

Joins two public country-level datasets to ISO 3166-1 alpha-3 codes:

- Microsoft AI Economy Institute, Global AI Diffusion Report: share of people
  aged 15-64 who used any generative AI product (MIT licence).
- OpenAI Signals: per-capita message rank by country, and the share of
  consumer ChatGPT messages that ask, do, or express (CC BY 4.0).

Both sources are pinned. Update the constants below when a new edition ships,
then rerun. The site compares these values with the Claude wave named in
CLAUDE_WAVE, so keep the periods close. The prose on site/src/pages/compare.astro
quotes specific countries from this data; recheck it after an update.

Usage: uv run python -m pipeline.external
"""

from __future__ import annotations

import io
import json
import logging
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import pycountry

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).resolve().parent.parent / "site" / "public" / "data" / "external.json"

MICROSOFT_COMMIT = "507c31611c2af77abf44de43036f3ea1d599c248"
MICROSOFT_URL = (
    "https://raw.githubusercontent.com/microsoft/ai-diffusion-report/"
    f"{MICROSOFT_COMMIT}/data/AI_Diffusion_Q22026_Update.csv"
)
MICROSOFT_COLUMN = "Q2 2026 AI Diffusion"
# The file is Mac Roman, not UTF-8 ("Türkiye" is byte 0x9F).
MICROSOFT_ENCODING = "mac_roman"
MICROSOFT_NAMES = {
    "South Korea": "KOR",
    "Taiwan": "TWN",
    "Congo (DRC)": "COD",
    "Congo": "COG",
    "Cote D'Ivoire": "CIV",
    "Bosnia And Herzegovina": "BIH",
    "Czech Republic": "CZE",
    "Türkiye": "TUR",
}

OPENAI_URL = "https://cdn.openai.com/signals/data-download-csv.zip"
OPENAI_VERSION = "3.0"
OPENAI_QUARTER = "2026-04-01"
OPENAI_MONTHS = ["2026-04-01", "2026-05-01"]

CLAUDE_WAVE = "2026_05_01"


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as resp:
        return resp.read()


def _iso3_from_name(name: str) -> str:
    if name in MICROSOFT_NAMES:
        return MICROSOFT_NAMES[name]
    try:
        return pycountry.countries.lookup(name).alpha_3
    except LookupError:
        matches = pycountry.countries.search_fuzzy(name)
        if len(matches) != 1:
            raise ValueError(f"Cannot map Microsoft economy {name!r} to ISO-3; add it to MICROSOFT_NAMES")
        return matches[0].alpha_3


def _iso3_from_iso2(code: str) -> str | None:
    if code == "XK":
        return "XKX"
    country = pycountry.countries.get(alpha_2=code)
    return country.alpha_3 if country else None


def microsoft() -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(_download(MICROSOFT_URL)), encoding=MICROSOFT_ENCODING)
    if MICROSOFT_COLUMN not in raw.columns:
        raise ValueError(f"Microsoft file has no column {MICROSOFT_COLUMN!r}: {list(raw.columns)}")
    edition_cols = [c for c in raw.columns if c.endswith("AI Diffusion")]
    out = pd.DataFrame(
        {
            "iso3": raw["Economy"].map(_iso3_from_name),
            "ms_user_share": raw[MICROSOFT_COLUMN].str.rstrip("%").astype(float) / 100,
            # Groups of economies share one regional estimate in every edition.
            "ms_shared": raw.groupby(edition_cols)["Economy"].transform("size") > 1,
        }
    )
    if out["iso3"].duplicated().any():
        raise ValueError(f"Duplicate ISO-3 codes: {out.loc[out['iso3'].duplicated(), 'iso3'].tolist()}")
    logger.info("Microsoft: %d economies, %d with shared regional values", len(out), out["ms_shared"].sum())
    return out


def openai() -> pd.DataFrame:
    archive = zipfile.ZipFile(io.BytesIO(_download(OPENAI_URL)))

    def read(stem: str) -> pd.DataFrame:
        names = [n for n in archive.namelist() if n.endswith(f"/{stem}.csv") or n == f"{stem}.csv"]
        if len(names) != 1:
            raise ValueError(f"Expected one {stem}.csv in the OpenAI archive, found {names}")
        # keep_default_na=False: Namibia's ISO-2 code "NA" is not a missing value.
        return pd.read_csv(archive.open(names[0]), keep_default_na=False, na_values=[""])

    ranks = read("share_of_messages_by_country_quarter_rank")
    ranks = ranks[ranks["quarter"] == OPENAI_QUARTER]
    if ranks.empty:
        raise ValueError(f"No OpenAI ranks for quarter {OPENAI_QUARTER}")
    ranks = ranks.assign(iso3=ranks["country"].map(_iso3_from_iso2), openai_rank_n=len(ranks))

    intent = read("share_of_messages_by_work_related_ask_do_express_country_month")
    work = read("share_of_messages_by_work_related_country_month")
    intent = intent[intent["month"].isin(OPENAI_MONTHS)]
    work = work[work["month"].isin(OPENAI_MONTHS)].rename(columns={"share_of_messages": "p_work"})
    # OpenAI splits intent by work-related status. Weight the two halves by
    # each country's work share to get one overall share per intent.
    joined = intent.merge(work, on=["month", "country", "work_related"])
    complete = joined.groupby(["month", "country"])["ask_do_express"].transform("size") == 6
    joined = joined[complete]
    joined["weighted"] = joined["share_of_messages"] * joined["p_work"]
    overall = joined.groupby(["month", "country", "ask_do_express"])["weighted"].sum().unstack()
    overall = overall.groupby("country").mean().reset_index()
    overall = overall.rename(columns={"asking": "openai_asking", "doing": "openai_doing", "expressing": "openai_expressing"})
    overall["iso3"] = overall["country"].map(_iso3_from_iso2)

    out = ranks[["iso3", "rank", "openai_rank_n"]].rename(columns={"rank": "openai_rank"}).merge(
        overall[["iso3", "openai_asking", "openai_doing", "openai_expressing"]], on="iso3", how="outer"
    )
    logger.info("OpenAI: %d ranked countries, %d with intent shares", ranks["iso3"].notna().sum(), overall["iso3"].notna().sum())
    return out.dropna(subset=["iso3"])


def build() -> dict:
    merged = microsoft().merge(openai(), on="iso3", how="outer")
    rows = []
    for rec in merged.sort_values("iso3").to_dict(orient="records"):
        row = {"iso3": rec["iso3"]}
        for key, val in rec.items():
            if key == "iso3" or pd.isna(val):
                continue
            if key in ("openai_rank", "openai_rank_n"):
                row[key] = int(val)
            elif key == "ms_shared":
                row[key] = bool(val)
            else:
                row[key] = round(float(val), 4)
        rows.append(row)
    return {
        "claude_wave": CLAUDE_WAVE,
        "sources": {
            "microsoft": {
                "name": "Microsoft AI Economy Institute, Global AI Diffusion Report",
                "edition": "Q2 2026 (published September 2026)",
                "period": "June 2026",
                "metric": "Share of people aged 15-64 who used a generative AI product",
                "url": MICROSOFT_URL,
                "page": "https://github.com/microsoft/ai-diffusion-report",
                "license": "MIT",
            },
            "openai": {
                "name": f"OpenAI Signals v{OPENAI_VERSION}",
                "period": "April-May 2026 (intent); Q2 2026 (rank)",
                "metric": "Per-capita message rank; share of consumer ChatGPT messages asking, doing, or expressing",
                "url": OPENAI_URL,
                "page": "https://openai.com/signals/data/",
                "license": "CC BY 4.0",
            },
        },
        "countries": rows,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    data = build()
    OUTPUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    logger.info("Wrote %d countries to %s", len(data["countries"]), OUTPUT)
