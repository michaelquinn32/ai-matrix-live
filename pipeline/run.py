"""AI Matrix Live data pipeline.

Detects new AEI releases on HuggingFace, downloads data, applies the
methodology from Simpson (2025), and outputs JSON for the website.

Usage:
    uv run python pipeline/run.py              # Incremental (new releases only)
    uv run python pipeline/run.py --seed       # Process all releases (initial seed)
    uv run python pipeline/run.py --force      # Reprocess all, overwrite outputs
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import list_repo_tree

from pipeline.methodology import (
    fetch_world_bank_country_metadata,
    fetch_world_bank_population,
    fetch_world_bank_working_age_share,
    is_monthly_schema,
    process_release,
    split_periods,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
SITE_DATA_DIR = ROOT / "site" / "public" / "data"
CACHE_DIR = ROOT / "pipeline" / "cache"
LAST_RELEASE_FILE = ROOT / "pipeline" / "last_release.txt"

# ---------------------------------------------------------------------------
# Release detection
# ---------------------------------------------------------------------------

# Release folders are named release_YYYY_MM_DD.
RELEASE_PATTERN = re.compile(r"^release_(\d{4}_\d{2}_\d{2})$")

# Releases before this one carry no country-level data and are ignored.
# Any later release must contain a readable claude_ai CSV, or the run fails:
# a silent skip once hid release_2026_06_26 for five months.
FIRST_COUNTRY_RELEASE = "release_2025_09_15"

# Weekly schema: aei_raw_claude_ai_<start>_to_<end>.csv
# Monthly schema: aei_claude_ai_<release date>.csv
CLAUDE_AI_CSV = re.compile(r"/aei_(?:raw_)?claude_ai_[^/]*\.csv$")


class ReleaseFormatError(RuntimeError):
    """A release folder exists but holds no country data the pipeline can read."""


def find_raw_csv_path(release: str, all_paths: set[str]) -> str | None:
    """Find the claude_ai CSV within a release folder (searched recursively)."""
    for path in sorted(all_paths):
        if path.startswith(f"{release}/") and CLAUDE_AI_CSV.search(path):
            return path
    return None


def discover_releases() -> tuple[list[str], set[str]]:
    """List AEI release folders on HuggingFace that hold country data.

    Returns:
        (sorted release folder names, every path in the dataset repo)

    Raises:
        ReleaseFormatError: a release newer than FIRST_COUNTRY_RELEASE has no
            claude_ai CSV, which means the published layout changed.
    """
    all_items = list(
        list_repo_tree("Anthropic/EconomicIndex", repo_type="dataset", recursive=True)
    )
    paths = {item.path for item in all_items}
    folders = sorted(
        {p.split("/")[0] for p in paths if RELEASE_PATTERN.match(p.split("/")[0])}
    )

    valid = []
    unreadable = []
    for release in folders:
        if release < FIRST_COUNTRY_RELEASE:
            continue
        if find_raw_csv_path(release, paths) is None:
            unreadable.append(release)
        else:
            valid.append(release)
            logger.info("Found release: %s", release)

    if unreadable:
        raise ReleaseFormatError(
            f"Release folder(s) with no recognisable claude_ai CSV: {unreadable}. "
            "The published file layout has changed; update CLAUDE_AI_CSV."
        )
    return valid, paths


def get_processed_releases() -> set[str]:
    """Read the set of already-processed release IDs."""
    if not LAST_RELEASE_FILE.exists():
        return set()
    return set(LAST_RELEASE_FILE.read_text().strip().splitlines())


def save_processed_releases(releases: set[str]) -> None:
    """Write the set of processed release IDs."""
    LAST_RELEASE_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAST_RELEASE_FILE.write_text("\n".join(sorted(releases)) + "\n")


# ---------------------------------------------------------------------------
# Population data with caching
# ---------------------------------------------------------------------------


def get_population() -> pd.DataFrame:
    """Fetch population data, using cache as fallback."""
    return _cached_world_bank(fetch_world_bank_population, "population.json")


def get_working_age_share() -> pd.DataFrame:
    """Fetch working-age population shares, using cache as fallback."""
    return _cached_world_bank(fetch_world_bank_working_age_share, "working_age.json")


def _cached_world_bank(fetch, cache_name: str) -> pd.DataFrame:
    cache_path = CACHE_DIR / cache_name

    try:
        population = fetch(year=2023)
        # Cache for resilience
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        population.to_json(cache_path, orient="records", indent=2)
        logger.info("World Bank data cached to %s", cache_path)
        return population
    except Exception:
        logger.warning("World Bank API failed, falling back to cache")
        if cache_path.exists():
            return pd.read_json(cache_path, orient="records")
        raise RuntimeError(
            f"World Bank API unreachable and no cache at {cache_path}"
        )


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------

# Fields to include in the JSON output for each country
COUNTRY_FIELDS = [
    "iso3",
    "country_name",
    "geo_id",
    "region",
    "income_level",
    "stage",
    "stage_name",
    "stage_rule",
    "access_score",
    "agency_composite",
    "usage_count",
    "population",
    "usage_share",
    "usage_index",
    "co_creation",
    "collab_directive",
    "task_success_rate",
    "education_years_mean",
    "usecase_coursework",
    "usecase_work",
    "usecase_personal",
    "norm_co_creation",
    "norm_directive_inv",
    "norm_task_success",
    "norm_education",
]


def results_to_json(df: pd.DataFrame, release_id: str) -> list[dict]:
    """Convert a processed release DataFrame to JSON-serializable records."""
    # Filter to countries with valid scores
    valid = df.dropna(subset=["access_score", "agency_composite", "stage"]).copy()

    # Select available fields
    available = [f for f in COUNTRY_FIELDS if f in valid.columns]
    output = valid[available].copy()

    # Convert Int64 to int for JSON
    if "stage" in output.columns:
        output["stage"] = output["stage"].astype(int)

    # Round floats for readability
    float_cols = output.select_dtypes(include=["float64"]).columns
    output[float_cols] = output[float_cols].round(6)

    records = output.to_dict(orient="records")

    # Clean NaN values (JSON doesn't support NaN)
    for record in records:
        for key, value in list(record.items()):
            if pd.isna(value):
                record[key] = None

    return records


def extract_date_range(raw_csv_path: str) -> tuple[str, str]:
    """Extract the collection dates from a weekly-schema CSV file name."""
    match = re.search(r"(\d{4}-\d{2}-\d{2})_to_(\d{4}-\d{2}-\d{2})", raw_csv_path)
    if not match:
        raise ValueError(f"No date range in file name: {raw_csv_path}")
    return match.group(1), match.group(2)


def period_label(date_start: str) -> str:
    """Month the data was collected, e.g. '2025-08-04' -> 'Aug 2025'."""
    return pd.Timestamp(date_start).strftime("%b %Y")


# How each schema samples conversations. Shown on the site so readers can
# see why the monthly waves are not directly comparable with the weekly ones.
SAMPLES = {
    "week": "Claude.ai conversations (Free, Pro, Max), one week",
    "month": "Claude.ai and Cowork conversations (Free, Pro, Max), one calendar month",
}


def write_outputs(
    all_wave_data: dict[str, list[dict]],
    wave_metadata: dict[str, dict],
) -> None:
    """Write countries.json and waves.json to the site data directory."""
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # countries.json: latest wave only
    latest_release = sorted(all_wave_data.keys())[-1]
    countries = all_wave_data[latest_release]
    countries_path = SITE_DATA_DIR / "countries.json"
    with open(countries_path, "w") as f:
        json.dump(
            {
                "release": latest_release,
                "metadata": wave_metadata[latest_release],
                "countries": countries,
            },
            f,
            indent=2,
        )
    logger.info("Wrote %s (%d countries)", countries_path, len(countries))

    # Flag each wave whose sampling period differs from the wave before it.
    previous_period = None
    for release_id in sorted(all_wave_data.keys()):
        period = wave_metadata[release_id].get("period")
        wave_metadata[release_id]["series_break"] = (
            previous_period is not None and period != previous_period
        )
        previous_period = period

    # waves.json: all waves cumulative
    waves = []
    for release_id in sorted(all_wave_data.keys()):
        waves.append(
            {
                "release": release_id,
                "metadata": wave_metadata[release_id],
                "countries": all_wave_data[release_id],
            }
        )

    waves_path = SITE_DATA_DIR / "waves.json"
    with open(waves_path, "w") as f:
        json.dump(waves, f, indent=2)
    logger.info("Wrote %s (%d waves)", waves_path, len(waves))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Matrix Live data pipeline")
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Process all releases (initial seed, skip already-processed check)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess all releases, overwrite outputs",
    )
    args = parser.parse_args()

    # Discover releases
    logger.info("Discovering AEI releases on HuggingFace...")
    try:
        releases, all_paths = discover_releases()
    except ReleaseFormatError as err:
        logger.error("%s", err)
        return 1
    if not releases:
        logger.error("No country-level AEI releases found")
        return 1

    logger.info("Found %d country-level releases: %s", len(releases), releases)

    # Determine which releases to process
    processed = get_processed_releases()
    if args.seed or args.force:
        to_process = releases
    else:
        to_process = [r for r in releases if r not in processed]

    if not to_process:
        logger.info("No new releases to process")
        return 0

    logger.info("Will process %d release(s): %s", len(to_process), to_process)

    # Fetch population data and country metadata (region, income level)
    population = get_population()
    working_age = get_working_age_share()
    metadata_cache_path = CACHE_DIR / "country_metadata.json"
    try:
        country_meta = fetch_world_bank_country_metadata()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        country_meta.to_json(metadata_cache_path, orient="records", indent=2)
    except Exception:
        logger.warning("World Bank metadata API failed, falling back to cache")
        if metadata_cache_path.exists():
            country_meta = pd.read_json(metadata_cache_path, orient="records")
        else:
            country_meta = pd.DataFrame(columns=["iso2", "region", "income_level"])

    # Process each release
    all_wave_data: dict[str, list[dict]] = {}
    wave_metadata: dict[str, dict] = {}

    # Load existing waves.json if doing incremental update
    waves_path = SITE_DATA_DIR / "waves.json"
    if not (args.seed or args.force) and waves_path.exists():
        with open(waves_path) as f:
            existing_waves = json.load(f)
        for wave in existing_waves:
            all_wave_data[wave["release"]] = wave["countries"]
            wave_metadata[wave["release"]] = wave["metadata"]
        logger.info("Loaded %d existing waves from waves.json", len(all_wave_data))

    for release in to_process:
        logger.info("Processing %s...", release)
        csv_path = find_raw_csv_path(release, all_paths)

        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(
            "Anthropic/EconomicIndex", csv_path, repo_type="dataset"
        )
        raw_df = pd.read_csv(local_path, low_memory=False)
        logger.info("Downloaded %s (%d rows)", csv_path, len(raw_df))

        monthly = is_monthly_schema(raw_df)
        for date_start, date_end, part in split_periods(raw_df):
            # Weekly releases form one wave keyed by release date. Monthly
            # releases form one wave per month, keyed by the month's start.
            if monthly:
                wave_id = date_start.replace("-", "_")
            else:
                wave_id = release.replace("release_", "")
                date_start, date_end = extract_date_range(csv_path)

            results = process_release(part, population, wave_id, working_age)

            # Join region and income level metadata (by geo_id = ISO-2)
            if len(country_meta) > 0 and "iso2" in country_meta.columns:
                results = results.merge(
                    country_meta[["iso2", "region", "income_level"]],
                    left_on="geo_id",
                    right_on="iso2",
                    how="left",
                )
                if "iso2" in results.columns:
                    results = results.drop(columns=["iso2"])

            agency_components = [c for c in results.columns if c.startswith("norm_")]
            period = "month" if monthly else "week"
            metadata = {
                "date_start": date_start,
                "date_end": date_end,
                "label": period_label(date_start),
                "period": period,
                "sample": SAMPLES[period],
                "source_release": release,
                "country_count": len(
                    results.dropna(subset=["access_score", "agency_composite"])
                ),
                "agency_components": agency_components,
                "agency_component_count": len(agency_components),
            }

            all_wave_data[wave_id] = results_to_json(results, wave_id)
            wave_metadata[wave_id] = metadata
            logger.info(
                "Processed %s (%s): %d countries, %d agency components",
                wave_id,
                metadata["label"],
                metadata["country_count"],
                len(agency_components),
            )

    # Write outputs
    write_outputs(all_wave_data, wave_metadata)

    # Update processed releases
    processed.update(to_process)
    save_processed_releases(processed)

    logger.info("Pipeline complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
