"""AI Matrix methodology: agency composite, stage assignment, and access calculation.

Replicates the methodology from Simpson (2025), "Decomposing the Capability
Overhang: Access, Agency, and the Geography of AI Adoption."
https://doi.org/10.2139/ssrn.5228571
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants from the paper
# ---------------------------------------------------------------------------

# Minimum conversation count for a country to be included
MIN_OBSERVATIONS = 200

# Minimum population to exclude microstates where per-capita metrics are unreliable
# (e.g., Seychelles with 120K population shows 20% per-capita usage from API traffic)
MIN_POPULATION = 500_000

# Stage assignment thresholds (Section 3.2 of the paper)
COURSEWORK_STAGE1_THRESHOLD = 0.30
WORK_STAGE2_THRESHOLD = 0.48
COURSEWORK_STAGE2_MAX = 0.25
PERSONAL_STAGE3_THRESHOLD = 0.38

# Residual agency composite cutpoints
AGENCY_STAGE2_CUTPOINT = 0.55
AGENCY_STAGE3_CUTPOINT = 0.42

# Collaboration clusters that constitute "co-creation"
CO_CREATION_CLUSTERS = frozenset({"task iteration", "learning", "validation"})

STAGE_NAMES = {
    1: "Full Dependency",
    2: "Elite Empowerment",
    3: "Passive Dependency",
    4: "Full Empowerment",
}

QUADRANT_LABELS = {
    1: "Low Access, Low Agency",
    2: "High Access, Low Agency",
    3: "Low Access, High Agency",
    4: "High Access, High Agency",
}


# ---------------------------------------------------------------------------
# Data extraction: long-format AEI CSV → country-level wide DataFrame
# ---------------------------------------------------------------------------


# Columns that identify the monthly schema introduced in release_2026_06_26.
MONTHLY_SCHEMA_COLUMNS = frozenset({"geo_level", "category_name", "metric_id", "value"})

# Monthly-schema collaboration metric suffix -> weekly-schema cluster name.
MONTHLY_COLLAB_CLUSTERS = {
    "directive": "directive",
    "feedback_loop": "feedback loop",
    "task_iteration": "task iteration",
    "learning": "learning",
    "validation": "validation",
    "none": "none",
}

# Monthly usage index anchoring: countries at or above this share of usage
# have precise published shares, and at least this many must exist.
ANCHOR_MIN_USAGE_SHARE = 0.01
MIN_ANCHOR_COUNTRIES = 5

# ISO-3 codes that pycountry does not know.
ISO3_TO_ISO2_EXCEPTIONS = {"XKX": "XK"}


def is_monthly_schema(df: pd.DataFrame) -> bool:
    """True for the monthly schema (release_2026_06_26 onward)."""
    return MONTHLY_SCHEMA_COLUMNS.issubset(df.columns)


def split_periods(df: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    """Split a raw release into its collection periods.

    Weekly-schema releases hold one period and carry no date columns, so they
    come back as a single part with empty dates; the caller takes the dates
    from the file name. Monthly-schema releases hold one or more calendar
    months, each returned separately.

    Returns:
        List of (date_start, date_end, part) in chronological order.
    """
    if not is_monthly_schema(df):
        return [("", "", df)]
    periods = df[["date_start", "date_end"]].drop_duplicates().sort_values("date_start")
    return [
        (str(row.date_start), str(row.date_end), df[df["date_start"] == row.date_start])
        for row in periods.itertuples()
    ]


def _iso3_to_iso2(code: str) -> str | None:
    import pycountry

    if code in ISO3_TO_ISO2_EXCEPTIONS:
        return ISO3_TO_ISO2_EXCEPTIONS[code]
    country = pycountry.countries.get(alpha_3=code)
    return country.alpha_2 if country else None


def _extract_monthly_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Extract country metrics from one period of the monthly schema.

    The monthly schema publishes shares, not conversation counts, so
    usage_count is absent and access comes from usage_share alone.
    Task success is no longer published.
    """
    country = df[(df["geo_level"] == "country") & (df["category_name"] == "overall")]
    wide = country.pivot_table(
        index="geo_id", columns="metric_id", values="value", aggfunc="first"
    )

    records: list[dict[str, Any]] = []
    for iso3, row in wide.iterrows():
        if pd.isna(row.get("usage_pct")):
            continue
        iso2 = _iso3_to_iso2(str(iso3))
        if iso2 is None:
            logger.warning("Unmapped ISO-3 code in monthly data: %s", iso3)
            continue
        record: dict[str, Any] = {
            "geo_id": iso2,
            "usage_share": row["usage_pct"] / 100.0,
            # Published to two decimals like usage_pct, but its values are
            # larger, so its rounding error is far smaller (<4% vs up to 25%).
            "usage_index_working_age": row.get("usage_per_capita_index"),
        }
        for suffix, cluster in MONTHLY_COLLAB_CLUSTERS.items():
            value = row.get(f"collaboration_{suffix}_pct")
            if pd.notna(value):
                record[f"collab_{cluster}"] = value / 100.0
        for use_case in ("coursework", "work", "personal"):
            value = row.get(f"use_case_{use_case}_pct")
            if pd.notna(value):
                record[f"usecase_{use_case}"] = value / 100.0
        education = row.get("human_education_years_mean")
        if pd.notna(education):
            record["education_years_mean"] = education
        records.append(record)

    result = pd.DataFrame(records)
    logger.info("Extracted monthly-schema metrics for %d countries", len(result))
    return result


def extract_country_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Extract country-level metrics from a long-format AEI raw CSV.

    Handles both schemas: the weekly schema (geography/facet/variable
    columns, through release_2026_03_24) and the monthly schema
    (geo_level/metric_id columns, from release_2026_06_26). A monthly
    release must be split with split_periods() first.

    Returns:
        Wide DataFrame with one row per country, geo_id as ISO-2, and
        columns for each metric needed by the methodology.
    """
    if is_monthly_schema(df):
        if df["date_start"].nunique() > 1:
            raise ValueError("Monthly data spans several periods; split it first")
        return _extract_monthly_metrics(df)

    country = df[(df["geography"] == "country") & (df["level"] == 0)].copy()

    records: list[dict[str, Any]] = []
    for geo_id, group in country.groupby("geo_id"):
        record: dict[str, Any] = {"geo_id": geo_id}

        # Usage count
        usage = group[
            (group["facet"] == "country") & (group["variable"] == "usage_count")
        ]
        if len(usage) > 0:
            record["usage_count"] = usage["value"].iloc[0]
        else:
            continue  # Skip countries with no usage data

        share = group[(group["facet"] == "country") & (group["variable"] == "usage_pct")]
        if len(share) > 0:
            record["usage_share"] = share["value"].iloc[0] / 100.0

        # Collaboration cluster percentages
        collab = group[
            (group["facet"] == "collaboration")
            & (group["variable"] == "collaboration_pct")
        ]
        for _, row in collab.iterrows():
            cluster = row["cluster_name"]
            if pd.notna(cluster):
                record[f"collab_{cluster}"] = row["value"] / 100.0

        # Use case percentages (coursework, work, personal)
        use_case = group[
            (group["facet"] == "use_case") & (group["variable"] == "use_case_pct")
        ]
        for _, row in use_case.iterrows():
            cluster = row["cluster_name"]
            if pd.notna(cluster) and cluster not in ("not_classified", "none"):
                record[f"usecase_{cluster}"] = row["value"] / 100.0

        # Task success rate
        task_success = group[
            (group["facet"] == "task_success")
            & (group["variable"] == "task_success_pct")
        ]
        for _, row in task_success.iterrows():
            cluster = row["cluster_name"]
            if cluster == "yes":
                record["task_success_rate"] = row["value"] / 100.0

        # Human education years (mean)
        education = group[
            (group["facet"] == "human_education_years")
            & (group["variable"] == "human_education_years_mean")
        ]
        if len(education) > 0:
            record["education_years_mean"] = education["value"].iloc[0]

        records.append(record)

    result = pd.DataFrame(records)

    # usage_pct is rounded to two decimals, which distorts small countries.
    # Recover the sample size from the largest country (least rounding) and
    # derive exact shares from the counts.
    if "usage_share" in result.columns and len(result) > 0:
        top = result.loc[result["usage_count"].idxmax()]
        sample_size = top["usage_count"] / top["usage_share"]
        result["usage_share"] = result["usage_count"] / sample_size

    logger.info("Extracted metrics for %d countries", len(result))
    return result


# ---------------------------------------------------------------------------
# Agency composite
# ---------------------------------------------------------------------------


def _min_max_normalize(series: pd.Series) -> pd.Series:
    """Min-max normalize a Series to [0, 1]."""
    smin = series.min()
    smax = series.max()
    if smax == smin:
        return pd.Series(0.5, index=series.index)
    return (series - smin) / (smax - smin)


def compute_agency_composite(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the agency composite score for each country.

    The composite is the mean of up to four min-max normalized components:
    1. Co-creation proportion (task iteration + learning + validation)
    2. Directive proportion (INVERTED -- higher = lower agency)
    3. Task success rate
    4. Prompt education level (human_education_years_mean)

    Components that are missing from the release are excluded from the
    average (the composite uses however many components are available).

    Args:
        df: Country metrics DataFrame from extract_country_metrics().

    Returns:
        DataFrame with added columns: co_creation, agency_composite,
        and the individual normalized components.
    """
    result = df.copy()

    # Co-creation = sum of task iteration, learning, validation proportions
    co_creation_cols = [
        f"collab_{c}" for c in CO_CREATION_CLUSTERS if f"collab_{c}" in result.columns
    ]
    if co_creation_cols:
        result["co_creation"] = result[co_creation_cols].sum(axis=1)
    else:
        result["co_creation"] = np.nan

    # Build list of available components
    components: list[str] = []

    # 1. Co-creation (normalized)
    if "co_creation" in result.columns and result["co_creation"].notna().any():
        result["norm_co_creation"] = _min_max_normalize(result["co_creation"].fillna(0))
        components.append("norm_co_creation")

    # 2. Directive (inverted -- higher directive = lower agency)
    if "collab_directive" in result.columns:
        result["norm_directive_inv"] = 1.0 - _min_max_normalize(
            result["collab_directive"].fillna(0)
        )
        components.append("norm_directive_inv")

    # 3. Task success rate
    if (
        "task_success_rate" in result.columns
        and result["task_success_rate"].notna().any()
    ):
        result["norm_task_success"] = _min_max_normalize(
            result["task_success_rate"].fillna(0)
        )
        components.append("norm_task_success")

    # 4. Education level
    if (
        "education_years_mean" in result.columns
        and result["education_years_mean"].notna().any()
    ):
        result["norm_education"] = _min_max_normalize(
            result["education_years_mean"].fillna(0)
        )
        components.append("norm_education")

    if not components:
        result["agency_composite"] = np.nan
        logger.warning("No agency components available")
        return result

    result["agency_composite"] = result[components].mean(axis=1)
    logger.info(
        "Computed agency composite from %d components: %s",
        len(components),
        components,
    )
    return result


# ---------------------------------------------------------------------------
# Access score (per-capita, log-transformed)
# ---------------------------------------------------------------------------


def compute_access_score(
    df: pd.DataFrame,
    population: pd.DataFrame,
    working_age: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute the access score: log per-capita usage relative to the world.

    access = log10(usage_share / population_share)

    usage_share is the country's share of all sampled conversations and
    population_share its share of world population. 0 means the world
    average per person; 1 means ten times it.

    The paper's form, log10(usage_count / population), differs from this by
    log10(sample_size / world_population), a constant within a release. So
    rankings and median-split quadrants are identical. The relative form is
    needed because the monthly schema publishes shares, not counts. It is
    also more honest across releases: every release samples a similar
    number of conversations, so absolute per-capita counts cannot grow.

    Args:
        df: Country metrics DataFrame with usage_share.
        population: DataFrame with columns: iso2, population. The World
            Bank aggregate "1W" (World) supplies world population.
        working_age: DataFrame with columns: iso2, working_age_share (percent
            of population aged 15-64), including "1W". Needed for monthly
            data, whose precise usage index is per working-age person; it is
            converted back to the total-population basis the paper uses.

    Returns:
        DataFrame with added columns: population, usage_index (1.0 = world
        average per person), access_score.
    """
    world = population.loc[population["iso2"] == "1W", "population"]
    if len(world) == 0:
        raise ValueError("Population data lacks the World aggregate (iso2 '1W')")
    world_population = float(world.iloc[0])

    result = df.merge(
        population[["iso2", "population"]],
        left_on="geo_id",
        right_on="iso2",
        how="left",
    )
    if "iso2" in result.columns:
        result = result.drop(columns=["iso2"])

    result["usage_index"] = result["usage_share"] / (result["population"] / world_population)

    if "usage_index_working_age" in result.columns:
        if working_age is None:
            raise ValueError("Monthly data needs working-age population shares")
        world_wa = working_age.loc[working_age["iso2"] == "1W", "working_age_share"]
        if len(world_wa) == 0:
            raise ValueError("Working-age data lacks the World aggregate (iso2 '1W')")
        result = result.merge(
            working_age[["iso2", "working_age_share"]],
            left_on="geo_id",
            right_on="iso2",
            how="left",
        ).drop(columns=["iso2"])
        converted = result["usage_index_working_age"] * (
            result["working_age_share"] / float(world_wa.iloc[0])
        )
        # Anthropic's index is relative to the population of the countries it
        # covers, not the world, so its level is off by a constant factor.
        # Countries with >= 1% of usage have precise shares (rounding < 0.5%);
        # anchor the level on them and keep the index's precision elsewhere.
        anchors = result["usage_share"] >= ANCHOR_MIN_USAGE_SHARE
        ratio = (result.loc[anchors, "usage_index"] / converted[anchors]).dropna()
        if len(ratio) < MIN_ANCHOR_COUNTRIES:
            raise ValueError(
                f"Only {len(ratio)} countries with >= {ANCHOR_MIN_USAGE_SHARE:.0%} "
                "of usage; cannot anchor the usage index"
            )
        scale = float(ratio.median())
        logger.info(
            "Anchored usage index on %d countries: scale %.3f (spread %.3f-%.3f)",
            len(ratio),
            scale,
            ratio.min(),
            ratio.max(),
        )
        converted = converted * scale
        # Fall back to the share-based index where the conversion is missing.
        result["usage_index"] = converted.where(converted.notna(), result["usage_index"])
        result = result.drop(columns=["working_age_share"])

    result["access_score"] = result["usage_index"].apply(
        lambda x: math.log10(x) if pd.notna(x) and x > 0 else np.nan
    )

    logger.info(
        "Computed access scores: %d with valid scores",
        result["access_score"].notna().sum(),
    )
    return result


# ---------------------------------------------------------------------------
# Stage assignment
# ---------------------------------------------------------------------------


def assign_stages(df: pd.DataFrame) -> pd.DataFrame:
    """Assign AI Matrix stages using the paper's sequential threshold rules.

    Rules applied in order:
    1. coursework share > 30% → Stage 1 (Full Dependency)
    2. work share > 48% AND coursework < 25% → Stage 2 (Elite Empowerment)
    3. personal share > 38% → Stage 3 (Passive Dependency)
    4. Residual: agency >= 0.55 → Stage 2; agency >= 0.42 → Stage 3; else Stage 1

    If use_case data is not available, falls back to agency-only assignment
    using the residual cutpoints.

    Args:
        df: DataFrame with agency_composite and optionally usecase_* columns.

    Returns:
        DataFrame with added columns: stage (int), stage_name (str),
        stage_rule (str describing which rule triggered).
    """
    result = df.copy()
    result["stage"] = np.nan
    result["stage_rule"] = ""

    has_usecase = (
        "usecase_coursework" in result.columns
        and result["usecase_coursework"].notna().any()
    )

    for idx in result.index:
        if pd.isna(result.loc[idx, "agency_composite"]):
            continue

        if has_usecase:
            coursework = result.loc[idx].get("usecase_coursework", 0) or 0
            work = result.loc[idx].get("usecase_work", 0) or 0
            personal = result.loc[idx].get("usecase_personal", 0) or 0

            # Rule 1: Coursework-dominated
            if coursework > COURSEWORK_STAGE1_THRESHOLD:
                result.loc[idx, "stage"] = 1
                result.loc[idx, "stage_rule"] = (
                    f"coursework={coursework:.0%} > {COURSEWORK_STAGE1_THRESHOLD:.0%}"
                )
                continue

            # Rule 2: Work-dominated
            if work > WORK_STAGE2_THRESHOLD and coursework < COURSEWORK_STAGE2_MAX:
                result.loc[idx, "stage"] = 2
                result.loc[idx, "stage_rule"] = (
                    f"work={work:.0%} > {WORK_STAGE2_THRESHOLD:.0%} "
                    f"& coursework={coursework:.0%} < {COURSEWORK_STAGE2_MAX:.0%}"
                )
                continue

            # Rule 3: Personal-dominated
            if personal > PERSONAL_STAGE3_THRESHOLD:
                result.loc[idx, "stage"] = 3
                result.loc[idx, "stage_rule"] = (
                    f"personal={personal:.0%} > {PERSONAL_STAGE3_THRESHOLD:.0%}"
                )
                continue

        # Rule 4: Residual -- classify by agency composite score
        agency = result.loc[idx, "agency_composite"]
        if agency >= AGENCY_STAGE2_CUTPOINT:
            result.loc[idx, "stage"] = 2
            result.loc[idx, "stage_rule"] = (
                f"residual: agency={agency:.3f} >= {AGENCY_STAGE2_CUTPOINT}"
            )
        elif agency >= AGENCY_STAGE3_CUTPOINT:
            result.loc[idx, "stage"] = 3
            result.loc[idx, "stage_rule"] = (
                f"residual: agency={agency:.3f} >= {AGENCY_STAGE3_CUTPOINT}"
            )
        else:
            result.loc[idx, "stage"] = 1
            result.loc[idx, "stage_rule"] = (
                f"residual: agency={agency:.3f} < {AGENCY_STAGE3_CUTPOINT}"
            )

    result["stage"] = result["stage"].astype("Int64")
    result["stage_name"] = result["stage"].map(STAGE_NAMES)

    logger.info(
        "Stage distribution: %s",
        result["stage_name"].value_counts().to_dict(),
    )
    return result


# ---------------------------------------------------------------------------
# ISO code mapping
# ---------------------------------------------------------------------------


def map_iso2_to_iso3(df: pd.DataFrame) -> pd.DataFrame:
    """Add ISO-3 codes and country names from ISO-2 geo_id.

    Args:
        df: DataFrame with geo_id column containing ISO-2 codes.

    Returns:
        DataFrame with added columns: iso3, country_name.
    """
    import pycountry

    iso3_map = {}
    name_map = {}
    for c in pycountry.countries:
        iso3_map[c.alpha_2] = c.alpha_3
        name_map[c.alpha_2] = c.name

    result = df.copy()
    result["iso3"] = result["geo_id"].map(iso3_map)
    result["country_name"] = result["geo_id"].map(name_map)

    unmapped = result[result["iso3"].isna()]["geo_id"].unique()
    if len(unmapped) > 0:
        logger.warning("Unmapped ISO-2 codes: %s", list(unmapped))

    return result


# ---------------------------------------------------------------------------
# Population data from World Bank API
# ---------------------------------------------------------------------------


def fetch_world_bank_population(year: int = 2023) -> pd.DataFrame:
    """Fetch country population data from the World Bank API.

    Returns:
        DataFrame with columns: iso2, country_name, population.
    """
    return _fetch_world_bank_indicator("SP.POP.TOTL", "population", year)


def fetch_world_bank_working_age_share(year: int = 2023) -> pd.DataFrame:
    """Fetch the percent of population aged 15-64 from the World Bank API.

    Returns:
        DataFrame with columns: iso2, country_name, working_age_share.
    """
    return _fetch_world_bank_indicator("SP.POP.1564.TO.ZS", "working_age_share", year)


def _fetch_world_bank_indicator(indicator: str, column: str, year: int) -> pd.DataFrame:
    """Fetch one World Bank indicator for every country and aggregate."""
    import requests

    url = (
        f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
        f"?format=json&per_page=400&date={year}"
    )

    all_records = []
    page = 1
    while True:
        resp = requests.get(f"{url}&page={page}", timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if len(data) < 2 or not data[1]:
            break

        for record in data[1]:
            if record["value"] is not None:
                all_records.append(
                    {
                        "iso2": record["country"]["id"],
                        "country_name": record["country"]["value"],
                        column: record["value"],
                    }
                )

        total_pages = data[0].get("pages", 1)
        if page >= total_pages:
            break
        page += 1

    result = pd.DataFrame(all_records)
    logger.info("Fetched %s for %d countries (year=%d)", indicator, len(result), year)
    return result


def fetch_world_bank_country_metadata() -> pd.DataFrame:
    """Fetch country region and income level from the World Bank API.

    Returns:
        DataFrame with columns: iso2, region, income_level.
    """
    import requests

    url = "https://api.worldbank.org/v2/country?format=json&per_page=400"
    all_records = []
    page = 1
    while True:
        resp = requests.get(f"{url}&page={page}", timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if len(data) < 2 or not data[1]:
            break

        for record in data[1]:
            region = record.get("region", {}).get("value", "")
            income = record.get("incomeLevel", {}).get("value", "")
            # Skip aggregates (region = "Aggregates")
            if region and region != "Aggregates":
                all_records.append(
                    {
                        "iso3": record["id"],
                        "iso2": record.get("iso2Code", ""),
                        "region": region,
                        "income_level": income,
                    }
                )

        total_pages = data[0].get("pages", 1)
        if page >= total_pages:
            break
        page += 1

    result = pd.DataFrame(all_records)
    logger.info("Fetched metadata for %d countries", len(result))
    return result


# ---------------------------------------------------------------------------
# Full pipeline: raw CSV → scored countries
# ---------------------------------------------------------------------------


def process_release(
    raw_df: pd.DataFrame,
    population: pd.DataFrame,
    release_id: str,
    working_age: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run the full methodology pipeline on a single AEI release.

    Args:
        raw_df: Raw AEI CSV loaded as a DataFrame.
        population: Population DataFrame from fetch_world_bank_population().
        release_id: Identifier for the release (e.g., "2026_01_15").

    Returns:
        DataFrame with one row per country containing all scores and stage
        assignments.
    """
    # Extract wide-format metrics
    metrics = extract_country_metrics(raw_df)

    # Filter by minimum observations. The monthly schema has no counts;
    # Anthropic applies its own sample floor before publishing a country.
    if "usage_count" in metrics.columns:
        metrics = metrics[metrics["usage_count"] >= MIN_OBSERVATIONS].copy()
        logger.info(
            "After MIN_OBSERVATIONS filter (%d): %d countries",
            MIN_OBSERVATIONS,
            len(metrics),
        )

    # Add ISO-3 codes and names
    metrics = map_iso2_to_iso3(metrics)

    # Compute agency composite
    metrics = compute_agency_composite(metrics)

    # Compute access score
    metrics = compute_access_score(metrics, population, working_age)

    # Filter out microstates where per-capita metrics are unreliable
    before = len(metrics)
    metrics = metrics[
        metrics["population"].isna() | (metrics["population"] >= MIN_POPULATION)
    ].copy()
    dropped = before - len(metrics)
    if dropped > 0:
        logger.info("Dropped %d microstates (population < %d)", dropped, MIN_POPULATION)

    # Assign stages
    metrics = assign_stages(metrics)

    # Add release metadata
    metrics["release_id"] = release_id

    return metrics
