"""
Internal Linking Opportunity Analyzer
Reads internal_linking_uni.xlsx and outputs internal_linking_opportunities.xlsx
with two sheets:
  1. Underlinked Pages      — priority pages that need more inlinks
  2. Link Recommendations   — source→target pairings sorted by urgency
"""

import re
import pandas as pd
import numpy as np

INPUT_FILE = "internal_linking_uni.xlsx"
OUTPUT_FILE = "internal_linking_opportunities.xlsx"

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "for", "to", "in", "with",
    "by", "on", "at", "is", "it", "this", "that", "as", "are", "be",
    "was", "has", "have", "its", "from", "your", "our", "their", "we",
    "how", "what", "which", "who", "more", "new", "all", "can", "will",
    "not", "but", "up", "out", "so", "do", "s", "en", "fr",
}

CATEGORY_PATTERNS = [
    "/clinical-microscopes/",
    "/life-science-microscopes/",
    "/slide-scanners/",
    "/material-science-microscopes/",
]


# ---------------------------------------------------------------------------
# Step 1 — Load & normalise
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_excel(filepath, dtype=str)

    # Normalise column names
    col_map = {}
    for col in df.columns:
        lower = col.strip().lower()
        if lower in ("address", "url"):
            col_map[col] = "url"
        elif lower == "title":
            col_map[col] = "title"
        elif lower == "crawl depth":
            col_map[col] = "crawl_depth"
        elif lower == "inlinks":
            col_map[col] = "inlinks"
        elif lower == "unique inlinks":
            col_map[col] = "unique_inlinks"
        elif lower == "link score":
            col_map[col] = "link_score"
    df = df.rename(columns=col_map)

    # Ensure required columns exist
    for req in ("url", "crawl_depth", "inlinks"):
        if req not in df.columns:
            raise ValueError(f"Required column '{req}' not found. Columns: {list(df.columns)}")

    if "title" not in df.columns:
        df["title"] = ""

    # Strip whitespace
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # Track which rows had blank inlinks
    df["inlinks_was_blank"] = df["inlinks"].isna() | (df["inlinks"] == "")

    # Convert numeric columns; blanks → 0
    df["inlinks"] = pd.to_numeric(df["inlinks"], errors="coerce").fillna(0).astype(int)
    df["crawl_depth"] = pd.to_numeric(df["crawl_depth"], errors="coerce").fillna(0).astype(int)

    # Fill blank titles with empty string
    df["title"] = df["title"].fillna("").astype(str)

    # Drop rows with no URL
    df = df[df["url"].notna() & (df["url"] != "")].reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Step 2 — Classify URLs
# ---------------------------------------------------------------------------

def is_sku_slug(slug: str) -> bool:
    """Return True if the slug looks like a SKU/GUID (not a human-readable name)."""
    if not slug:
        return True
    # All uppercase or digits → likely SKU
    if re.match(r'^[A-Z0-9\-_]+$', slug):
        return True
    # Looks like a UUID
    if re.match(r'^[0-9a-f\-]{20,}$', slug, re.I):
        return True
    # Too short to be a real product name
    if len(slug) < 4:
        return True
    # Starts with digit (likely model number, not name)
    if slug[0].isdigit():
        return True
    return False


def classify_url(url: str) -> str:
    url_lower = url.lower()

    # Category page check
    for pat in CATEGORY_PATTERNS:
        if pat in url_lower:
            return "CATEGORY_PAGE"
    if "microscopes" in url_lower:
        return "CATEGORY_PAGE"

    # Product page check
    if "/products/" in url_lower:
        # Extract the slug (last non-empty path segment)
        path = url_lower.split("?")[0].rstrip("/")
        segments = [s for s in path.split("/") if s]
        slug = segments[-1] if segments else ""
        if is_sku_slug(slug):
            return "FLAGGED"
        return "PRODUCT_PAGE"

    return "SUPPORTING_PAGE"


def classify_all(df: pd.DataFrame) -> pd.DataFrame:
    df["page_type"] = df["url"].apply(classify_url)
    return df


# ---------------------------------------------------------------------------
# Step 3 — Identify underlinked priority pages
# ---------------------------------------------------------------------------

def compute_urgency(df_priority: pd.DataFrame) -> pd.Series:
    """
    urgency = 0.5 * norm(crawl_depth) + 0.5 * norm(inverse_inlinks)
    Blank-inlink pages always get urgency = 1.0
    """
    cd = df_priority["crawl_depth"].astype(float)
    il = df_priority["inlinks"].astype(float)
    blank = df_priority["inlinks_was_blank"]

    # Normalise crawl depth (min-max)
    cd_min, cd_max = cd.min(), cd.max()
    if cd_max > cd_min:
        norm_cd = (cd - cd_min) / (cd_max - cd_min)
    else:
        norm_cd = pd.Series(0.0, index=cd.index)

    # Inverse inlinks → normalise
    inv_il = 1.0 / (il + 1.0)
    inv_min, inv_max = inv_il.min(), inv_il.max()
    if inv_max > inv_min:
        norm_inv_il = (inv_il - inv_min) / (inv_max - inv_min)
    else:
        norm_inv_il = pd.Series(0.0, index=il.index)

    urgency = (norm_cd * 0.5 + norm_inv_il * 0.5).round(4)

    # Override blank-inlink rows to maximum urgency
    urgency[blank] = 1.0

    return urgency


def find_underlinked(df: pd.DataFrame) -> pd.DataFrame:
    priority_mask = df["page_type"].isin(["PRODUCT_PAGE", "CATEGORY_PAGE"])
    df_priority = df[priority_mask].copy()

    if df_priority.empty:
        return df_priority

    # Median per type
    type_medians = df_priority.groupby("page_type")["inlinks"].median()
    df_priority["type_median"] = df_priority["page_type"].map(type_medians)

    # Global bottom 25th percentile
    p25 = df_priority["inlinks"].quantile(0.25)

    # Underlinked conditions
    cond_below_median = df_priority["inlinks"] < df_priority["type_median"]
    cond_deep = df_priority["crawl_depth"] >= 3
    cond_bottom25 = df_priority["inlinks"] <= p25
    cond_blank = df_priority["inlinks_was_blank"]

    df_priority["is_underlinked"] = (
        cond_below_median | cond_deep | cond_bottom25 | cond_blank
    )

    df_underlinked = df_priority[df_priority["is_underlinked"]].copy()
    df_underlinked["urgency_score"] = compute_urgency(df_underlinked)
    df_underlinked = df_underlinked.sort_values(
        ["inlinks_was_blank", "urgency_score"], ascending=[False, False]
    ).reset_index(drop=True)

    return df_underlinked


# ---------------------------------------------------------------------------
# Step 4 — Find link opportunities
# ---------------------------------------------------------------------------

def extract_keywords(text: str, url: str = "") -> set:
    """Extract meaningful keywords from title text, falling back to URL slug."""
    if text and text.strip():
        source = text
    else:
        # Fall back to URL slug
        path = url.lower().split("?")[0].rstrip("/")
        segments = [s for s in path.split("/") if s]
        source = " ".join(segments[-2:]) if segments else ""

    tokens = re.findall(r"[a-z]+", source.lower())
    return {t for t in tokens if t not in STOPWORDS and len(t) > 2}


def build_relevance_reason(source_kws: set, target_kws: set, shared: set) -> str:
    shared_list = sorted(shared)[:3]
    terms = ", ".join(f'"{w}"' for w in shared_list)
    return f"Both pages share topic keywords: {terms}."


def find_opportunities(
    df_underlinked: pd.DataFrame, df_all: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    supporting = df_all[df_all["page_type"] == "SUPPORTING_PAGE"].copy()
    supporting["kws"] = supporting.apply(
        lambda r: extract_keywords(r["title"], r["url"]), axis=1
    )

    summary_rows = []
    rec_rows = []

    for _, target in df_underlinked.iterrows():
        t_kws = extract_keywords(target["title"], target["url"])
        urgency = target["urgency_score"]

        candidates = []
        for _, src in supporting.iterrows():
            if src["url"] == target["url"]:
                continue
            shared = src["kws"] & t_kws
            if not shared:
                continue
            candidates.append({
                "shared": shared,
                "kw_overlap": len(shared),
                "src_inlinks": src["inlinks"],
                "src_crawl": src["crawl_depth"],
                "src_url": src["url"],
                "src_title": src["title"],
            })

        # Sort: more keyword overlap first, then more inlinks, then shallower
        candidates.sort(key=lambda c: (-c["kw_overlap"], -c["src_inlinks"], c["src_crawl"]))
        top = candidates[:10]

        notes = ""
        if len(candidates) < 3:
            notes = "Limited internal link candidates — consider creating supporting content"

        summary_rows.append({
            "URL": target["url"],
            "Title": target["title"],
            "Page Type": target["page_type"],
            "Inlinks": target["inlinks"],
            "Crawl Depth": target["crawl_depth"],
            "Urgency Score": urgency,
            "Opportunities Found": len(top),
            "Notes": notes,
        })

        for c in top:
            rec_rows.append({
                "Source URL": c["src_url"],
                "Source Title": c["src_title"],
                "Target URL": target["url"],
                "Target Title": target["title"],
                "Relevance Reason": build_relevance_reason(c["shared"], t_kws, c["shared"]),
                "Target Inlinks": target["inlinks"],
                "Target Crawl Depth": target["crawl_depth"],
                "Urgency Score": urgency,
            })

    summary_df = pd.DataFrame(summary_rows)
    recs_df = pd.DataFrame(rec_rows)

    if not recs_df.empty:
        recs_df = recs_df.sort_values("Urgency Score", ascending=False).reset_index(drop=True)

    return summary_df, recs_df


# ---------------------------------------------------------------------------
# Step 5 — Export
# ---------------------------------------------------------------------------

def export(summary_df: pd.DataFrame, recs_df: pd.DataFrame, output_path: str) -> None:
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Underlinked Pages", index=False)
        recs_df.to_excel(writer, sheet_name="Link Recommendations", index=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Loading {INPUT_FILE}...")
    df = load_data(INPUT_FILE)
    print(f"  Loaded {len(df)} rows.")

    print("Classifying URLs...")
    df = classify_all(df)

    type_counts = df["page_type"].value_counts()
    product_count = type_counts.get("PRODUCT_PAGE", 0)
    category_count = type_counts.get("CATEGORY_PAGE", 0)
    supporting_count = type_counts.get("SUPPORTING_PAGE", 0)
    flagged_count = type_counts.get("FLAGGED", 0)

    print(f"  Product pages  : {product_count}")
    print(f"  Category pages : {category_count}")
    print(f"  Supporting pages: {supporting_count}")
    print(f"  Flagged (review): {flagged_count}")

    print("Identifying underlinked priority pages...")
    df_underlinked = find_underlinked(df)
    print(f"  Underlinked priority pages: {len(df_underlinked)}")

    print("Finding link opportunities...")
    summary_df, recs_df = find_opportunities(df_underlinked, df)
    print(f"  Total recommendations generated: {len(recs_df)}")

    print(f"Exporting to {OUTPUT_FILE}...")
    export(summary_df, recs_df, OUTPUT_FILE)

    print()
    print("=" * 50)
    print(f"Total priority pages    : {product_count + category_count}")
    print(f"  - Product pages       : {product_count}")
    print(f"  - Category pages      : {category_count}")
    print(f"Underlinked priority pages: {len(df_underlinked)}")
    print(f"Total recommendations   : {len(recs_df)}")
    print(f"Output saved to         : {OUTPUT_FILE}")
    print("=" * 50)


if __name__ == "__main__":
    main()
