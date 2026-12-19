"""
Fragrantica parser (fixed version of building_up/fragrantica_library.py).

Reads the saved "soup" text files (pages joined with the word BREAKHERE)
and builds two clean tables:

    perfumes  - one row per perfume (deduplicated by Fragrantica perfume id)
    reviews   - one row per written review (deduplicated by review id)

Usage
-----
    python fragrantica_parser.py /path/to/Fragrantica_data  /path/to/output_dir

This writes perfumes.parquet / reviews.parquet (lists and dicts stay real
Python objects) and also .csv copies (lists and dicts stored as JSON strings).

Only parsing lives here. Scraping (get_soups) is unchanged and not included.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

SEPARATOR = "BREAKHERE"

# Fragrantica draws the "main accords" bars 130px wide for the strongest accord.
ACCORD_MAX_PX = 130

# Order of bars in the vote diagram, matched by element id, not by position.
OPINION_IDS = {
    "love": "clsloveD",
    "like": "clslikeD",
    "dislike": "clsdislikeD",
    "winter": "clswinterD",
    "spring": "clsspringD",
    "summer": "clssummerD",
    "fall": "clsautumnD",
    "day": "clsdayD",
    "night": "clsnightD",
}

# Pages were scraped in April-May 2019. A few reviews show "Dec 31 2019",
# a placeholder from the site. Dates after this cutoff are set to None.
SCRAPE_CUTOFF = "2019-05-31"

LONGEVITY_LABELS = ["poor", "weak", "moderate", "long lasting", "very long lasting"]
SILLAGE_LABELS = ["soft", "moderate", "heavy", "enormous"]

PURCHASE_PATTERNS = {
    "have_it": r"I have it:\s*(\d+)",
    "had_it": r"I had it:\s*(\d+)",
    "want_it": r"I want it:\s*(\d+)",
    "my_signature": r"My signature:\s*(\d+)",
}

GENDER_RE = re.compile(r"\s+for\s+(women and men|women|men)\s*$", re.IGNORECASE)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

BR = " [[BR]] "


def tag_text(tag) -> str | None:
    """Readable text of a tag, undoing prettify().

    prettify() put every tag on its own indented line, so raw newlines are
    noise. Real line breaks are <br> and <p>; keep only those.
    """
    if tag is None:
        return None
    tag = BeautifulSoup(str(tag), "lxml")  # work on a copy
    for br in tag.find_all("br"):
        br.replace_with(BR)
    blocks = tag.find_all("p") or [tag]
    paragraphs = []
    for block in blocks:
        text = " ".join(block.get_text(" ").split())
        text = re.sub(r"\s+([.,;:!?)])", r"\1", text)  # "Becker ." -> "Becker."
        text = re.sub(r"([(])\s+", r"\1", text)
        paragraphs.extend(part.strip() for part in text.split(BR.strip()))
    text = "\n".join(p for p in paragraphs if p)
    return re.sub(r"\n{3,}", "\n\n", text).strip() or None


def inline_text(tag) -> str | None:
    """Text of a tag on a single line, single spaces."""
    if tag is None:
        return None
    return " ".join(tag.get_text(" ").split()) or None


def to_int(text) -> int | None:
    if text is None:
        return None
    digits = re.sub(r"[^\d]", "", str(text))
    return int(digits) if digits else None


def to_float(text) -> float | None:
    if text is None:
        return None
    try:
        return float(str(text).strip())
    except ValueError:
        return None


def style_px(tag, prop: str) -> int | None:
    """Read e.g. 'height: 84px' from a tag's inline style."""
    if tag is None:
        return None
    m = re.search(rf"(?:^|;)\s*{prop}\s*:\s*(\d+)px", tag.get("style", ""))
    return int(m.group(1)) if m else None


# --------------------------------------------------------------------------
# Reading the soup files
# --------------------------------------------------------------------------


def iter_pages(path: str | Path) -> Iterator[str]:
    """Yield one HTML page at a time from a BREAKHERE-joined file.

    Streams line by line, so a 250 MB file never sits in memory twice.
    """
    buf: list[str] = []
    with Path(path).open(encoding="utf8") as fh:
        for line in fh:
            while SEPARATOR in line:
                before, line = line.split(SEPARATOR, 1)
                buf.append(before)
                page = "".join(buf)
                if page.strip():
                    yield page
                buf = []
            buf.append(line)
    page = "".join(buf)
    if page.strip():
        yield page


def make_soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def is_perfume_page(soup: BeautifulSoup) -> bool:
    """False for 429 / 502 / 503 error pages that were saved as if they were data."""
    return soup.find("h1", {"style": "clear: left;"}) is not None


# --------------------------------------------------------------------------
# Perfume-level fields
# --------------------------------------------------------------------------


def get_url_and_id(soup: BeautifulSoup) -> tuple[str | None, int | None]:
    link = soup.find("link", {"rel": "canonical"})
    url = link["href"].strip() if link and link.get("href") else None
    if url is None:
        meta = soup.find("meta", {"property": "og:url"})
        url = meta["content"].strip() if meta and meta.get("content") else None
    m = re.search(r"-(\d+)\.html$", url or "")
    return url, (int(m.group(1)) if m else None)


def get_main_scope(soup: BeautifulSoup) -> dict:
    """Full title, clean name, designer, gender and group."""
    title = inline_text(soup.find("h1", {"style": "clear: left;"}))

    scope = soup.find("p", {"style": "font-size: 12px;"})
    designer = inline_text(scope.find("span", {"itemprop": "name"})) if scope else None

    group = None
    if scope is not None:
        right = scope.find("span", {"style": "float:right;"})
        link = right.find("a") if right else None
        group = inline_text(link)

    # Title looks like "<name> <designer> for <gender>".
    # Strip the LAST " for ..." only: many names contain "for" themselves
    # (e.g. "Brit Rhythm for Him Intense Burberry for men").
    gender, name = None, title
    m = GENDER_RE.search(title or "")
    if m:
        gender = m.group(1).lower()
        name = title[: m.start()]
    if designer and name and name.endswith(" " + designer):
        name = name[: -len(designer) - 1]

    return {
        "title": title,
        "perfume_name": name.strip() if name else None,
        "designer": designer,
        "gender": gender,
        "group": group,
    }


def get_main_accords(soup: BeautifulSoup) -> dict[str, float]:
    """{accord: strength 0-1}. Strength = bar width / 130px (strongest = 1.0)."""
    box = soup.find("div", {"id": "prettyPhotoGallery"})
    accords: dict[str, float] = {}
    if box is None:
        return accords
    for row in box.find_all("div", style=re.compile(r"width: 130px; height: 20px; border")):
        label = row.find("span", style=re.compile("font-weight: bold"))
        bar = row.find("div", style=re.compile("position: absolute"))
        width = style_px(bar, "width")
        if label is None or width is None:
            continue
        accords[inline_text(label)] = round(width / ACCORD_MAX_PX, 3)
    return accords


def get_notes(soup: BeautifulSoup) -> dict:
    """Top / middle / base notes by their heading, plus all notes in order.

    About a quarter of pages have no pyramid headings, just a flat list.
    Those get all_notes filled and top/middle/base left empty.
    """
    out = {
        "top_notes": [],
        "middle_notes": [],
        "base_notes": [],
        "all_notes": [],
        "has_pyramid": False,
    }
    pyramid = soup.find(
        "div", {"style": "width: 230px; float: left; text-align: center; clear: left;"}
    )
    if pyramid is None:
        return out

    for p in pyramid.find_all("p"):
        names = [
            img.get("bt-xtitle") or img.get("alt")
            for img in (span.find("img") for span in p.find_all("span", class_="rtgNote"))
            if img is not None
        ]
        names = [n.strip() for n in names if n]
        if not names:
            continue
        out["all_notes"].extend(names)
        heading = (inline_text(p.find("b")) or "").lower()
        if heading.startswith("top"):
            out["top_notes"].extend(names)
        elif heading.startswith("middle") or heading.startswith("heart"):
            out["middle_notes"].extend(names)
        elif heading.startswith("base"):
            out["base_notes"].extend(names)
    out["has_pyramid"] = bool(out["top_notes"] or out["middle_notes"] or out["base_notes"])
    return out


def get_description(soup: BeautifulSoup) -> dict:
    """Description text, launch year and nose(s) when the text states them."""
    div = soup.find("div", {"itemprop": "description"})
    text = tag_text(div)

    year = None
    m = re.search(r"was launched in (\d{4})", text or "")
    if m:
        year = int(m.group(1))

    noses = []
    if div is not None:
        noses = [inline_text(a) for a in div.find_all("a", href=re.compile(r"/noses/"))]
    return {"description": text, "launch_year": year, "noses": [n for n in noses if n]}


def get_rating(soup: BeautifulSoup) -> dict:
    return {
        "rating": to_float(inline_text(soup.find("span", {"itemprop": "ratingValue"}))),
        "rating_count": to_int(inline_text(soup.find("span", {"itemprop": "ratingCount"}))),
    }


def get_opinions(soup: BeautifulSoup) -> dict:
    """Love/like/dislike, seasons, day/night bar heights.

    Heights are relative (tallest bar on the page = 100). They are NOT
    percentages and do not sum to 100. opinion_voters is the count behind them.
    """
    out = {f"{k}": style_px(soup.find("div", {"id": v}), "height") for k, v in OPINION_IDS.items()}
    out["opinion_voters"] = to_int(inline_text(soup.find("b", {"id": "peopleD"})))
    return out


def get_purchases(soup: BeautifulSoup) -> dict:
    """Fragrantica hides a category when its count is 0, so missing -> 0."""
    span = soup.find("span", {"style": "font-size: 10px;"})
    if span is None:
        return {key: None for key in PURCHASE_PATTERNS}
    text = inline_text(span) or ""
    return {
        key: (int(m.group(1)) if (m := re.search(pat, text)) else 0)
        for key, pat in PURCHASE_PATTERNS.items()
    }


def _vote_table(table, labels: list[str], prefix: str) -> dict:
    out = {f"{prefix}_{label.replace(' ', '_')}": None for label in labels}
    if table is None:
        return out
    for tr in table.find_all("tr"):
        tds = tr.find_all("td", recursive=False)
        if len(tds) < 2:
            continue
        label = (inline_text(tds[0]) or "").lower()
        if label in labels:
            out[f"{prefix}_{label.replace(' ', '_')}"] = to_int(inline_text(tds[1]))
    return out


def get_longevity_sillage(soup: BeautifulSoup) -> dict:
    """Vote counts, matched by label text (never by row position)."""
    long_div = soup.find("div", class_="divLong")
    sil_div = soup.find("div", class_="divSil")
    out = _vote_table(
        long_div.find("table", class_="long") if long_div else None, LONGEVITY_LABELS, "longevity"
    )
    out.update(
        _vote_table(
            sil_div.find("table", class_="sil") if sil_div else None, SILLAGE_LABELS, "sillage"
        )
    )
    return out


def parse_perfume(soup: BeautifulSoup) -> dict:
    url, perfume_id = get_url_and_id(soup)
    row = {"perfume_id": perfume_id, "url": url}
    row.update(get_main_scope(soup))
    row["main_accords"] = get_main_accords(soup)
    row.update(get_notes(soup))
    row.update(get_description(soup))
    row.update(get_rating(soup))
    row.update(get_opinions(soup))
    row.update(get_purchases(soup))
    row.update(get_longevity_sillage(soup))
    return row


# --------------------------------------------------------------------------
# Reviews
# --------------------------------------------------------------------------


def parse_date(tag) -> str | None:
    """'Jan 13 2018' -> '2018-01-13'."""
    text = inline_text(tag)
    if not text:
        return None
    for fmt in ("%b %d %Y", "%B %d %Y"):
        try:
            iso = datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
        return iso if iso <= SCRAPE_CUTOFF else None
    return None


def parse_reviews(soup: BeautifulSoup, perfume_id: int | None = None) -> list[dict]:
    """One dict per review. Text is the review body only: no username, no date."""
    rows = []
    for block in soup.find_all("div", class_="pwq"):
        review_id = to_int(block.get("id"))  # id="cc900440"

        member_link = block.find("a", href=re.compile(r"^/member/\d+"))
        member_id = to_int(member_link["href"]) if member_link else None
        username = inline_text(member_link.find("b")) if member_link else None

        review_date = parse_date(block.find("div", class_="dateND"))  # before cleanup below

        body = block.find("div", class_="revND")
        if body is not None:
            # drop the like buttons and the date box before reading the text
            for junk in body.find_all("div", class_=["likeSet", "dateND"]):
                junk.decompose()
        text = tag_text(body)

        rows.append(
            {
                "review_id": review_id,
                "perfume_id": perfume_id,
                "member_id": member_id,
                "username": username,
                "review_date": review_date,
                "review": text,
            }
        )
    return rows


# --------------------------------------------------------------------------
# Building the tables
# --------------------------------------------------------------------------


def build_tables(soup_files: list[str | Path]) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    perfumes, reviews, skipped = [], [], []
    for path in soup_files:
        for i, html in enumerate(iter_pages(path)):
            soup = make_soup(html)
            if not is_perfume_page(soup):
                skipped.append((str(path), i))
                continue
            row = parse_perfume(soup)
            row["source_file"] = Path(path).name
            perfumes.append(row)
            for r in parse_reviews(soup, row["perfume_id"]):
                r["perfume_name"] = row["perfume_name"]
                r["designer"] = row["designer"]
                reviews.append(r)

    perfumes_df = pd.DataFrame(perfumes)
    reviews_df = pd.DataFrame(reviews)

    # The same link was scraped more than once in places. Keep one copy.
    if not perfumes_df.empty:
        perfumes_df = perfumes_df.drop_duplicates("perfume_id").reset_index(drop=True)
    if not reviews_df.empty:
        reviews_df = (
            reviews_df.dropna(subset=["review"])
            .drop_duplicates("review_id")
            # same member posted the same text twice on one perfume
            .drop_duplicates(["member_id", "perfume_id", "review"])
            .reset_index(drop=True)
        )

    int_cols = [
        c
        for c in perfumes_df.columns
        if c.startswith(("longevity_", "sillage_"))
        or c
        in {
            "perfume_id",
            "launch_year",
            "rating_count",
            "opinion_voters",
            *OPINION_IDS,
            *PURCHASE_PATTERNS,
        }
    ]
    for c in int_cols:
        perfumes_df[c] = perfumes_df[c].astype("Int64")
    for c in ("review_id", "perfume_id", "member_id"):
        if c in reviews_df:
            reviews_df[c] = reviews_df[c].astype("Int64")
    return perfumes_df, reviews_df, skipped


def save(perfumes_df: pd.DataFrame, reviews_df: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Parquet keeps lists as real lists. Needs pyarrow.
    # main_accords is stored as JSON text: parquet would turn the dicts into
    # one wide struct with every accord on every row. load_tables() decodes it.
    pq_df = perfumes_df.copy()
    pq_df["main_accords"] = pq_df["main_accords"].map(lambda d: json.dumps(d, ensure_ascii=False))
    try:
        pq_df.to_parquet(out / "perfumes.parquet", index=False)
        reviews_df.to_parquet(out / "reviews.parquet", index=False)
    except ImportError:
        print("pyarrow not installed: skipping parquet, writing CSV only.")

    # CSV: store lists/dicts as JSON so json.loads() reads them back.
    nested = ["main_accords", "top_notes", "middle_notes", "base_notes", "all_notes", "noses"]
    csv_df = perfumes_df.copy()
    for c in nested:
        csv_df[c] = csv_df[c].map(lambda v: json.dumps(v, ensure_ascii=False))
    csv_df.to_csv(out / "perfumes.csv", index=False)
    reviews_df.to_csv(out / "reviews.csv", index=False)


def load_tables(out_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read saved tables back with lists/dicts decoded."""
    out = Path(out_dir)
    if (out / "perfumes.parquet").exists():
        perfumes = pd.read_parquet(out / "perfumes.parquet")
        reviews = pd.read_parquet(out / "reviews.parquet")
        perfumes["main_accords"] = perfumes["main_accords"].map(json.loads)
        for c in ["top_notes", "middle_notes", "base_notes", "all_notes", "noses"]:
            perfumes[c] = perfumes[c].map(list)
    else:
        perfumes = pd.read_csv(out / "perfumes.csv")
        reviews = pd.read_csv(out / "reviews.csv")
        for c in ["main_accords", "top_notes", "middle_notes", "base_notes", "all_notes", "noses"]:
            perfumes[c] = perfumes[c].map(json.loads)
    return perfumes, reviews


def main(data_dir: str, out_dir: str) -> None:
    files = sorted(Path(data_dir).glob("*soups*.txt"))
    if not files:
        sys.exit(f"No *soups*.txt files in {data_dir}")
    perfumes_df, reviews_df, skipped = build_tables(files)
    save(perfumes_df, reviews_df, out_dir)
    print(
        f"perfumes: {len(perfumes_df)}  reviews: {len(reviews_df)}  "
        f"skipped error pages (502/503/429): {len(skipped)}"
    )
    for path, index in skipped:
        print(f"  re-scrape: {Path(path).name} page #{index}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python fragrantica_parser.py DATA_DIR OUT_DIR")
    main(sys.argv[1], sys.argv[2])
