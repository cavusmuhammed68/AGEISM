"""Scraper for the public EEOC 'charge receipts by state' pages (FY2009-FY2022).

The pages are static HTML tables with one block per basis: a count row,
a '% of US ... charges' row and a '% of total state charges' row. We parse
them with the standard library only (no lxml / bs4 dependency) and cache
raw html so the analysis is reproducible offline.
"""
from __future__ import annotations

import re
import time
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import requests

import config

URL = "https://www.eeoc.gov/statistics/enforcement/charges-by-state/{code}"


class _TableParser(HTMLParser):
    """Collect <tbody> blocks as lists of rows; each row is a list of cell texts."""

    def __init__(self) -> None:
        super().__init__()
        self.header: list[str] = []
        self.blocks: list[list[list[str]]] = []
        self._in_thead = False
        self._in_tbody = False
        self._in_cell = False
        self._row: list[str] = []
        self._cell: list[str] = []
        self._block: list[list[str]] = []

    def handle_starttag(self, tag, attrs):
        if tag == "thead":
            self._in_thead = True
        elif tag == "tbody":
            self._in_tbody = True
            self._block = []
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._in_cell = True
            self._cell = []

    def handle_endtag(self, tag):
        if tag == "thead":
            self._in_thead = False
        elif tag == "tbody":
            self._in_tbody = False
            if self._block:
                self.blocks.append(self._block)
        elif tag in ("td", "th"):
            self._in_cell = False
            self._row.append(" ".join("".join(self._cell).split()))
        elif tag == "tr":
            if self._in_thead:
                self.header = self._row
            elif self._in_tbody:
                self._block.append(self._row)

    def handle_data(self, data):
        if self._in_cell:
            self._cell.append(data)


def _to_number(text: str) -> float:
    text = text.replace(",", "").replace("%", "").strip()
    try:
        return float(text)
    except ValueError:
        return float("nan")


def parse_state_html(html: str, code: str) -> pd.DataFrame:
    """Return a long dataframe: state, fiscal_year, basis, charges, pct_of_us_basis, pct_of_state_total."""
    parser = _TableParser()
    parser.feed(html)
    years = [int(re.search(r"(\d{4})", h).group(1)) for h in parser.header if re.search(r"\d{4}", h)]
    records = []
    for block in parser.blocks:
        name = block[0][0].replace("*", "").strip()
        counts = [_to_number(x) for x in block[0][1:]]
        pct_us = [float("nan")] * len(years)
        pct_state = [float("nan")] * len(years)
        for row in block[1:]:
            label = row[0].lower()
            vals = [_to_number(x) for x in row[1:]]
            if "of us" in label:
                pct_us = vals
            elif "of total state" in label:
                pct_state = vals
        for y, c, pu, ps in zip(years, counts, pct_us, pct_state):
            records.append(
                dict(state=code, fiscal_year=y, basis=name, charges=c,
                     pct_of_us_basis=pu, pct_of_state_total=ps)
            )
    return pd.DataFrame.from_records(records)


def fetch_state(code: str, force: bool = False, pause: float = 0.4) -> pd.DataFrame:
    cache = config.CACHE_DIR / f"eeoc_state_{code}.html"
    if cache.exists() and not force:
        html = cache.read_text(encoding="utf-8", errors="ignore")
    else:
        resp = None
        for attempt in range(4):
            try:
                resp = requests.get(URL.format(code=code), headers=config.HEADERS, timeout=40)
                if resp.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1.5 * (attempt + 1))
        if resp is None or resp.status_code != 200:
            raise RuntimeError(f"Could not download EEOC page for {code}")
        html = resp.text
        cache.write_text(html, encoding="utf-8")
        time.sleep(pause)
    return parse_state_html(html, code)


def build_state_panel(force: bool = False) -> pd.DataFrame:
    """Download (or read from cache) all 50 states + DC and save a tidy csv."""
    config.ensure_dirs()
    out = config.EXTERNAL_DIR / "eeoc_state_charges_long.csv"
    if out.exists() and not force:
        return pd.read_csv(out)
    frames = []
    for code in config.STATE_CODES:
        frames.append(fetch_state(code, force=force))
    panel = pd.concat(frames, ignore_index=True)
    panel.to_csv(out, index=False)
    return panel


if __name__ == "__main__":
    df = build_state_panel()
    print(df.shape)
    print(df.basis.unique())
    print(df.query("basis=='Age'").groupby("fiscal_year").charges.sum())
