import re
from dataclasses import dataclass

import pandas as pd


QUARTER_LABEL = re.compile(r"\b([1-4])(?:st|nd|rd|th)\s+quarter\b", re.IGNORECASE)
QUARTER_QUERY = re.compile(
    r"\b(?:q[1-4]|(?:first|second|third|fourth|[1-4](?:st|nd|rd|th))\s+quarter)\b",
    re.IGNORECASE,
)
FISCAL_YEAR = re.compile(r"(?:FY\s*)?(?:19|20)\d{2}", re.IGNORECASE)


@dataclass(frozen=True)
class ExcelBlock:
    text: str
    metric: str | None = None
    quarter: str | None = None
    unit: str = ""
    values: dict[str, str] | None = None
    scope: str = ""


def requested_quarter(question: str):
    ordinals = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
    numbers = set()
    for match in QUARTER_QUERY.findall(question):
        word = match.casefold().split()[0]
        digit = re.search("[1-4]", word)
        numbers.add(digit[0] if digit else ordinals[word])
    return next(iter(numbers)) if len(numbers) == 1 else None


def sheet_blocks(frame: pd.DataFrame):
    rows = [
        tuple(str(value).strip() if pd.notna(value) else "" for value in row)
        for row in frame.itertuples(index=False, name=None)
    ]
    first_row = next(frame.itertuples(index=False, name=None), ())
    labels = {
        index: value.strip() for index, value in enumerate(first_row)
        if isinstance(value, str) and value.strip()
    }
    groups = {}
    headings = {}
    section = ""
    table_title = ""
    unit = ""

    for row_index, row in enumerate(rows):
        if not any(row):
            continue
        first, *values = row
        fiscal_headers = {i: value for i, value in enumerate(values) if FISCAL_YEAR.fullmatch(value)}
        if len(fiscal_headers) > 1:
            headings = fiscal_headers
            if "unit" in first.casefold():
                unit = first.strip("()")
            continue

        quarters = {i: QUARTER_LABEL.fullmatch(value) for i, value in enumerate(values)}
        if any(quarters.values()):
            table_title = section
            groups = {}
            quarter = None
            for index, match in quarters.items():
                if match:
                    quarter = f"Q{match[1]} ({match[0]})"
                groups[index] = quarter
            continue

        if not any(values):
            if row_index and len(row) == 1 and 0 in labels and not headings:
                yield ExcelBlock(f"{labels[0]}: {first}")
                continue
            if len(first) < 120:
                section = first
            yield ExcelBlock(first)
            continue

        if headings and first:
            quarter_values = {}
            for index, value in enumerate(values):
                if value and index in headings:
                    quarter_values.setdefault(groups.get(index), []).append((headings[index], value))
            for quarter, points in quarter_values.items():
                tag = " · ".join(item for item in (section, quarter, unit) if item)
                values_text = "; ".join(f"{year} = {value}" for year, value in points)
                line = f"{first}: {values_text}"
                yield ExcelBlock(
                    text=f"{tag}\n{line}" if tag else line,
                    metric=first,
                    quarter=quarter[1] if quarter else None,
                    unit=unit,
                    values=dict(points) if len(dict(points)) == len(points) else None,
                    scope=section if "segment" in table_title.casefold() else table_title or section,
                )
            continue

        yield ExcelBlock(" | ".join(
            f"{labels[i]}: {value}" if row_index and i in labels else value
            for i, value in enumerate(row) if value
        ))
