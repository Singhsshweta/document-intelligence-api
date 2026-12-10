import re
from dataclasses import dataclass


def label_pattern(label):
    words = re.findall(r"\w+", str(label).replace("_", " ").casefold())
    if not words:
        return r"(?!)"
    name = r"[\s_./-]+".join(map(re.escape, words))
    return rf"(?<!\w){name}(?!\w)"


# Each rule maps a phrase to candidate labels in the selected workbook.
# Broad terms intentionally match multiple kinds of reported profit or revenue.
ALIASES = (
    (
        r"(?:product|merchandise|goods) sales(?: revenue)?|sales of goods|"
        r"(?:revenue|sales) from (?:selling|the sale of) (?:products|goods)|"
        r"(?:made|make|earned|earn) from selling (?:goods|products)|(?:goods|product) revenue",
        r"(?:revenues?|sales) from (?:the )?sale of goods|"
        r"(?:product|goods) (?:sales|revenues?)(?: revenue)?",
    ),
    (
        r"services and royalties(?: revenue)?|revenue from services and royalties",
        r"revenues? from (?:rendering of )?services and royalties|services and royalties revenue",
    ),
    (
        r"total sales(?: revenue)?|(?:overall|consolidated) (?:turnover|sales|revenues?)",
        r"total (?:revenues?|sales|turnover)|revenues?|sales|turnover",
    ),
    (
        r"sales(?: revenue)?|turnover|top[ -]line(?: revenue)?",
        r"(?:(?:total )?(?:revenues?|sales|turnover)|(?:product|goods) (?:sales|revenues?)|"
        r"(?:revenues?|sales) from (?:the )?sale of goods)",
    ),
    (
        r"(?:(?:net )?profit|earnings|net income) (?:belonging to|for|of|attributable to) "
        r"(?:itochu(?:'s)? |the company'?s |the parent(?: company)?'s )?(?:shareholders|owners)|"
        r"(?:parent|shareholders?'?) (?:net profit|net income|earnings)",
        r"(?:net profit|net income|profit) attributable to (?!non[ -]controlling).+|"
        r"profit (?:for|belonging to) (?:shareholders|owners)",
    ),
    (
        r"(?:consolidated|group(?:-wide)?|overall) (?:net profit|net income|net earnings|bottom line|profit after tax)|"
        r"(?:net profit|net income|profit after tax) (?:for|of) the (?:whole |entire )?group",
        r"(?:consolidated )?(?:net profit|net income|profit after tax)",
    ),
    (
        r"net income|net earnings|bottom[ -]line(?: profit)?|(?:profit|earnings) after tax|after[ -]tax (?:profit|earnings)",
        r"(?:consolidated )?(?:net profit|net income|profit after tax)(?: attributable to .+)?",
    ),
    (r"gross profit", r"gross (?:trading )?profit"),
    (r"pre[ -]tax (?:profit|earnings)|income before tax", r"(?:profit|income) before tax"),
    (r"interest costs?|cost of interest", r"interest (?:expense|costs?)"),
    (r"tax expense|income taxes", r"(?:income )?tax(?:es| expense)?"),
)
PROFIT_FAMILY = re.compile(
    r"(?:consolidated )?(?:net profit|net income|profit after tax)(?: attributable to .+)?",
    re.IGNORECASE,
)
GENERIC_PROFIT = {"net profit", "net income", "profit after tax"}
def has_profit_split(labels):
    return any(
        PROFIT_FAMILY.fullmatch(label) and " attributable to " in label.casefold()
        for label in labels
    )


CONSOLIDATED = re.compile(r"\b(?:consolidated|group(?:-wide)?|overall)\b", re.IGNORECASE)


@dataclass(frozen=True)
class MetricMatch:
    labels: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]
    ambiguous: bool

    def without_phrase(self, question: str) -> str:
        question = question.casefold()
        for start, end in reversed(self.spans):
            question = question[:start] + " " + question[end:]
        return question


def match_metric(question: str, labels) -> MetricMatch:
    labels = tuple(sorted(set(labels), key=lambda label: (label.casefold(), label)))
    folded = question.casefold()
    matches = [
        (label, match.start(), match.end())
        for label in labels
        for match in re.finditer(label_pattern(label), folded)
    ]
    explicit = [
        (label, start, end)
        for label, start, end in matches
        if not any(
            other != label and left <= start and end <= right and (left, right) != (start, end)
            for other, left, right in matches
        )
    ]
    alias_matches = []
    for phrase, candidate_pattern in ALIASES:
        candidates = [label for label in labels if re.fullmatch(candidate_pattern, label, re.IGNORECASE)]
        for match in re.finditer(rf"(?<!\w)(?:{phrase})(?!\w)", folded):
            scoped = candidates
            if CONSOLIDATED.search(match.group()) and not has_profit_split(labels):
                scoped = [
                    label for label in candidates
                    if label.casefold() not in GENERIC_PROFIT
                ]
            if scoped:
                alias_matches.append((match.start(), match.end(), scoped))

    # Prefer the longest overlapping phrase, such as "product sales" over "sales".
    # An explicit complete label wins an equal-length match.
    matches = [(start, end, [label], True) for label, start, end in explicit]
    matches.extend((start, end, candidates, False) for start, end, candidates in alias_matches)
    selected = []
    spans = []
    ambiguous = False
    for start, end, candidates, exact in sorted(
        matches, key=lambda item: (-(item[1] - item[0]), not item[3], item[0])
    ):
        if any(start < right and end > left for left, right in spans):
            continue
        if exact and candidates[0].casefold() in GENERIC_PROFIT:
            if not CONSOLIDATED.search(question):
                candidates = [label for label in labels if PROFIT_FAMILY.fullmatch(label)]
            elif not has_profit_split(labels):
                continue
        ambiguous = ambiguous or len(candidates) > 1
        selected.extend(candidates)
        spans.append((start, end))
    return MetricMatch(tuple(dict.fromkeys(selected)), tuple(sorted(spans)), ambiguous)
