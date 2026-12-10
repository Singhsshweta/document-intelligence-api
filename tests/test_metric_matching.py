from backend.metric_matching import match_metric


PROFIT_LABELS = (
    "Net profit",
    "Net profit attributable to ITOCHU",
    "Net profit attributable to non-controlling interests",
)


def test_generic_profit_asks_while_scoped_profit_maps_to_one_label():
    assert match_metric("What was net profit?", PROFIT_LABELS).ambiguous
    assert match_metric("What was the bottom line?", PROFIT_LABELS).ambiguous
    consolidated = match_metric("What was group net income?", PROFIT_LABELS)
    assert consolidated.labels == ("Net profit",)
    assert not consolidated.ambiguous
    attributable = match_metric("Net profit attributable to ITOCHU", PROFIT_LABELS)
    assert attributable.labels == ("Net profit attributable to ITOCHU",)


def test_financial_synonyms_resolve_only_to_labels_that_exist():
    assert match_metric("Product sales", ["Revenues from sale of goods", "Total revenues"]).labels == (
        "Revenues from sale of goods",
    )
    assert match_metric("sales", ["Revenues from sale of goods", "Total revenues"]).ambiguous
    assert match_metric("gross profit", ["Profit before tax"]).labels == ()
    assert match_metric("interest paid", ["Interest expense"]).labels == ()


def test_distinct_explicit_metrics_are_not_an_ambiguous_alias():
    result = match_metric(
        "Compare Total revenues and Interest expense in Q1",
        ["Total revenues", "Interest expense"],
    )
    assert set(result.labels) == {"Total revenues", "Interest expense"}
    assert not result.ambiguous
