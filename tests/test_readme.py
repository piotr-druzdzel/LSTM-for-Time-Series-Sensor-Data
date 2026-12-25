"""The numbers in the README must be the ones the notebook wrote to results/results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT.joinpath("README.md").read_text()
RESULTS: dict[str, Any] = json.loads(ROOT.joinpath("results", "results.json").read_text())
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def leads(record: dict[str, Any]) -> list[int]:
    return sorted(lead for lead in record["lead_minutes"] if lead is not None)


def listed(values: list[int]) -> str:
    """1, 5 and 10"""
    return ", ".join(str(value) for value in values[:-1]) + f" and {values[-1]}"


def quoted_phrases() -> list[str]:
    day, hour = RESULTS["at_budget"]["day"], RESULTS["at_budget"]["hour"]
    tests = RESULTS["test_failures"]
    lstm_day = [record["warned"] for record in day["lstm"]]
    lstm_hour_leads = sorted(lead for record in hour["lstm"] for lead in leads(record))
    seen = leads(RESULTS["seen_failures"])
    drops = [minutes for minutes in RESULTS["sensor_04_low_minutes_before"].values() if minutes]
    short_drops = [minutes for minutes in drops if minutes < 60]
    by_budget = RESULTS["within_hour_by_budget"]
    day_at_five = RESULTS["within_day_by_budget"]["5"]
    at_ten = by_budget["10"]["lstm"]
    recognising = RESULTS["recognising"]
    anomaly = RESULTS["anomaly"]
    return [
        f"{RESULTS['minutes']:,} minutes",
        f"{RESULTS['sensors_with_data']} sensors on a water pump",
        f"gradient boosting warns of {day['gradient_boosting']['warned']} of the {tests} test "
        "failures",
        f"the LSTM of {min(lstm_day)} to {max(lstm_day)}",
        f"random alarms would warn of {RESULTS['chance']['day']}",
        f"gradient boosting warns of all {RESULTS['seen_failures']['warned']} without a false "
        "alarm",
        f"between {seen[0]:,} and {seen[-1]:,} minutes ahead",
        f"warns of {hour['change_rule']['warned']} of the {tests}, "
        f"{leads(hour['change_rule'])[0]} to {leads(hour['change_rule'])[-1]} minutes ahead",
        f"Random alarms would warn of {RESULTS['chance']['hour']}.",
        f"{min(short_drops)} to {max(short_drops)} minutes before "
        f"{WORDS[len(short_drops)]} of the {WORDS[RESULTS['failures']]} failures",
        f"It falls below half its normal level {', '.join(map(str, short_drops[:-1]))} "
        f"and {short_drops[-1]} minutes",
        f"had been that low for {max(drops)} minutes",
        f"The change rule warns of {day['change_rule']['warned']}, but three of those warnings",
        f"at five a week it warns of {min(day_at_five['lstm'])} or {max(day_at_five['lstm'])} "
        f"failures within the day, where random alarms would warn of {day_at_five['random']}",
        f"The change rule reaches {day_at_five['change_rule']} there",
        f"The change rule warns {listed(leads(day['change_rule'])[:-1])} minutes before three",
        f"Its fourth warning, {leads(day['change_rule'])[-1]} minutes before the June failure",
        f"Gradient boosting's three hits come {leads(day['gradient_boosting'])[0]:,} to "
        f"{leads(day['gradient_boosting'])[-1]:,} minutes early",
        f"it warns of {WORDS[by_budget['2']['lstm'][0]]} failure within the hour, "
        "whatever its seed",
        f"where the rule warns of {WORDS[by_budget['2']['change_rule']]}",
        f"warns of {at_ten[0]}, {at_ten[1]} or {at_ten[2]} failures",
        f"{lstm_hour_leads[0]} to {lstm_hour_leads[-1]} minutes ahead, which the rule misses",
        f"{recognising['accuracy']:.2%} accuracy and "
        f"{recognising['balanced_accuracy']:.2%} balanced",
        f"{recognising['share_not_normal']:.1%} of the minutes are not `NORMAL`",
        f"{recognising['share_recovering_of_not_normal']:.2%} of those are `RECOVERING`",
        f"for {anomaly['hours_low_before_june_failure']} hours when the June failure came",
        f"lasted {anomaly['days']} days in May",
        f"the next failure came {anomaly['days_to_next_failure']} days after it ended",
    ]


@pytest.mark.parametrize("phrase", quoted_phrases())
def test_the_readme_quotes_the_results(phrase: str) -> None:
    assert phrase in README


def test_every_model_is_judged_at_the_budget_the_readme_names() -> None:
    assert RESULTS["budget_false_alarms_per_week"] == 2.0
    assert "two false alarms a week" in README
    for window in ("day", "hour"):
        records = RESULTS["at_budget"][window]
        for record in [records["change_rule"], records["gradient_boosting"], *records["lstm"]]:
            assert record["false_alarms_per_week"] <= RESULTS["budget_false_alarms_per_week"]


def test_the_claims_about_the_lstm_and_the_rule_hold() -> None:
    by_budget = RESULTS["within_hour_by_budget"]
    # "whatever its seed"
    assert len(set(by_budget["2"]["lstm"])) == 1
    # "up to five a week the rule warns of at least as many as the other models"
    for budget in ("0.5", "1", "2", "5"):
        counts = by_budget[budget]
        assert counts["change_rule"] >= max([counts["gradient_boosting"], *counts["lstm"]])
