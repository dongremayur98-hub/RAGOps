"""Human labels for judged answers, and how well each judge metric agrees with them (M2.4).

An LLM judge is not trusted on its own (blueprint §8.5): it has position, verbosity and
self-preference biases. So a person labels judged answers, blind to the judge's verdict, and
each judge metric is compared with those labels:
- accuracy: the share of answers where judge and human agree;
- Cohen's kappa: agreement corrected for what chance alone would give (0 = chance level,
  1 = perfect). It matters when one answer dominates: if 90% of answers are faithful, a
  judge that always says "faithful" has 0.9 accuracy but kappa 0.
A metric is trusted only with at least MIN_LABELS labels and accuracy >= 0.8 or kappa >= 0.6.

Labels are keyed by item id and a hash of the answer, never by text, so the labels file
holds no document text and is committed (eval/labels/judge_labels.jsonl).
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

MIN_LABELS = 40
TRUSTED_ACCURACY = 0.8
TRUSTED_KAPPA = 0.6

# Each judge metric, as the yes/no or category question a person answers.
METRIC_QUESTIONS = {
    "faithful": "Is every claim in the answer supported by the sources shown?",
    "citations_supported": "Does every cited source support the sentence that cites it?",
    "correctness": "Compared with the reference answer, is the answer correct?",
    "relevant": "Does the answer address what was asked (4 or 5 on a 1-5 scale)?",
}


class HumanLabel(BaseModel):
    """One person's verdict on one judged answer."""

    item_id: str
    answer_sha256: str  # which answer was labeled: a new answer needs a new label
    run_id: str  # where the labeled answer came from, for the record
    labeler: str = Field(min_length=1)
    labeled_at: str
    faithful: bool
    citations_supported: bool
    correctness: Literal["correct", "partially_correct", "incorrect"] | None  # None: no reference
    relevant: bool | None  # None: no reference answer to judge relevance against


# A fingerprint of an answer's sentences and citations, as the runner records them.
def answer_sha256(sentences: list[dict]) -> str:
    material = [[sentence["text"], sentence["source_ids"]] for sentence in sentences]
    return hashlib.sha256(json.dumps(material, ensure_ascii=False).encode()).hexdigest()


# Reads the labels file; a missing file means no labels yet.
def load_labels(path: Path) -> list[HumanLabel]:
    if not path.exists():
        return []
    labels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            labels.append(HumanLabel.model_validate_json(line))
    return labels


# Appends one label. Labels are only ever added: a correction is a newer label, and the
# newest label of an answer wins.
def append_label(path: Path, label: HumanLabel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as labels_file:
        labels_file.write(label.model_dump_json() + "\n")


# Builds a label stamped with the current time.
def new_label(row: dict, run_id: str, labeler: str, **verdicts) -> HumanLabel:
    return HumanLabel(
        item_id=row["id"],
        answer_sha256=answer_sha256(row["sentences"]),
        run_id=run_id,
        labeler=labeler,
        labeled_at=datetime.now(UTC).isoformat(),
        **verdicts,
    )


# The newest label of each (item id, answer hash).
def latest_labels(labels: list[HumanLabel]) -> dict[tuple[str, str], HumanLabel]:
    latest = {}
    for label in labels:
        latest[(label.item_id, label.answer_sha256)] = label
    return latest


# The judged answers of a run that still need a label, in id order.
def labeling_queue(rows: list[dict], labels: list[HumanLabel]) -> list[dict]:
    labeled = latest_labels(labels)
    queue = []
    for row in rows:
        if not row.get("judgement"):
            continue
        if (row["id"], answer_sha256(row["sentences"])) in labeled:
            continue
        queue.append(row)
    return sorted(queue, key=lambda row: row["id"])


# The judge's answer to each labeled question, in the label's terms.
def judge_decisions(judgement: dict) -> dict:
    relevant = None
    if judgement["relevance"] is not None:
        relevant = judgement["relevance"] >= 4
    return {
        "faithful": judgement["faithfulness"] == 1.0,
        "citations_supported": judgement["citation_accuracy"] == 1.0,
        "correctness": judgement["correctness"],
        "relevant": relevant,
    }


# Cohen's kappa of paired decisions; None when chance agreement is already 1 (every
# decision the same category on both sides), where kappa is undefined.
def cohen_kappa(pairs: list[tuple]) -> float | None:
    if not pairs:
        return None
    count = len(pairs)
    observed = sum(1 for human, judge in pairs if human == judge) / count
    categories = {value for pair in pairs for value in pair}
    expected = 0.0
    for category in categories:
        human_share = sum(1 for human, _ in pairs if human == category) / count
        judge_share = sum(1 for _, judge in pairs if judge == category) / count
        expected += human_share * judge_share
    if expected == 1.0:
        return None
    return (observed - expected) / (1 - expected)


# Agreement per metric between the newest human labels and a run's judge verdicts.
def agreement_report(rows: list[dict], labels: list[HumanLabel]) -> dict:
    labeled = latest_labels(labels)
    pairs_by_metric = {name: [] for name in METRIC_QUESTIONS}
    for row in rows:
        if not row.get("judgement"):
            continue
        label = labeled.get((row["id"], answer_sha256(row["sentences"])))
        if label is None:
            continue
        decisions = judge_decisions(row["judgement"])
        for name in METRIC_QUESTIONS:
            human = getattr(label, name)
            if human is None or decisions[name] is None:
                continue
            pairs_by_metric[name].append((human, decisions[name]))

    report = {}
    for name, pairs in pairs_by_metric.items():
        accuracy = None
        if pairs:
            accuracy = sum(1 for human, judge in pairs if human == judge) / len(pairs)
        kappa = cohen_kappa(pairs)
        trusted = len(pairs) >= MIN_LABELS and (
            (accuracy is not None and accuracy >= TRUSTED_ACCURACY)
            or (kappa is not None and kappa >= TRUSTED_KAPPA)
        )
        report[name] = {
            "labels": len(pairs),
            "accuracy": None if accuracy is None else round(accuracy, 4),
            "kappa": None if kappa is None else round(kappa, 4),
            "trusted": trusted,
        }
    return report


# The report as markdown, for eval/reports/judge-agreement.md.
def format_report(report: dict, run_id: str, judge_model: str, prompt_version: str) -> str:
    lines = [
        "# Judge agreement with human labels",
        "",
        f"- Run: `{run_id}`",
        f"- Judge: `{judge_model}`, prompt `{prompt_version}`",
        f"- Written: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        f"- Trusted when: at least {MIN_LABELS} labels and accuracy >= {TRUSTED_ACCURACY}"
        f" or Cohen's kappa >= {TRUSTED_KAPPA} (blueprint §8.5)",
        "",
        "| metric | question | labels | accuracy | kappa | trusted |",
        "|---|---|---|---|---|---|",
    ]
    for name, values in report.items():
        accuracy = "-" if values["accuracy"] is None else f"{values['accuracy']:.3f}"
        kappa = "-" if values["kappa"] is None else f"{values['kappa']:.3f}"
        lines.append(
            f"| {name} | {METRIC_QUESTIONS[name]} | {values['labels']} | {accuracy} | {kappa}"
            f" | {'yes' if values['trusted'] else 'no'} |"
        )
    lines.append("")
    lines.append("Re-validate whenever the judge model or the judge prompt version changes.")
    return "\n".join(lines) + "\n"
