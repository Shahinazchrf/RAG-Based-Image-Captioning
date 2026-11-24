"""Complete dataset statistics for the RAG-Based Image Captioning project.

Computes every analysis required by the audit that is currently missing:
    - Image resolution distribution
    - Aspect ratio distribution
    - Caption word frequency (top 50, stopwords removed)
    - YOLO confidence distribution
    - Class imbalance / long-tail analysis (log scale)
    - Attribute / relationship / context coverage per split (new metadata)
    - Metadata completeness (null count per field)
    - Consolidated per-split comparison table

Outputs:
    reports/complete_statistics.json
    reports/complete_statistics.md
    reports/fig_resolution.png
    reports/fig_aspect_ratio.png
    reports/fig_caption_words.png
    reports/fig_yolo_confidence.png
    reports/fig_long_tail.png
    reports/fig_attribute_coverage.png
    reports/fig_metadata_completeness.png

Reads only existing metadata.json files — no re-embedding, no re-indexing.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("data/processed")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)
SPLITS = ["knowledge_base", "validation", "test"]

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for",
    "with", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "his", "her",
    "their", "our", "your", "my", "as", "by", "from", "into",
    "some", "there", "here", "who", "whom", "which", "what",
    "while", "when", "where", "how", "than", "then", "so",
    "very", "also", "has", "have", "had", "do", "does", "did",
    "will", "would", "can", "could", "should", "may", "might",
    "up", "down", "out", "off", "over", "under", "again",
    "just", "only", "own", "same", "such", "no", "not", "nor",
    "he", "she", "they", "them", "him", "us", "we", "you",
    "two", "three", "four", "five", "one", "many", "some",
    "each", "every", "any", "all", "both", "few", "more",
}

WORD_RE = re.compile(r"[a-z]+")


def load_metadata(split: str) -> list[dict]:
    path = DATA_DIR / split / "metadata.json"
    if not path.exists():
        return []
    return json.load(open(path, "r"))


def image_resolution_stats(records):
    widths = [int(r.get("width", 0)) for r in records if r.get("width")]
    heights = [int(r.get("height", 0)) for r in records if r.get("height")]
    aspects = [float(r.get("aspect_ratio", 0)) for r in records if r.get("aspect_ratio")]
    if not widths:
        return None
    return {
        "width_min": int(min(widths)), "width_max": int(max(widths)),
        "width_mean": round(float(np.mean(widths)), 2),
        "height_min": int(min(heights)), "height_max": int(max(heights)),
        "height_mean": round(float(np.mean(heights)), 2),
        "aspect_min": round(float(min(aspects)), 3) if aspects else None,
        "aspect_max": round(float(max(aspects)), 3) if aspects else None,
        "aspect_mean": round(float(np.mean(aspects)), 3) if aspects else None,
    }, widths, heights, aspects


def caption_word_stats(records):
    counter: Counter = Counter()
    lengths = []
    for r in records:
        for cap in r.get("captions", []):
            words = WORD_RE.findall(cap.lower())
            lengths.append(len(words))
            for w in words:
                if w not in STOPWORDS:
                    counter[w] += 1
    if not lengths:
        return None, counter, lengths
    return {
        "total_words": int(sum(lengths)),
        "unique_words": len(counter),
        "length_min": int(min(lengths)),
        "length_max": int(max(lengths)),
        "length_mean": round(float(np.mean(lengths)), 2),
        "length_median": round(float(np.median(lengths)), 2),
    }, counter, lengths


def yolo_stats(records):
    confidences = []
    per_image = []
    class_counter: Counter = Counter()
    for r in records:
        objs = r.get("objects", []) or []
        per_image.append(len(objs))
        for obj in objs:
            conf = obj.get("confidence")
            if conf is not None:
                confidences.append(float(conf))
            name = obj.get("name")
            if name:
                class_counter[name] += 1
    if not confidences:
        return None, confidences, per_image, class_counter
    return {
        "total_detections": len(confidences),
        "confidence_min": round(min(confidences), 3),
        "confidence_max": round(max(confidences), 3),
        "confidence_mean": round(float(np.mean(confidences)), 3),
        "confidence_median": round(float(np.median(confidences)), 3),
        "objects_per_image_mean": round(float(np.mean(per_image)), 2),
        "objects_per_image_max": int(max(per_image)),
        "unique_classes": len(class_counter),
    }, confidences, per_image, class_counter


def coverage_stats(records):
    n = len(records)
    has_attr = sum(1 for r in records if r.get("attributes"))
    has_rel = sum(1 for r in records if r.get("relationships"))
    has_ctx = sum(1 for r in records if r.get("context"))
    has_objs = sum(1 for r in records if r.get("objects"))

    def pct(k):
        return round(100.0 * k / n, 2) if n else 0.0

    return {
        "records": n,
        "with_objects": has_objs, "with_objects_pct": pct(has_objs),
        "with_attributes": has_attr, "with_attributes_pct": pct(has_attr),
        "with_relationships": has_rel, "with_relationships_pct": pct(has_rel),
        "with_context": has_ctx, "with_context_pct": pct(has_ctx),
    }


def metadata_completeness(records):
    if not records:
        return {}
    fields = set()
    for r in records:
        fields.update(r.keys())
    missing = {field: 0 for field in fields}
    for r in records:
        for field in fields:
            v = r.get(field)
            if v is None or v == "" or v == [] or v == {}:
                missing[field] += 1
    return {
        "total_records": len(records),
        "missing_per_field": dict(sorted(missing.items())),
    }


def plot_hist(values, path, title, xlabel, bins=50, color="steelblue", log_x=False):
    if not values:
        return
    plt.figure(figsize=(10, 5))
    plt.hist(values, bins=bins, color=color, edgecolor="black", alpha=0.75)
    if log_x:
        plt.xscale("log")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"  saved -> {path}")


def plot_bar(labels, values, path, title, xlabel, ylabel, log_y=False,
             rotate=90, color="orange", figsize=(15, 6)):
    if not labels:
        return
    plt.figure(figsize=figsize)
    plt.bar(labels, values, color=color)
    if log_y:
        plt.yscale("log")
    plt.xticks(rotation=rotate, ha="right", fontsize=8)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"  saved -> {path}")


def main():
    summary: dict = {"splits": {}, "figures": {}}

    for split in SPLITS:
        records = load_metadata(split)
        if not records:
            print(f"[{split}] metadata.json not found, skipping.")
            continue
        print(f"\n=== {split} ({len(records)} records) ===")

        res, widths, heights, aspects = image_resolution_stats(records)
        words, word_counter, lengths = caption_word_stats(records)
        yolo, confidences, per_image, class_counter = yolo_stats(records)
        coverage = coverage_stats(records)
        completeness = metadata_completeness(records)

        summary["splits"][split] = {
            "records": len(records),
            "resolution": res,
            "caption_words": words,
            "top_50_words": dict(word_counter.most_common(50)),
            "yolo": yolo,
            "coverage": coverage,
            "metadata_completeness": completeness,
            "top_10_classes": dict(class_counter.most_common(10)),
        }

        # ---- figures for the KB split only (others are subsets) ----
        if split == "knowledge_base":
            plot_hist(widths, REPORTS / "fig_resolution.png",
                      "Image Width Distribution (Knowledge Base)", "Width (px)")
            summary["figures"]["resolution"] = "reports/fig_resolution.png"

            plot_hist(aspects, REPORTS / "fig_aspect_ratio.png",
                      "Aspect Ratio Distribution (Knowledge Base)", "width / height", bins=60)
            summary["figures"]["aspect_ratio"] = "reports/fig_aspect_ratio.png"

            if word_counter:
                top = word_counter.most_common(50)
                labels = [w for w, _ in top]
                values = [v for _, v in top]
                plot_bar(labels, values, REPORTS / "fig_caption_words.png",
                         "Top 50 Most Frequent Caption Words (stopwords removed)",
                         "Word", "Frequency", rotate=90, color="coral")
                summary["figures"]["caption_words"] = "reports/fig_caption_words.png"

            if confidences:
                plot_hist(confidences, REPORTS / "fig_yolo_confidence.png",
                          "YOLO Detection Confidence Distribution",
                          "Confidence", bins=30, color="green")
                summary["figures"]["yolo_confidence"] = "reports/fig_yolo_confidence.png"

            if class_counter:
                top = class_counter.most_common(50)
                labels = [c for c, _ in top]
                values = [v for _, v in top]
                plot_bar(labels, values, REPORTS / "fig_long_tail.png",
                         "Class Frequency — Long-Tail (YOLO, log y-axis)",
                         "Class", "Detections (log scale)",
                         log_y=True, rotate=90, color="purple")
                summary["figures"]["long_tail"] = "reports/fig_long_tail.png"

    # ---- Attribute / relationship / context coverage (all splits) ----
    cov_labels = SPLITS
    cov_attr = [summary["splits"][s]["coverage"]["with_attributes_pct"] for s in cov_labels if s in summary["splits"]]
    cov_rel = [summary["splits"][s]["coverage"]["with_relationships_pct"] for s in cov_labels if s in summary["splits"]]
    cov_ctx = [summary["splits"][s]["coverage"]["with_context_pct"] for s in cov_labels if s in summary["splits"]]
    if cov_attr and cov_rel and cov_ctx:
        x = np.arange(len(cov_labels))
        plt.figure(figsize=(10, 5))
        plt.bar(x - 0.25, cov_attr, 0.25, label="Attributes", color="#1f77b4")
        plt.bar(x, cov_rel, 0.25, label="Relationships", color="#2ca02c")
        plt.bar(x + 0.25, cov_ctx, 0.25, label="Context", color="#d62728")
        plt.xticks(x, cov_labels)
        plt.ylabel("Coverage (%)")
        plt.title("Attribute / Relationship / Context Coverage per Split")
        plt.legend()
        plt.tight_layout()
        plt.savefig(REPORTS / "fig_attribute_coverage.png")
        plt.close()
        print(f"  saved -> {REPORTS / 'fig_attribute_coverage.png'}")
        summary["figures"]["attribute_coverage"] = "reports/fig_attribute_coverage.png"

    # ---- Metadata completeness figure (KB) ----
    if "knowledge_base" in summary["splits"]:
        missing = summary["splits"]["knowledge_base"]["metadata_completeness"]["missing_per_field"]
        if missing:
            labels = list(missing.keys())
            values = list(missing.values())
            plot_bar(labels, values, REPORTS / "fig_metadata_completeness.png",
                     "Metadata Completeness — Missing Values per Field (Knowledge Base)",
                     "Field", "Missing count",
                     rotate=45, color="#9467bd", figsize=(12, 6))
            summary["figures"]["metadata_completeness"] = "reports/fig_metadata_completeness.png"

    # ---- Save JSON ----
    (REPORTS / "complete_statistics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {REPORTS / 'complete_statistics.json'}")

    # ---- Markdown summary ----
    lines = ["# Complete Dataset Statistics\n"]
    for split, s in summary["splits"].items():
        lines.append(f"\n## {split}")
        lines.append(f"- Records: **{s['records']}**")
        if s["resolution"]:
            r = s["resolution"]
            lines.append(f"- Width: {r['width_min']}–{r['width_max']} px (mean {r['width_mean']})")
            lines.append(f"- Height: {r['height_min']}–{r['height_max']} px (mean {r['height_mean']})")
            lines.append(f"- Aspect ratio: {r['aspect_min']}–{r['aspect_max']} (mean {r['aspect_mean']})")
        if s["caption_words"]:
            w = s["caption_words"]
            lines.append(f"- Caption words: total {w['total_words']}, unique {w['unique_words']}")
            lines.append(f"- Caption length: {w['length_min']}–{w['length_max']} (mean {w['length_mean']})")
        if s["yolo"]:
            y = s["yolo"]
            lines.append(f"- YOLO: {y['total_detections']} detections across {y['unique_classes']} classes")
            lines.append(f"- Objects/image: mean {y['objects_per_image_mean']}, max {y['objects_per_image_max']}")
            lines.append(f"- Confidence: {y['confidence_min']}–{y['confidence_max']} (mean {y['confidence_mean']})")
        cov = s["coverage"]
        lines.append(f"- Coverage: objects {cov['with_objects_pct']}%, attributes {cov['with_attributes_pct']}%, "
                     f"relationships {cov['with_relationships_pct']}%, context {cov['with_context_pct']}%")
        if s["top_10_classes"]:
            lines.append(f"- Top classes: {', '.join(f'{c} ({n})' for c, n in s['top_10_classes'].items())}")
    lines.append("\n## Figures")
    for k, v in summary["figures"].items():
        lines.append(f"- {k}: `{v}`")
    (REPORTS / "complete_statistics.md").write_text("\n".join(lines))
    print(f"Saved -> {REPORTS / 'complete_statistics.md'}")


if __name__ == "__main__":
    main()
