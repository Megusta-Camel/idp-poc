#!/usr/bin/env python3
"""Test idp-poc extraction pipeline against BUDDIE dataset.

Evaluates:
1. Regex extraction accuracy on BUDDIE's entity fields
2. Classification feasibility (ENT_type grouping)
3. Per-field breakdown with error analysis
"""

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from idp_poc.schema import DocumentTypeSchema, FieldDef, FieldType
from idp_poc.extraction import RegexExtractor
from idp_poc.utils import fuzzy_date_match, fuzzy_numeric_match
from idp_poc.validators import validate_date, validate_number


# Map BUDDIE field names to human-readable descriptions for regex keyword matching
FIELD_DESCRIPTIONS = {
    "ENT_name": "company name",
    "ENT_type": "business type",
    "ENT_status": "company status",
    "ENT_number": "control number",
    "ENT_jurisdiction": "jurisdiction",
    "ENT_formation_date": "date formed",
    "ENT_address_street": "principal address",
    "ENT_address_city": "city",
    "ENT_address_state": "state",
    "ENT_address_zipcode": "zip code",
    "AGT_name": "registered agent",
    "AGT_address_street": "agent address",
    "AGT_address_city": "agent city",
    "AGT_address_state": "agent state",
    "AGT_address_zipcode": "agent zip",
    "FILE_name": "filing name",
    "FILE_date": "date filed",
    "FILE_number": "filing number",
    "FILE_fee": "filing fee",
    "GO_name": "secretary of state",
    "GO_title": "title",
    "KP_name": "registered agent name",
    "KP_title": "title",
    "KP_address_street": "address",
    "KP_address_city": "city",
    "KP_address_state": "state",
    "KP_address_zipcode": "zip",
}

# Map BUDDIE fields to idp-poc FieldTypes
FIELD_TYPES = {
    "ENT_name": FieldType.STRING,
    "ENT_type": FieldType.STRING,
    "ENT_status": FieldType.STRING,
    "ENT_number": FieldType.REFERENCE,
    "ENT_jurisdiction": FieldType.STRING,
    "ENT_formation_date": FieldType.DATE,
    "ENT_address_street": FieldType.STRING,
    "ENT_address_city": FieldType.STRING,
    "ENT_address_state": FieldType.STRING,
    "ENT_address_zipcode": FieldType.STRING,
    "AGT_name": FieldType.STRING,
    "AGT_address_street": FieldType.STRING,
    "AGT_address_city": FieldType.STRING,
    "AGT_address_state": FieldType.STRING,
    "AGT_address_zipcode": FieldType.STRING,
    "FILE_name": FieldType.STRING,
    "FILE_date": FieldType.DATE,
    "FILE_number": FieldType.REFERENCE,
    "FILE_fee": FieldType.CURRENCY,
    "GO_name": FieldType.STRING,
    "GO_title": FieldType.STRING,
    "KP_name": FieldType.STRING,
    "KP_title": FieldType.STRING,
    "KP_address_street": FieldType.STRING,
    "KP_address_city": FieldType.STRING,
    "KP_address_state": FieldType.STRING,
    "KP_address_zipcode": FieldType.STRING,
}


def build_buddie_schema(fields, descriptions=None, field_types=None):
    """Build a DocumentTypeSchema from BUDDIE fields."""
    descriptions = descriptions or FIELD_DESCRIPTIONS
    field_types = field_types or FIELD_TYPES
    field_defs = []
    for field_name in fields:
        desc = descriptions.get(field_name, field_name.replace("_", " ").lower())
        ft = field_types.get(field_name, FieldType.STRING)
        field_defs.append(FieldDef(
            name=field_name,
            description=desc,
            field_type=ft,
            required=False,
        ))
    return DocumentTypeSchema(
        doc_type="business_filing",
        description="Business registration/filing document from BUDDIE dataset",
        fields=field_defs,
    )


def flatten_label(label_value):
    """BUDDIE labels are lists or None. Flatten to string for comparison."""
    if label_value is None:
        return None
    if isinstance(label_value, list):
        return " ".join(str(v) for v in label_value if v).strip() or None
    return str(label_value).strip() or None


def fuzzy_match(pred, true, field_type):
    """Match predicted value against ground truth with type-appropriate tolerance."""
    if pred is None and true is None:
        return True, "both_none"
    if pred is None:
        return False, "missing_pred"
    if true is None:
        return False, "missing_gt"

    pred_s = str(pred).strip().lower()
    true_s = str(true).strip().lower()

    if pred_s == true_s:
        return True, "exact"

    # Date fuzzy match
    if field_type == FieldType.DATE:
        try:
            if fuzzy_date_match(pred_s, true_s, tolerance_days=1):
                return True, "fuzzy_date"
        except Exception:
            pass

    # Numeric fuzzy match
    if field_type in (FieldType.NUMBER, FieldType.CURRENCY):
        try:
            if fuzzy_numeric_match(pred_s, true_s, tolerance_pct=1.0):
                return True, "fuzzy_numeric"
        except Exception:
            pass

    # Substring match for strings (lenient)
    if field_type == FieldType.STRING:
        if len(pred_s) > 3 and len(true_s) > 3:
            if pred_s in true_s or true_s in pred_s:
                return True, "substring"

    return False, "mismatch"


def evaluate_extraction_on_buddie(split="test", max_docs=None, fields=None):
    """Run regex extraction on BUDDIE and evaluate."""
    from datasets import load_dataset
    buddie = load_dataset("aigen-de/buddie_full")

    # Select fields to evaluate (ones with >30% presence in training)
    if fields is None:
        train_field_presence = Counter()
        for ex in buddie["train"]:
            for f, v in ex["labels"].items():
                if flatten_label(v) is not None:
                    train_field_presence[f] += 1
        threshold = len(buddie["train"]) * 0.30
        fields = sorted(f for f, c in train_field_presence.items() if c >= threshold)
        print(f"Selected {len(fields)} fields with >30% presence in training set")

    schema = build_buddie_schema(fields)
    extractor = RegexExtractor()

    examples = list(buddie[split])
    if max_docs:
        examples = examples[:max_docs]

    print(f"Evaluating on {len(examples)} documents from '{split}' split...\n")

    results = {
        "split": split,
        "num_docs": len(examples),
        "num_fields": len(fields),
        "fields": fields,
        "per_field": {},
        "total_comparisons": 0,
        "total_correct": 0,
    }

    all_preds = []
    all_gts = []

    t0 = time.perf_counter()
    for ex in examples:
        text = ex["text"]
        extraction = extractor.extract(text, schema)
        preds = {name: f.normalized_value
                 for name, f in extraction.fields.items()}
        gts = {f: flatten_label(ex["labels"].get(f)) for f in fields}
        all_preds.append(preds)
        all_gts.append(gts)
    elapsed = time.perf_counter() - t0
    print(f"Extraction completed in {elapsed:.1f}s "
          f"({elapsed/len(examples)*1000:.1f} ms/doc avg)")

    # Per-field evaluation
    per_field = {}
    for field_name in fields:
        ft = FIELD_TYPES.get(field_name, FieldType.STRING)
        correct = 0
        total = 0
        match_types = Counter()
        errors = []

        for ex, preds, gts in zip(examples, all_preds, all_gts):
            pred_val = preds.get(field_name)
            true_val = gts.get(field_name)
            if true_val is None:
                continue
            total += 1
            is_match, match_type = fuzzy_match(pred_val, true_val, ft)
            if is_match:
                correct += 1
            match_types[match_type] += 1
            if not is_match and len(errors) < 3:
                errors.append({
                    "doc_id": ex["id"],
                    "predicted": str(pred_val)[:100] if pred_val else None,
                    "expected": str(true_val)[:100],
                })

        acc = correct / total if total > 0 else 0
        per_field[field_name] = {
            "accuracy": round(acc, 4),
            "correct": correct,
            "total": total,
            "match_types": dict(match_types),
            "error_examples": errors,
        }
        results["total_comparisons"] += total
        results["total_correct"] += correct

    results["per_field"] = per_field
    overall = results["total_correct"] / results["total_comparisons"] \
        if results["total_comparisons"] > 0 else 0
    results["overall_accuracy"] = round(overall, 4)

    return results


def print_results(results):
    """Pretty-print evaluation results."""
    print(f"\n{'='*80}")
    print(f"BUDDIE Extraction Results — {results['split']} split")
    print(f"Documents: {results['num_docs']} | Fields: {results['num_fields']}")
    print(f"Overall Accuracy: {results['overall_accuracy']:.2%}")
    print(f"{'='*80}\n")

    # Sort fields by accuracy (worst first for attention)
    sorted_fields = sorted(results["per_field"].items(), key=lambda x: x[1]["accuracy"])

    print(f"{'Field':<28} {'Accuracy':>8} {'Correct':>8} {'Total':>6} {'Match Breakdown'}")
    print("-" * 90)
    for name, stats in sorted_fields:
        match_str = ", ".join(f"{k}:{v}" for k, v in sorted(stats["match_types"].items()))
        print(f"{name:<28} {stats['accuracy']:>7.1%} {stats['correct']:>7} {stats['total']:>6}  "
              f"{match_str[:45]}")

    # Group by entity type
    print(f"\n{'='*80}")
    print("Per-Entity-Group Summary:")
    print(f"{'='*80}")
    groups = defaultdict(list)
    for name, stats in sorted_fields:
        prefix = name.split("_")[0]
        groups[prefix].append((name, stats["accuracy"]))

    for group in sorted(groups):
        accs = [a for _, a in groups[group]]
        mean_acc = np.mean(accs)
        print(f"  {group}: {mean_acc:.2%} ({len(accs)} fields, "
              f"best={max(accs):.1%}, worst={min(accs):.1%})")

    # Hardest fields
    print(f"\n{'='*80}")
    print("Fields with 0% accuracy (regex completely failed):")
    print(f"{'='*80}")
    zero_fields = [n for n, s in sorted_fields if s["accuracy"] == 0]
    if zero_fields:
        for f in zero_fields:
            stats = results["per_field"][f]
            print(f"  {f}: {stats['total']} samples, all mismatches")
            for err in stats["error_examples"][:1]:
                print(f"    Expected: {err['expected'][:80]}")
                print(f"    Got:      {err['predicted']}")
    else:
        print("  None — all fields had some matches")

    # Best fields
    print(f"\n{'='*80}")
    print("Top 5 Best Fields:")
    print(f"{'='*80}")
    best = sorted(results["per_field"].items(), key=lambda x: -x[1]["accuracy"])[:5]
    for name, stats in best:
        print(f"  {name}: {stats['accuracy']:.1%} "
              f"({stats['correct']}/{stats['total']})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-docs", type=int, default=None,
                        help="Max documents to evaluate (default: all)")
    parser.add_argument("--split", default="test",
                        choices=["train", "val", "test"])
    args = parser.parse_args()

    results = evaluate_extraction_on_buddie(
        split=args.split,
        max_docs=args.max_docs,
    )
    print_results(results)

    # Save results
    out_path = Path("results/buddie_evaluation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Clean for JSON serialization
    clean_results = {
        k: v for k, v in results.items()
        if k != "fields"
    }
    clean_results["fields"] = results["fields"]
    out_path.write_text(json.dumps(clean_results, indent=2, default=str))
    print(f"\nFull results saved to {out_path}")
