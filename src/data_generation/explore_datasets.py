"""
Dataset Explorer & Downloader for Phase 2
==========================================
Downloads datasets from HuggingFace, analyzes structure,
and prints summary statistics.

Usage:
    python src/data_generation/explore_datasets.py
"""

import json
from pathlib import Path

from datasets import load_dataset


DATASETS = {
    "claude_opus": {
        "path": "TeichAI/claude-4.5-opus-high-reasoning-250x",
        "description": "Claude 4.5 Opus high-reasoning distillation (seed quality)",
    },
    "openthoughts": {
        "path": "open-thoughts/OpenThoughts-114k",
        "description": "Large reasoning dataset with structured thinking traces",
    },
    "evol_code": {
        "path": "nickrosh/Evol-Instruct-Code-80k-v1",
        "description": "Evolved code instruction-tuning dataset",
    },
}


def explore_dataset(name: str, info: dict):
    """Download and analyze a single dataset."""
    print(f"\n{'='*70}")
    print(f"  {name}: {info['path']}")
    print(f"  {info['description']}")
    print(f"{'='*70}")

    try:
        ds = load_dataset(info["path"], split="train", trust_remote_code=True)
    except Exception as e:
        print(f"  ❌ Failed to load: {e}")
        # Try without specifying split
        try:
            ds = load_dataset(info["path"], trust_remote_code=True)
            print(f"  Available splits: {list(ds.keys())}")
            ds = ds[list(ds.keys())[0]]  # Take first split
        except Exception as e2:
            print(f"  ❌ Also failed: {e2}")
            return None

    print(f"  ✅ Loaded: {len(ds)} rows")
    print(f"  Columns: {ds.column_names}")
    print(f"  Features: {ds.features}")

    # Show first example
    print(f"\n  --- First Example ---")
    example = ds[0]
    for key, val in example.items():
        if isinstance(val, str):
            preview = val[:300].replace("\n", "\\n")
            print(f"  [{key}]: {preview}{'...' if len(val) > 300 else ''}")
        elif isinstance(val, list):
            print(f"  [{key}]: list of {len(val)} items")
            if len(val) > 0 and isinstance(val[0], dict):
                print(f"    First item keys: {list(val[0].keys())}")
                for k, v in val[0].items():
                    if isinstance(v, str):
                        preview = v[:200].replace("\n", "\\n")
                        print(f"    [{k}]: {preview}{'...' if len(v) > 200 else ''}")
        else:
            print(f"  [{key}]: {val}")

    # Show second example too for variety
    if len(ds) > 1:
        print(f"\n  --- Second Example ---")
        example = ds[1]
        for key, val in example.items():
            if isinstance(val, str):
                preview = val[:200].replace("\n", "\\n")
                print(f"  [{key}]: {preview}{'...' if len(val) > 200 else ''}")
            elif isinstance(val, list):
                print(f"  [{key}]: list of {len(val)} items")
                if len(val) > 0 and isinstance(val[0], dict):
                    for k, v in val[0].items():
                        if isinstance(v, str):
                            preview = v[:150].replace("\n", "\\n")
                            print(f"    [{k}]: {preview}{'...' if len(v) > 150 else ''}")

    # Analyze content lengths
    text_cols = []
    for c in ds.column_names:
        try:
            if ds.features[c].dtype == "string":
                text_cols.append(c)
        except AttributeError:
            pass  # List or other complex type

    if not text_cols:
        # Check for list-of-dict columns (chat format)
        for col in ds.column_names:
            sample = ds[0][col]
            if isinstance(sample, list) and len(sample) > 0 and isinstance(sample[0], dict):
                # Estimate total text length from chat messages
                total_lens = []
                for i in range(min(100, len(ds))):
                    msgs = ds[i][col]
                    total = sum(len(str(m.get("content", ""))) for m in msgs)
                    total_lens.append(total)
                if total_lens:
                    avg = sum(total_lens) / len(total_lens)
                    print(f"\n  [{col}] avg total content length: {avg:.0f} chars (sampled {len(total_lens)} rows)")
    else:
        for col in text_cols[:3]:
            lengths = [len(ds[i][col]) for i in range(min(500, len(ds)))]
            avg = sum(lengths) / len(lengths)
            max_l = max(lengths)
            min_l = min(lengths)
            print(f"\n  [{col}] avg length: {avg:.0f} chars | min: {min_l} | max: {max_l} (sampled {len(lengths)} rows)")

    return ds


def main():
    print("=" * 70)
    print("  Phase 2: Dataset Explorer")
    print("=" * 70)

    results = {}
    for name, info in DATASETS.items():
        ds = explore_dataset(name, info)
        if ds is not None:
            results[name] = {
                "path": info["path"],
                "num_rows": len(ds),
                "columns": ds.column_names,
            }

    # Summary
    print(f"\n\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")
    for name, r in results.items():
        print(f"  {name}: {r['num_rows']} rows | columns: {r['columns']}")

    total = sum(r["num_rows"] for r in results.values())
    print(f"\n  Total rows available: {total}")

    # Save summary
    output_dir = Path(__file__).parent.parent.parent / "results"
    output_dir.mkdir(exist_ok=True)
    with open(output_dir / "dataset_exploration.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Summary saved to results/dataset_exploration.json")


if __name__ == "__main__":
    main()
