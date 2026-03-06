"""
Data Preparation Pipeline for Phase 2
======================================
Loads all three datasets, normalizes to mlx-lm chat format,
filters for coding, and outputs train/valid/test splits.

Produces datasets in three variants:
  1. "plain"   — code instruction + response (no reasoning)
  2. "cot"     — code with structured reasoning (<think>...</think>)
  3. "mixed"   — 40% plain + 60% CoT (as planned in roadmap)

Output format (mlx-lm compatible):
  {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}

Usage:
    python src/data_generation/prepare_data.py [--max-examples N] [--output-dir DIR]
"""

import argparse
import json
import random
import re
from pathlib import Path

from datasets import load_dataset


# System prompt for structured reasoning model
SYSTEM_PROMPT_COT = """You are an expert programmer and computer scientist. When solving coding problems:

1. Think step-by-step about the problem before writing code
2. Consider edge cases and time/space complexity
3. Write clean, well-commented code
4. Verify your solution with test cases

Wrap your reasoning in <think>...</think> tags before providing the final solution."""

SYSTEM_PROMPT_PLAIN = """You are an expert programmer. Write clean, correct, well-commented code. Be concise and direct."""


def normalize_thinking_tags(text: str) -> str:
    """Normalize various thinking tag formats to standard <think>...</think>."""
    # OpenThoughts format
    text = text.replace("<|begin_of_thought|>", "<think>")
    text = text.replace("<|end_of_thought|>", "</think>")
    # Some models use these
    text = text.replace("<thinking>", "<think>")
    text = text.replace("</thinking>", "</think>")
    return text


def extract_thinking_and_response(text: str) -> tuple[str, str]:
    """Split text into thinking and response parts."""
    text = normalize_thinking_tags(text)

    # Try to extract <think>...</think>
    think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if think_match:
        thinking = think_match.group(1).strip()
        response = text[think_match.end():].strip()
        return thinking, response

    # No thinking tags found — treat as plain response
    return "", text


def process_claude_opus(max_examples: int = None) -> list[dict]:
    """Process TeichAI/claude-4.5-opus-high-reasoning-250x."""
    print("Loading Claude Opus dataset...")
    ds = load_dataset("TeichAI/claude-4.5-opus-high-reasoning-250x", split="train")

    examples = []
    for i, row in enumerate(ds):
        if max_examples and i >= max_examples:
            break

        msgs = row["messages"]
        if len(msgs) < 2:
            continue

        # Find user and assistant messages
        user_msg = None
        assistant_msg = None
        for m in msgs:
            if m["role"] == "user":
                user_msg = m["content"]
            elif m["role"] == "assistant":
                assistant_msg = m["content"]

        if not user_msg or not assistant_msg:
            continue

        thinking, response = extract_thinking_and_response(assistant_msg)

        if thinking:
            # CoT variant
            examples.append({
                "variant": "cot",
                "source": "claude_opus",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_COT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": f"<think>\n{thinking}\n</think>\n\n{response}"},
                ],
            })
        else:
            examples.append({
                "variant": "plain",
                "source": "claude_opus",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_PLAIN},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": response},
                ],
            })

    print(f"  → {len(examples)} examples from Claude Opus")
    return examples


def process_openthoughts(max_examples: int = None) -> list[dict]:
    """Process open-thoughts/OpenThoughts-114k."""
    print("Loading OpenThoughts dataset...")
    ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train")

    # Filter for coding-related examples
    code_keywords = {
        "python", "code", "function", "program", "algorithm", "implement",
        "class", "def ", "return", "array", "list", "string", "integer",
        "output", "input", "print", "solve", "write a", "given"
    }

    examples = []
    skipped = 0
    for i, row in enumerate(ds):
        if max_examples and len(examples) >= max_examples:
            break

        convos = row["conversations"]
        if len(convos) < 2:
            continue

        user_msg = convos[0]["value"] if convos[0]["from"] == "user" else None
        assistant_msg = convos[1]["value"] if convos[1]["from"] == "assistant" else None

        if not user_msg or not assistant_msg:
            continue

        # Check if coding-related
        combined_lower = (user_msg + assistant_msg).lower()
        if not any(kw in combined_lower for kw in code_keywords):
            skipped += 1
            continue

        thinking, response = extract_thinking_and_response(assistant_msg)

        # Also clean up OpenThoughts-specific tags
        response = response.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()

        if thinking:
            examples.append({
                "variant": "cot",
                "source": "openthoughts",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_COT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": f"<think>\n{thinking}\n</think>\n\n{response}"},
                ],
            })
        else:
            examples.append({
                "variant": "plain",
                "source": "openthoughts",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_PLAIN},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": response},
                ],
            })

    print(f"  → {len(examples)} coding examples from OpenThoughts (skipped {skipped} non-coding)")
    return examples


def process_evol_code(max_examples: int = None) -> list[dict]:
    """Process nickrosh/Evol-Instruct-Code-80k-v1."""
    print("Loading Evol-Instruct-Code dataset...")
    ds = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train")

    examples = []
    for i, row in enumerate(ds):
        if max_examples and i >= max_examples:
            break

        instruction = row["instruction"]
        output = row["output"]

        if not instruction or not output:
            continue

        # These are all plain code (no reasoning traces)
        examples.append({
            "variant": "plain",
            "source": "evol_code",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_PLAIN},
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": output},
            ],
        })

    print(f"  → {len(examples)} examples from Evol-Instruct-Code")
    return examples


def create_splits(
    examples: list[dict],
    train_ratio: float = 0.9,
    valid_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, list]:
    """Split examples into train/valid/test."""
    random.seed(seed)
    random.shuffle(examples)

    n = len(examples)
    train_end = int(n * train_ratio)
    valid_end = int(n * (train_ratio + valid_ratio))

    return {
        "train": examples[:train_end],
        "valid": examples[train_end:valid_end],
        "test": examples[valid_end:],
    }


def save_jsonl(examples: list[dict], path: Path):
    """Save examples in JSONL format (mlx-lm compatible)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            # Only save the messages field (mlx-lm format)
            record = {"messages": ex["messages"]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  Saved {len(examples)} examples to {path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare training data")
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Max examples per source (for testing)")
    parser.add_argument("--output-dir", type=str, default="data",
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    # Process all sources
    claude_examples = process_claude_opus(args.max_examples)
    openthoughts_examples = process_openthoughts(args.max_examples)
    evol_examples = process_evol_code(args.max_examples)

    all_examples = claude_examples + openthoughts_examples + evol_examples

    # Stats
    cot_count = sum(1 for e in all_examples if e["variant"] == "cot")
    plain_count = sum(1 for e in all_examples if e["variant"] == "plain")
    print(f"\n{'='*60}")
    print(f"Total examples: {len(all_examples)}")
    print(f"  CoT (with reasoning): {cot_count}")
    print(f"  Plain (code only):    {plain_count}")
    print(f"  Sources: Claude={len(claude_examples)}, OT={len(openthoughts_examples)}, Evol={len(evol_examples)}")

    # Create three dataset variants
    cot_only = [e for e in all_examples if e["variant"] == "cot"]
    plain_only = [e for e in all_examples if e["variant"] == "plain"]

    # Mixed: 60% CoT + 40% plain (as per roadmap)
    random.seed(42)
    n_cot_for_mix = int(len(all_examples) * 0.6)
    n_plain_for_mix = len(all_examples) - n_cot_for_mix
    mixed = (
        random.sample(cot_only, min(n_cot_for_mix, len(cot_only)))
        + random.sample(plain_only, min(n_plain_for_mix, len(plain_only)))
    )

    print(f"\nDataset variants:")
    print(f"  cot_only: {len(cot_only)} examples")
    print(f"  plain_only: {len(plain_only)} examples")
    print(f"  mixed: {len(mixed)} examples (60/40 CoT/plain)")

    # Split and save each variant
    for variant_name, variant_data in [
        ("cot", cot_only),
        ("plain", plain_only),
        ("mixed", mixed),
    ]:
        if not variant_data:
            print(f"\n  Skipping {variant_name} (no data)")
            continue

        splits = create_splits(variant_data)
        variant_dir = output_dir / variant_name

        print(f"\n  {variant_name}:")
        for split_name, split_data in splits.items():
            save_jsonl(split_data, variant_dir / f"{split_name}.jsonl")

    # Also save a full combined dataset
    splits = create_splits(all_examples)
    print(f"\n  all:")
    for split_name, split_data in splits.items():
        save_jsonl(split_data, output_dir / "all" / f"{split_name}.jsonl")

    # Summary
    summary = {
        "total_examples": len(all_examples),
        "cot_examples": cot_count,
        "plain_examples": plain_count,
        "sources": {
            "claude_opus": len(claude_examples),
            "openthoughts": len(openthoughts_examples),
            "evol_code": len(evol_examples),
        },
        "variants": {
            "cot": len(cot_only),
            "plain": len(plain_only),
            "mixed": len(mixed),
        },
    }

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "data_preparation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("Done! Data saved to:")
    print(f"  {output_dir}/cot/     — reasoning-only training")
    print(f"  {output_dir}/plain/   — code-only training")
    print(f"  {output_dir}/mixed/   — 60/40 CoT/plain (recommended)")
    print(f"  {output_dir}/all/     — everything combined")


if __name__ == "__main__":
    main()
