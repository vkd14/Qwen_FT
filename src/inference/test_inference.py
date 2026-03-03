"""
Baseline Inference Benchmark for Qwen3.5-9B
============================================
Downloads the model and runs coding prompts to establish:
- Inference speed (tokens/sec)
- Memory usage (peak GPU memory)
- Output quality (qualitative)

Usage:
    python src/inference/test_inference.py [--model MODEL_ID]
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx


# Model priority list — try each in order until one works
# NOTE: Qwen3.5-9B is natively multimodal and requires mlx-vlm (not mlx-lm).
# Using Qwen3-8B text-only as working base for pipeline development.
# Upgrade to Qwen3.5-9B when mlx-vlm tooling stabilizes.
MODEL_CANDIDATES = [
    "mlx-community/Qwen3-8B-4bit",             # confirmed working, text-only
    "lmstudio-community/Qwen3-8B-4bit",         # alternative quantization
    "mlx-community/Qwen3-8B-8bit",              # higher quality if memory allows
]

# Coding prompts across difficulty levels
BENCHMARK_PROMPTS = [
    {
        "id": "easy_1",
        "difficulty": "easy",
        "prompt": "Write a Python function that reverses a string without using slicing or built-in reverse functions.",
    },
    {
        "id": "medium_1",
        "difficulty": "medium",
        "prompt": "Write a Python function that finds the longest palindromic substring in a given string. Include time complexity analysis in your explanation.",
    },
    {
        "id": "medium_2",
        "difficulty": "medium",
        "prompt": "Implement a LRU (Least Recently Used) cache in Python using OrderedDict. The cache should support get() and put() operations in O(1) time.",
    },
    {
        "id": "hard_1",
        "difficulty": "hard",
        "prompt": "Implement a balanced binary search tree (AVL tree) in Python with insert, delete, and search operations. Include proper rotation logic.",
    },
    {
        "id": "reasoning_1",
        "difficulty": "hard",
        "prompt": "Given an array of integers, find the maximum sum of a non-empty subsequence such that no two elements in the subsequence are adjacent in the original array. Think step by step before writing code.",
    },
]


def try_load_model(model_id: str):
    """Attempt to load a model, return None if it fails."""
    from mlx_lm import load

    print(f"\n{'='*60}")
    print(f"Attempting to load: {model_id}")
    print(f"{'='*60}")
    
    try:
        model, tokenizer = load(model_id)
        print(f"✅ Successfully loaded {model_id}")
        return model, tokenizer, model_id
    except Exception as e:
        print(f"❌ Failed to load {model_id}: {e}")
        return None


def benchmark_prompt(model, tokenizer, prompt_data: dict, max_tokens: int = 512):
    """Run a single prompt and measure performance."""
    from mlx_lm import generate

    prompt = prompt_data["prompt"]
    
    # Format as chat
    messages = [
        {"role": "system", "content": "You are an expert programmer. Think step by step, then provide clean, well-commented code."},
        {"role": "user", "content": prompt},
    ]
    
    # Apply chat template if available
    try:
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        formatted = f"System: You are an expert programmer.\n\nUser: {prompt}\n\nAssistant:"

    # Measure memory before
    mx.eval(mx.zeros(1))  # force sync
    mem_before = mx.metal.get_active_memory() / 1024**3  # GB

    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=0.7)

    # Generate
    start_time = time.time()
    response = generate(
        model,
        tokenizer,
        prompt=formatted,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=False,
    )
    elapsed = time.time() - start_time

    # Measure memory after
    mem_after = mx.metal.get_peak_memory() / 1024**3  # GB

    # Count output tokens
    output_tokens = len(tokenizer.encode(response))
    tokens_per_sec = output_tokens / elapsed if elapsed > 0 else 0

    return {
        "prompt_id": prompt_data["id"],
        "difficulty": prompt_data["difficulty"],
        "output_tokens": output_tokens,
        "elapsed_seconds": round(elapsed, 2),
        "tokens_per_second": round(tokens_per_sec, 1),
        "memory_before_gb": round(mem_before, 2),
        "peak_memory_gb": round(mem_after, 2),
        "response_preview": response[:500] + ("..." if len(response) > 500 else ""),
        "full_response": response,
    }


def main():
    parser = argparse.ArgumentParser(description="Baseline inference benchmark")
    parser.add_argument("--model", type=str, default=None, help="Specific model ID to use")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens per response")
    args = parser.parse_args()

    print("=" * 60)
    print("Qwen3.5-9B Baseline Inference Benchmark")
    print("=" * 60)
    print(f"Device: {mx.default_device()}")
    print(f"Metal available: {mx.metal.is_available()}")
    print(f"MLX version: {mx.__version__}")

    # Load model
    result = None
    if args.model:
        result = try_load_model(args.model)
    
    if result is None:
        for candidate in MODEL_CANDIDATES:
            result = try_load_model(candidate)
            if result is not None:
                break
    
    if result is None:
        print("\n❌ Could not load any model. Check your internet connection and HuggingFace access.")
        return

    model, tokenizer, model_id = result

    # Run benchmarks
    print(f"\n{'='*60}")
    print(f"Running {len(BENCHMARK_PROMPTS)} benchmark prompts...")
    print(f"Model: {model_id}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"{'='*60}")

    results = []
    for i, prompt_data in enumerate(BENCHMARK_PROMPTS):
        print(f"\n--- Prompt {i+1}/{len(BENCHMARK_PROMPTS)}: [{prompt_data['difficulty']}] {prompt_data['id']} ---")
        print(f"Prompt: {prompt_data['prompt'][:80]}...")
        
        result = benchmark_prompt(model, tokenizer, prompt_data, args.max_tokens)
        results.append(result)
        
        print(f"  Tokens: {result['output_tokens']} | Speed: {result['tokens_per_second']} tok/s | Time: {result['elapsed_seconds']}s | Peak mem: {result['peak_memory_gb']} GB")
        print(f"  Response preview: {result['response_preview'][:200]}...")

    # Summary
    avg_speed = sum(r["tokens_per_second"] for r in results) / len(results)
    max_mem = max(r["peak_memory_gb"] for r in results)
    total_tokens = sum(r["output_tokens"] for r in results)
    total_time = sum(r["elapsed_seconds"] for r in results)

    summary = {
        "model_id": model_id,
        "mlx_version": mx.__version__,
        "device": str(mx.default_device()),
        "num_prompts": len(results),
        "max_tokens_setting": args.max_tokens,
        "total_output_tokens": total_tokens,
        "total_time_seconds": round(total_time, 2),
        "avg_tokens_per_second": round(avg_speed, 1),
        "peak_memory_gb": round(max_mem, 2),
        "per_prompt_results": results,
    }

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Model:              {model_id}")
    print(f"Total tokens:       {total_tokens}")
    print(f"Total time:         {total_time:.1f}s")
    print(f"Avg speed:          {avg_speed:.1f} tok/s")
    print(f"Peak memory:        {max_mem:.2f} GB")

    # Save results
    results_dir = Path(__file__).parent.parent.parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "baseline_benchmark.json"
    
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
