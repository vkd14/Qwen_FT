# MLX Support Matrix for Your Qwen3.5-9B Model
## What Works, What Needs Hacking, What Needs PyTorch

---

## THE GOOD NEWS FIRST

MLX ecosystem has exploded since mid-2024. Here's the current state
as of early 2026:

**Core MLX Stack:**
- `mlx` — Apple's array framework (NumPy-like API, Metal GPU backend)
- `mlx-lm` — Official LLM inference + LoRA/QLoRA fine-tuning
- `mlx-lm-lora` — Community fork with DPO, GRPO, DAPO, Dr.GRPO, CPO, ORPO
- `mlx-vlm` — Vision-language models
- `mlx-audio` — Speech models
- `vllm-mlx` — OpenAI-compatible serving with MCP tool calling

**Qwen3.5 Support:**
- mlx-lm >= 0.24.0 supports Qwen3.5 natively (including Gated DeltaNet hybrid attention)
- Pre-converted weights available on HuggingFace: `mlx-community/Qwen3.5-9B-4bit`
- Qwen3.5 thinking/non-thinking mode works out of the box
- 262K native context window, multimodal (text + image + video)
- LoRA, QLoRA fine-tuning works immediately

---

## FULL COMPATIBILITY MATRIX

### ✅ = Works natively in MLX
### 🔧 = Needs custom code but possible in MLX
### ⚡ = Use PyTorch, then convert to MLX for inference
### ❌ = Not feasible / not worth it

---

## 1. TRAINING METHODS

| Technique | MLX Support | Tool | Notes |
|-----------|-------------|------|-------|
| **LoRA SFT** | ✅ Native | `mlx-lm` | `mlx_lm.lora --model --train --data` |
| **QLoRA SFT** | ✅ Native | `mlx-lm` | Auto-detects quantized weights, uses QLoRA |
| **DPO** | ✅ Native | `mlx-lm-lora` | `--train-mode dpo --beta 0.1` |
| **GRPO** | ✅ Native | `mlx-lm-lora` | `--train-mode grpo --group-size 4 --reward-functions` |
| **Dr.GRPO** | ✅ Native | `mlx-lm-lora` | `--grpo-loss-type dr_grpo` |
| **DAPO** | ✅ Native | `mlx-lm-lora` | Decoupled clip + dynamic sampling |
| **CPO/ORPO** | ✅ Native | `mlx-lm-lora` | `--train-mode cpo` or `--train-mode orpo` |
| **Full fine-tune** | ✅ Native | `mlx-lm-lora` | `--train-type full` (memory-intensive for 8B) |
| **DoRA** | ✅ Native | `mlx-lm-lora` | `--train-type dora` |
| **Custom reward fns** | ✅ Native | `mlx-lm-lora` | `--reward-functions-file custom.py` |
| **Curriculum learning** | 🔧 Custom | Python script | Stage your data files, run sequential training |
| **Rejection sampling** | 🔧 Custom | Python script | Generate → filter → retrain pipeline |
| **Self-play loop** | 🔧 Custom | Python script | Generate → execute → filter → retrain |
| **PPO** | ❌ Skip | — | Too complex, GRPO is better anyway |

### GRPO Setup on MLX (Your Best Path)

```bash
# Install
pip install mlx-lm-lora

# Basic GRPO training on Qwen3-8B
mlx_lm_lora.train \
  --model mlx-community/Qwen3.5-9B-4bit \
  --train-mode grpo \
  --train-type lora \
  --data ./grpo_training_data \
  --group-size 4 \
  --temperature 0.8 \
  --reward-functions "correctness_reward,reasoning_reward,efficiency_reward" \
  --reward-functions-file ./my_rewards.py \
  --reward-weights "[0.5, 0.3, 0.2]" \
  --max-completion-length 2048 \
  --batch-size 1 \
  --learning-rate 5e-7 \
  --iters 500
```

```python
# my_rewards.py — Custom reward functions for code reasoning

def correctness_reward(prompt: str, completion: str, **kwargs) -> float:
    """Execute generated code and check if it passes tests."""
    code = extract_code_block(completion)
    tests = extract_tests(prompt)
    try:
        exec_result = run_sandboxed(code, tests, timeout=10)
        return 1.0 if exec_result.all_passed else 0.0
    except Exception:
        return 0.0

def reasoning_reward(prompt: str, completion: str, **kwargs) -> float:
    """Score reasoning quality — does thinking match the code?"""
    thinking = extract_thinking(completion)
    code = extract_code_block(completion)
    
    score = 0.0
    # Does reasoning mention the right algorithm?
    if mentions_correct_approach(thinking, code):
        score += 0.4
    # Does it identify edge cases?
    if mentions_edge_cases(thinking):
        score += 0.3
    # Does it analyze complexity?
    if mentions_complexity(thinking):
        score += 0.3
    return score

def efficiency_reward(prompt: str, completion: str, **kwargs) -> float:
    """Reward shorter thinking for same quality."""
    thinking = extract_thinking(completion)
    think_tokens = len(thinking.split())
    
    # Ideal: <50 tokens for easy, <200 for hard
    if think_tokens < 50:
        return 1.0
    elif think_tokens < 200:
        return 0.7
    elif think_tokens < 400:
        return 0.3
    else:
        return 0.0  # Penalize verbose reasoning
```

### DPO + Contrastive Reasoning on MLX

```bash
# DPO with preference data (chosen vs rejected reasoning)
mlx_lm_lora.train \
  --model mlx-community/Qwen3.5-9B-4bit \
  --train-mode dpo \
  --train-type lora \
  --data ./preference_pairs \
  --beta 0.1 \
  --dpo-cpo-loss-type sigmoid \
  --batch-size 2 \
  --learning-rate 5e-6 \
  --iters 500
```

Preference data format for contrastive reasoning:
```json
{
  "prompt": "Implement binary search for a sorted array",
  "chosen": "<think>\nBinary search: O(log n) time, O(1) space.\nMid = low + (high - low) // 2 to avoid overflow.\nEdge: empty array, single element, target not found.\n</think>\n```python\ndef binary_search(arr, target):\n    low, high = 0, len(arr) - 1\n    while low <= high:\n        mid = low + (high - low) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: low = mid + 1\n        else: high = mid - 1\n    return -1\n```",
  "rejected": "<think>\nJust iterate through the array and check each element.\nThis should work fine.\n</think>\n```python\ndef binary_search(arr, target):\n    low, high = 0, len(arr) - 1\n    while low <= high:\n        mid = low + (high - low) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: low = mid + 1\n        else: high = mid - 1\n    return -1\n```"
}
```
Note: Same correct code, but chosen has correct reasoning, rejected has
wrong reasoning. This teaches the model that reasoning QUALITY matters.

---

## 2. INFERENCE OPTIMIZATIONS

| Technique | MLX Support | Notes |
|-----------|-------------|-------|
| **Speculative decoding** | ✅ Native | LM Studio + MLX, or via mlx-lm API |
| **KV cache** | ✅ Native | Built into mlx-lm generation |
| **Quantized inference (4/8-bit)** | ✅ Native | `mlx_lm.convert -q` |
| **Prompt caching** | ✅ Native | KV cache reuse in mlx-lm |
| **Streaming generation** | ✅ Native | `mlx_lm.generate` with stream=True |
| **Batch inference** | ✅ Native | Supported in mlx-lm |
| **Temperature per phase** | 🔧 Custom | Write custom generation loop |
| **Parallel candidate gen** | 🔧 Custom | Run multiple `generate()` calls |
| **Grammar-constrained decoding** | ⚡ PyTorch | Use `outlines` library, then serve via MLX |
| **Multi-token prediction** | ⚡ PyTorch | Train heads in PyTorch, inference in MLX |
| **KV cache quantization** | ❌ Skip | Minimal gain on Apple Silicon |

### Speculative Decoding Setup (Free 2-3× Speedup)

This is the easiest win. Use Qwen3.5-0.6B as drafter for your fine-tuned 9B:

```bash
# Via LM Studio (easiest):
# 1. Load your fine-tuned Qwen3.5-9B as main model
# 2. Load Qwen3.5-0.6B as draft model
# 3. Enable speculative decoding in sidebar
# 4. Set look-ahead to 4-5 tokens
# Result: 2-3× faster inference, IDENTICAL output quality

# Via mlx-lm Python API:
from mlx_lm import load, generate

# Load both models
main_model, main_tokenizer = load("./your-finetuned-qwen3.5-9b-mlx")
draft_model, _ = load("mlx-community/Qwen3.5-0.6B-4bit")

# Generate with speculative decoding
output = generate(
    main_model, 
    main_tokenizer, 
    prompt="Implement a red-black tree",
    max_tokens=2048,
    # Speculative decoding params
    draft_model=draft_model,
    num_draft_tokens=5  # draft 5 tokens at a time
)
```

Apple's own ReDrafter paper achieved 2.3× speedup on Apple Silicon using
speculative decoding in MLX. For code generation (which is locally
predictable), expect 2-2.5× speedup easily.

### Adaptive Temperature by Phase (Custom Generation Loop)

```python
import mlx.core as mx
from mlx_lm import load
from mlx_lm.utils import generate_step

model, tokenizer = load("./your-finetuned-qwen3.5-9b-mlx")

def generate_with_phase_temperature(prompt, max_tokens=2048):
    """Different temperatures for thinking vs coding phases."""
    tokens = tokenizer.encode(prompt)
    input_ids = mx.array([tokens])
    
    # Track which phase we're in
    output_tokens = []
    current_phase = "thinking"
    
    # Phase-specific temperatures
    temps = {
        "thinking": 0.3,    # focused reasoning
        "planning": 0.2,    # very structured
        "code": 0.0,        # deterministic
        "verification": 0.1  # slightly creative for edge cases
    }
    
    for token in generate_step(
        model, input_ids, 
        temp=temps[current_phase],
        max_tokens=max_tokens
    ):
        output_tokens.append(token)
        decoded = tokenizer.decode([token])
        
        # Detect phase transitions
        if "<plan>" in decoded:
            current_phase = "planning"
        elif "<code>" in decoded or "```" in decoded:
            current_phase = "code"
        elif "<verify>" in decoded:
            current_phase = "verification"
        elif "<think>" in decoded:
            current_phase = "thinking"
    
    return tokenizer.decode(output_tokens)
```

---

## 3. MODEL ARCHITECTURE MODIFICATIONS

| Technique | MLX Support | Notes |
|-----------|-------------|-------|
| **Special token addition** | ✅ Native | `tokenizer.add_special_tokens()` + resize embeddings |
| **LoRA on specific layers** | ✅ Native | `--num-layers N` in mlx-lm |
| **Adapter fusing** | ✅ Native | `mlx_lm.fuse` merges LoRA into base weights |
| **Custom LoRA config** | ✅ Native | YAML config for rank, alpha, dropout, target layers |
| **MoLoRA (mixture)** | 🔧 Custom | Write custom module in mlx.nn |
| **Latent reasoning module** | 🔧 Custom | Build as mlx.nn.Module, train separately |
| **Multi-token prediction heads** | ⚡ PyTorch | Train in PyTorch, port weights to MLX |
| **Sliding window attention** | ⚡ PyTorch | MLX doesn't expose per-layer attention config easily |
| **Token budget predictor** | 🔧 Custom | Small MLP in mlx.nn, train on budget labels |
| **Process Reward Model** | 🔧 Custom | Separate 8B model + value head in MLX |

### Adding Special Tokens in MLX

```python
from mlx_lm import load
import mlx.core as mx

model, tokenizer = load("mlx-community/Qwen3.5-9B-4bit")

# Add your structured reasoning tokens
special_tokens = {
    "additional_special_tokens": [
        "<think>", "</think>",
        "<plan>", "</plan>",
        "<code>", "</code>",
        "<verify>", "</verify>",
        "<direct>",              # skip thinking for easy problems
        "<done_thinking>",       # early exit from thinking
        "<tool_call>", "</tool_call>",
        "<tool_result>", "</tool_result>",
    ]
}

num_added = tokenizer.add_special_tokens(special_tokens)
print(f"Added {num_added} special tokens")

# Resize model embeddings
# In MLX, you need to modify the embedding and lm_head layers
old_vocab_size = model.model.embed_tokens.weight.shape[0]
new_vocab_size = len(tokenizer)

if new_vocab_size > old_vocab_size:
    # Extend embedding matrix
    old_embeddings = model.model.embed_tokens.weight
    new_embeddings = mx.concatenate([
        old_embeddings,
        mx.random.normal(
            shape=(new_vocab_size - old_vocab_size, old_embeddings.shape[1])
        ) * 0.02  # small init
    ], axis=0)
    model.model.embed_tokens.weight = new_embeddings
    
    # Extend lm_head
    old_lm_head = model.lm_head.weight
    new_lm_head = mx.concatenate([
        old_lm_head,
        mx.zeros((new_vocab_size - old_vocab_size, old_lm_head.shape[1]))
    ], axis=0)
    model.lm_head.weight = new_lm_head

print(f"Resized vocab: {old_vocab_size} → {new_vocab_size}")
```

### Token Budget Predictor in MLX

```python
import mlx.core as mx
import mlx.nn as nn

class TokenBudgetPredictor(nn.Module):
    """
    Predicts how many thinking tokens the model should spend.
    Sits on top of the model's hidden states.
    Trainable separately from the main model.
    """
    def __init__(self, hidden_size=4096, num_budgets=5):
        super().__init__()
        # Budget levels: [skip(0), short(50), medium(150), long(300), extended(500)]
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, num_budgets)
        )
        self.budget_tokens = [0, 50, 150, 300, 500]
    
    def __call__(self, hidden_states):
        # Pool over sequence length
        pooled = mx.mean(hidden_states, axis=1)  # [batch, hidden]
        logits = self.classifier(pooled)          # [batch, num_budgets]
        return logits
    
    def predict_budget(self, hidden_states):
        logits = self.__call__(hidden_states)
        budget_idx = mx.argmax(logits, axis=-1).item()
        return self.budget_tokens[budget_idx]

# Training the budget predictor:
# 1. Run model on 5K problems WITH full thinking → record token counts
# 2. For each: find minimum thinking tokens that still gives correct code
# 3. Bin into budget levels
# 4. Train predictor on (hidden_states, budget_label) pairs

def train_budget_predictor(predictor, model, problems, optimizer):
    """Train budget predictor on pre-computed optimal budgets."""
    
    def loss_fn(model_params, hidden_states, labels):
        predictor.update(model_params)
        logits = predictor(hidden_states)
        return nn.losses.cross_entropy(logits, labels).mean()
    
    loss_and_grad = nn.value_and_grad(predictor, loss_fn)
    
    for hidden_states, labels in dataloader(problems):
        loss, grads = loss_and_grad(
            predictor.parameters(), hidden_states, labels
        )
        optimizer.update(predictor, grads)
        mx.eval(predictor.parameters(), optimizer.state)
```

### Latent Reasoning Module in MLX

```python
import mlx.core as mx
import mlx.nn as nn

class LatentReasoningModule(nn.Module):
    """
    Coconut-style latent reasoning in MLX.
    Instead of generating text thinking tokens, iterates on
    hidden states directly. 10-50× fewer FLOPs than text CoT.
    """
    def __init__(self, hidden_size=4096, num_steps=8):
        super().__init__()
        self.num_steps = num_steps
        
        # Lightweight reasoning MLP (much smaller than a transformer layer)
        self.reason_step = nn.Sequential(
            nn.RMSNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Dropout(0.1)
        )
        
        # Step embeddings — each reasoning iteration has learned position
        self.step_embeddings = nn.Embedding(num_steps, hidden_size)
        
        # Confidence gate — model learns when to stop reasoning
        self.confidence_gate = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()  # Note: implement as mx.sigmoid manually if needed
        )
    
    def __call__(self, hidden_state, min_steps=2):
        """
        hidden_state: [batch, seq_len, hidden_size]
        Returns: enriched hidden state for code generation
        """
        # Operate on last token (summary representation)
        h = hidden_state[:, -1:, :]  # [batch, 1, hidden]
        actual_steps = 0
        
        for step in range(self.num_steps):
            step_emb = self.step_embeddings(
                mx.array([step])
            ).reshape(1, 1, -1)
            
            # Residual reasoning step
            h_input = h + step_emb
            h = h + self.reason_step(h_input)
            actual_steps += 1
            
            # Check confidence (can we stop early?)
            if step >= min_steps:
                conf = self.confidence_gate(h)
                if conf.item() > 0.95:
                    break
        
        # Replace last token hidden state with enriched version
        enriched = mx.concatenate([
            hidden_state[:, :-1, :],
            h
        ], axis=1)
        
        return enriched, actual_steps

# Integration with Qwen3-8B:
# After the transformer processes the input prompt,
# run latent reasoning on the output hidden states,
# then continue generating code from the enriched states.
```

---

## 4. TOOL USE & MCP

| Technique | MLX Support | Notes |
|-----------|-------------|-------|
| **MCP tool calling** | ✅ Native | vllm-mlx supports MCP out of the box |
| **OpenAI-compatible API** | ✅ Native | vllm-mlx or LM Studio |
| **Tool-use training data** | ✅ Native | Train via SFT with tool-call format |
| **Reasoning parser (Qwen3)** | ✅ Native | `--reasoning-parser qwen3` in vllm-mlx |
| **Code execution sandbox** | 🔧 Custom | Docker/subprocess sandbox, not MLX-specific |
| **Multi-tool orchestration** | 🔧 Custom | Build agent loop around MLX inference |
| **Doc-augmented generation** | 🔧 Custom | RAG pipeline with MLX inference backend |

### MCP Agent with MLX Inference Backend

```python
# Serve your fine-tuned model with MCP support
# Terminal:
# vllm-mlx serve ./your-finetuned-qwen3.5-9b-mlx \
#   --port 8000 \
#   --reasoning-parser qwen3.5

# Then build your agent loop:
import openai

client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="none")

tools = [
    {
        "type": "function",
        "function": {
            "name": "execute_python",
            "description": "Execute Python code and return output",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute"}
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a source code file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"]
            }
        }
    }
]

def agent_loop(user_query, max_iterations=5):
    messages = [
        {"role": "system", "content": "You are a coding assistant. Use tools when needed."},
        {"role": "user", "content": user_query}
    ]
    
    for i in range(max_iterations):
        response = client.chat.completions.create(
            model="default",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        
        msg = response.choices[0].message
        messages.append(msg)
        
        if msg.tool_calls:
            for tc in msg.tool_calls:
                result = execute_tool(tc.function.name, tc.function.arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result
                })
        else:
            # No more tool calls — model is done
            return msg.content
    
    return messages[-1].content

def execute_tool(name, args):
    import json, subprocess
    args = json.loads(args)
    
    if name == "execute_python":
        result = subprocess.run(
            ["python", "-c", args["code"]],
            capture_output=True, text=True, timeout=30
        )
        return f"stdout: {result.stdout}\nstderr: {result.stderr}"
    
    elif name == "read_file":
        with open(args["path"]) as f:
            return f.read()
```

---

## 5. TOKENIZER & DATA EFFICIENCY

| Technique | MLX Support | Notes |
|-----------|-------------|-------|
| **Add special tokens** | ✅ Native | `tokenizer.add_special_tokens()` |
| **Whitespace compression** | 🔧 Custom | Pre-process training data before tokenization |
| **Code pattern tokens** | 🔧 Custom | Add to tokenizer vocab + resize embeddings |
| **AST-aware tokenization** | ⚡ PyTorch | Research-level, needs custom tokenizer training |
| **GGUF export** | ✅ Native | Convert via llama.cpp tools |
| **MLX format export** | ✅ Native | `mlx_lm.convert` |

### Whitespace Compression (Pre-Processing Pipeline)

```python
import re

# Run this on ALL training data before tokenization
def compress_code_whitespace(code: str) -> str:
    """Replace common whitespace patterns with special tokens.
    Saves ~15-20% tokens for Python code."""
    
    # Must be applied AFTER adding these as special tokens
    patterns = [
        (r'\n                ', '\n<indent4>'),  # 16 spaces
        (r'\n            ',     '\n<indent3>'),  # 12 spaces
        (r'\n        ',         '\n<indent2>'),  # 8 spaces
        (r'\n    ',             '\n<indent1>'),  # 4 spaces
        (r'\n\n',               '<empty_line>'),
    ]
    
    for pattern, replacement in patterns:
        code = re.sub(pattern, replacement, code)
    
    return code

def decompress_code_whitespace(code: str) -> str:
    """Reverse the compression for final output."""
    replacements = {
        '<indent4>': '                ',
        '<indent3>': '            ',
        '<indent2>': '        ',
        '<indent1>': '    ',
        '<empty_line>': '\n\n',
    }
    for token, spaces in replacements.items():
        code = code.replace(token, spaces)
    return code
```

---

## 6. EVALUATION & BENCHMARKING

| Technique | MLX Support | Notes |
|-----------|-------------|-------|
| **HumanEval execution** | ✅ Native | Generate in MLX, execute in Python subprocess |
| **MBPP execution** | ✅ Native | Same approach |
| **Batch generation** | ✅ Native | mlx-lm supports batch |
| **Token counting** | ✅ Native | `len(tokenizer.encode(text))` |
| **Pass@k sampling** | 🔧 Custom | Generate k samples, check pass rate |
| **Latency benchmarking** | ✅ Native | Time the generation calls |
| **Memory profiling** | ✅ Native | `mx.metal.get_active_memory()` |

### Evaluation Pipeline in MLX

```python
from mlx_lm import load, generate
import time
import subprocess
import json

model, tokenizer = load("./your-finetuned-model")

def evaluate_humaneval(model, tokenizer, k=5, temperature=0.8):
    """Run HumanEval with pass@k metric."""
    
    with open("humaneval.jsonl") as f:
        problems = [json.loads(line) for line in f]
    
    results = {}
    total_tokens = 0
    total_time = 0
    
    for problem in problems:
        prompt = problem["prompt"]
        test_code = problem["test"]
        
        passes = 0
        for _ in range(k):
            start = time.time()
            completion = generate(
                model, tokenizer, 
                prompt=prompt,
                max_tokens=512,
                temp=temperature
            )
            elapsed = time.time() - start
            total_time += elapsed
            total_tokens += len(tokenizer.encode(completion))
            
            # Execute and test
            full_code = prompt + completion + "\n" + test_code
            try:
                result = subprocess.run(
                    ["python", "-c", full_code],
                    capture_output=True, timeout=10
                )
                if result.returncode == 0:
                    passes += 1
            except subprocess.TimeoutExpired:
                pass
        
        results[problem["task_id"]] = {
            "pass_at_k": passes / k,
            "any_pass": passes > 0
        }
    
    # Compute metrics
    pass_at_1 = sum(1 for r in results.values() if r["pass_at_k"] > 0) / len(results)
    avg_tokens = total_tokens / (len(problems) * k)
    avg_time = total_time / (len(problems) * k)
    
    print(f"Pass@{k}: {pass_at_1:.1%}")
    print(f"Avg tokens/problem: {avg_tokens:.0f}")
    print(f"Avg time/problem: {avg_time:.2f}s")
    print(f"Tokens/second: {total_tokens / total_time:.0f}")
    
    return results
```

---

## 7. THE COMPLETE MLX TRAINING PIPELINE

Here's how your actual workflow maps to MLX tools:

```
Phase 1: Data Generation
├── Claude API / DeepSeek API → Generate 30K examples
├── Python scripts → Execute and filter
├── compress_code_whitespace() → Token efficiency
└── Format as JSONL → Ready for mlx-lm

Phase 2: Special Tokens
├── tokenizer.add_special_tokens() → <think>, <plan>, etc.
├── Resize embeddings → Custom MLX code
└── Save modified tokenizer

Phase 3: SFT (mlx-lm native)
├── mlx_lm.lora --train --data ./sft_data → Three variants
│   ├── Baseline (plain data)
│   ├── CoT-only (structured reasoning data)
│   └── Mixed (40% plain + 60% CoT)
├── QLoRA on 4-bit Qwen3.5-9B
├── Curriculum: train easy→medium→hard datasets sequentially
└── Fuse best adapter: mlx_lm.fuse

Phase 4: Rejection Sampling (custom MLX scripts)
├── generate() → 8 candidates per problem
├── Execute in sandbox → Filter passing solutions
├── Score: correctness + reasoning quality + efficiency
├── Keep top solutions → New training data
└── Retrain with lower LR

Phase 5: GRPO Alignment (mlx-lm-lora native!)
├── mlx_lm_lora.train --train-mode grpo
├── Custom reward functions (correctness, reasoning, efficiency)
├── group-size=4 (memory-friendly on M1 Max)
├── Multi-dimensional rewards
└── Possibly Dr.GRPO for stability

Phase 6: Inference Optimization
├── Speculative decoding → Qwen3.5-0.6B draft + your 9B main
├── Phase-aware temperature → Custom generation loop
├── Grammar-constrained decoding → outlines library (Python)
├── MCP agent wrapper → vllm-mlx serving
└── Token budget predictor → Custom MLX module

Phase 7: Export & Ship
├── mlx_lm.convert → MLX format (native inference)
├── llama.cpp conversion → GGUF (cross-platform)
├── Push to HuggingFace
└── Evaluate on full benchmark suite
```

---

## 8. WHAT TO DO IN PyTorch vs MLX

### Do in MLX (faster iteration on M1 Max):
- ALL LoRA/QLoRA SFT training
- ALL DPO/GRPO alignment
- Inference and evaluation
- Special token modifications
- Budget predictor training
- Speculative decoding inference
- MCP agent serving

### Do in PyTorch (then port weights to MLX):
- Multi-token prediction head training (needs custom loss)
- Grammar-constrained decoding with `outlines` (Python lib)
- Process Reward Model training (if using HuggingFace trl)
- Any attention architecture modifications

### Hybrid Approach:
```
Train in MLX (primary) ──→ Export weights ──→ Serve via MLX
                              │
                              ├──→ Convert to GGUF for llama.cpp
                              └──→ Convert to HF format for PyTorch evaluation

Advanced modules (PyTorch) ──→ Port weights to MLX ──→ Integrate
```

### Weight Conversion Between MLX and PyTorch

```python
# MLX → PyTorch (for evaluation with HF tools)
import mlx.core as mx
import torch
import numpy as np

def mlx_to_pytorch(mlx_weights_path):
    weights = mx.load(mlx_weights_path)
    pytorch_state = {}
    for key, value in weights.items():
        pytorch_state[key] = torch.from_numpy(np.array(value))
    return pytorch_state

# PyTorch → MLX (for serving fine-tuned model)
def pytorch_to_mlx(pytorch_state_dict):
    mlx_weights = {}
    for key, value in pytorch_state_dict.items():
        mlx_weights[key] = mx.array(value.numpy())
    return mlx_weights
```

---

## 9. MEMORY BUDGET ON M1 MAX 64GB

```
Available: 64GB unified memory
macOS overhead: ~8-10GB
Remaining: ~54-56GB

Qwen3.5-9B Q4:             ~6GB
LoRA adapters:             ~1-2GB
Optimizer (AdamW):         ~3-4GB
Gradients:                 ~2-3GB
Activations (batch=2):     ~9-14GB
────────────────────────────────
SFT Total:                 ~21-29GB  ✅ Comfortable

GRPO additions:
  4 candidate generations:  ~4-6GB (sequential, reuse memory)
  Reward computation:       ~1GB
────────────────────────────────
GRPO Total:                ~26-35GB  ✅ Tight but works (reduce batch if needed)

Speculative decoding (inference):
  Main model (9B Q4):      ~6GB
  Draft model (0.6B Q4):   ~0.5GB
  KV caches:               ~2-4GB
────────────────────────────────
Inference Total:           ~8-11GB   ✅ Very comfortable

Budget predictor (separate):
  Base model loaded:        ~6GB
  Small MLP:               ~0.01GB
────────────────────────────────
Budget Training Total:     ~9-13GB   ✅ Easy
```

---

## 10. KEY LIBRARIES TO INSTALL

```bash
# Core MLX stack
pip install mlx mlx-lm

# GRPO/DPO/DAPO training
pip install mlx-lm-lora

# Serving with MCP
pip install vllm-mlx

# Grammar-constrained decoding
pip install outlines

# Code execution sandbox
pip install docker  # for sandboxed code execution

# Evaluation
pip install human-eval  # HumanEval benchmark
pip install datasets     # HuggingFace datasets (MBPP, etc.)

# Data generation
pip install anthropic    # Claude API for training data
pip install openai       # For OpenAI-compatible APIs

# Monitoring
pip install wandb        # Training metrics tracking
pip install tensorboard  # Alternative
```

---

## BOTTOM LINE

**The MLX ecosystem is surprisingly complete for your project.**

- SFT, DPO, GRPO all work natively — no PyTorch needed for core training
- GRPO with custom reward functions is the killer feature — this is
  exactly what you need for multi-dimensional code + reasoning rewards
- Speculative decoding is free 2-3× inference speedup
- MCP tool calling works via vllm-mlx for your agent architecture
- The only things that need PyTorch are truly custom architecture mods
  (multi-token prediction, attention modifications, grammar decoding training)

**Your training loop is 90% MLX-native.** The remaining 10% are
stretch goals that can be ported to MLX after initial training.

This is a significant advantage for iteration speed — you're training
and evaluating on the SAME hardware with the SAME framework, no
GPU cloud context-switching, no CUDA compatibility issues.
