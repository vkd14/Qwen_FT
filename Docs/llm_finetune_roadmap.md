# 6-Month LLM Fine-Tuning & Architecture Research Roadmap
## Goal: Build a standout open-source coding model via distillation + architectural innovation
### Base Model: Qwen3.5-9B | Hardware: M1 Max 32-core GPU, 64GB unified memory

---

## PHASE 1: FOUNDATION & INFRASTRUCTURE (Weeks 1–3)
**Difficulty: ★★☆☆☆ | Time: ~30–40 hours total**

### What You're Doing
Setting up your entire development environment, understanding the base model internals, and building the scaffolding everything else depends on.

### Week 1: Environment & Tooling
- Install and configure MLX, mlx-lm, PyTorch with MPS backend, Hugging Face transformers
- Set up a proper project repo with version control from day one (this IS your portfolio piece)
- Download and test inference on candidate base models:
  - Qwen3.5-9B (primary recommendation — Gated DeltaNet hybrid attention, 262K context, multimodal)
  - Qwen3-8B (fallback if Qwen3.5-9B has MLX compatibility issues)
  - DeepSeek-Coder-V2-Lite-Instruct (backup)
- Run each model on 20–30 coding prompts, record outputs, get a qualitative feel for strengths/weaknesses
- Benchmark inference speed and memory usage on your M1 Max for each (Qwen3.5-9B ~5GB at 4-bit)

**Deliverable:** A benchmarking notebook comparing base models on your hardware with notes on which you're selecting and why. Pre-converted MLX weights available at `mlx-community/Qwen3.5-9B-4bit`.

### Week 2: Understand the Model You're Modifying
- Read the Qwen3.5 technical report end to end
- Study the model architecture in code: open the modeling files in transformers, trace a forward pass
  - Understand: embedding layer → RMSNorm → Gated DeltaNet / Full Attention (3:1 hybrid) → MLP (SwiGLU) → output head
  - Note: number of layers, hidden dim, number of KV heads vs Q heads, context length, vocab size
- For Qwen3.5-9B specifically:
  - 32 layers, hidden size 4096, FFN intermediate dim 12,288
  - Gated DeltaNet hybrid attention: 3 linear attention layers + 1 full attention layer per block (8 blocks)
  - 262K native context window (extendable to ~1M with YaRN), SwiGLU MLP
  - Natively multimodal (text + image + video via DeepStack ViT), 201 languages
  - Built-in toggleable thinking mode (can leverage for your structured CoT USP)
- Understand what LoRA actually does mathematically: low-rank decomposition of weight update matrices
  - LoRA rank (r): higher = more capacity but more memory. Start with r=16 or r=32
  - LoRA alpha: scaling factor, typically 2× the rank
  - Target modules: q_proj, k_proj, v_proj, o_proj at minimum; optionally gate_proj, up_proj, down_proj

**Deliverable:** A technical notes document summarizing the architecture and your planned modification points.

### Week 3: Data Pipeline Infrastructure
- Build scripts for:
  - Calling frontier model APIs (Claude/GPT-4) with rate limiting and retry logic
  - Parsing and validating responses into clean JSONL chat format
  - Deduplication and quality filtering
  - Train/validation/test splitting (90/5/5)
- Set up your chat template formatting — this must exactly match the base model's expected format
  - Qwen3.5 uses ChatML format: `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>`
  - Note: Qwen3.5 also supports a native thinking mode — your structured CoT tokens will extend this capability
- Build a small code execution sandbox (Docker container or subprocess with timeout) for evaluating generated code

**Deliverable:** Working data pipeline that can generate, clean, and format training examples end to end.

### Requirements for Phase 1
- Python 3.10+, MLX (latest), PyTorch 2.x, transformers, datasets, accelerate
- API access to a frontier model (Claude API or OpenAI API) — budget ~$50–100 for dataset generation
- Basic familiarity with Hugging Face ecosystem
- Git + GitHub account

---

## PHASE 2: DISTILLATION DATASET CREATION (Weeks 4–6)
**Difficulty: ★★★☆☆ | Time: ~50–60 hours total**

### Why This Phase Matters Most
Your model can only be as good as your data. The difference between a mediocre fine-tune and an impressive one is almost entirely data quality. This is where you should spend disproportionate effort.

### Week 4: Design Your Data Taxonomy
Before generating anything, define exactly what capabilities you want and in what proportions.

**Recommended task distribution for a coding model:**

| Category | % of Dataset | Description |
|----------|-------------|-------------|
| Code Generation | 25% | Given a description, write the code |
| Debugging & Fix | 15% | Given buggy code, identify and fix issues |
| Code Explanation | 10% | Explain what code does, line by line or conceptually |
| Refactoring | 10% | Improve code quality, performance, readability |
| Architecture/Design | 10% | System design, API design, design patterns |
| Multi-step Problems | 15% | Complex tasks requiring planning then execution |
| Code Review | 5% | Review code and provide actionable feedback |
| Test Writing | 5% | Write unit tests, edge cases, integration tests |
| Conversational/Multi-turn | 5% | Follow-up questions, iterative refinement |

**Language distribution:**
- Python: 40%, JavaScript/TypeScript: 20%, Rust: 10%, Go: 10%, C/C++: 10%, Other: 10%
- Weight toward languages where you want the model to excel

**Difficulty distribution:**
- Easy (LeetCode easy, basic scripts): 20%
- Medium (LeetCode medium, multi-file, real-world patterns): 50%
- Hard (LeetCode hard, system-level, complex algorithms): 30%

### Week 5–6: Generate the Dataset

**Phase 2a: Generate 15K examples WITHOUT chain-of-thought (plain distillation)**
- These are your baseline SFT examples
- Use carefully crafted system prompts for the teacher model that enforce:
  - Clean, well-commented code
  - Proper error handling
  - Idiomatic patterns for each language
  - Explanations that teach, not just answer

**Phase 2b: Generate 15K examples WITH structured chain-of-thought**
- This is your USP dataset — same types of problems but the teacher model must show reasoning
- Prompt template for CoT generation:

```
You are an expert programmer. When solving coding problems, you must think step by step
inside <think>...</think> tags before writing any code. Your thinking should include:
1. Understanding what is being asked
2. Identifying edge cases
3. Choosing an approach and justifying why
4. Considering time/space complexity
5. Planning the implementation structure

After thinking, provide your final answer outside the think tags.
```

- The `<think>` and `</think>` tokens will become special tokens in your model's vocabulary — this is a key architectural decision

**Quality filtering after generation:**
- For code generation tasks: actually execute the code, keep only examples that pass
- For all tasks: filter out responses shorter than 100 tokens (likely low-effort)
- For CoT examples: filter out any where the thinking section is less than 30% of total response (shallow reasoning)
- Remove duplicates by embedding similarity (use a small embedding model)
- Manual spot-check at least 200 examples across categories

**Target: 25K–30K high-quality examples after filtering**

### Requirements for Phase 2
- ~$100–200 in API costs depending on the teacher model and your generation strategy
- A code execution environment for validation
- Patience — this is tedious but the single highest-ROI activity in the entire project

---

## PHASE 3: BASELINE FINE-TUNE + CoT ARCHITECTURE (Weeks 7–10)
**Difficulty: ★★★★☆ | Time: ~60–80 hours total**

### Week 7: Baseline SFT (No CoT)
Train your first model using only the plain distillation data (no CoT traces).

**MLX LoRA Training Parameters — Start Here:**

```yaml
# Baseline config
model: mlx-community/Qwen3.5-9B-4bit   # or Qwen/Qwen3.5-9B for full precision
adapter: lora
lora_layers: 16          # Number of layers to apply LoRA to (start with 16, can go up to 32)
lora_rank: 16            # Rank of LoRA matrices — controls capacity
lora_alpha: 32           # Scaling factor, typically 2x rank
lora_dropout: 0.05       # Light dropout for regularization
batch_size: 2            # Max on 64GB with 9B model in 4-bit
gradient_accumulation: 8  # Effective batch size = 2 × 8 = 16
learning_rate: 2e-5      # Standard for LoRA SFT
lr_scheduler: cosine     # Cosine decay with warmup
warmup_ratio: 0.03       # 3% of steps for warmup
epochs: 3                # 3 passes over the data
max_seq_length: 4096     # Start here, can push to 8192+ (model supports 262K natively)
weight_decay: 0.01       # Light L2 regularization
```

**What each parameter does and how to tune it:**

| Parameter | Effect of Increasing | Effect of Decreasing | How to Tune |
|-----------|---------------------|---------------------|-------------|
| lora_rank | More model capacity, learns more complex patterns, uses more memory | Less capacity, faster training, may underfit | If val loss plateaus high → increase. If overfitting → decrease |
| lora_alpha | Stronger LoRA updates, faster adaptation | Weaker updates, more conservative | Keep at 2× rank as default. If unstable training → lower ratio |
| learning_rate | Faster convergence but risk of instability/catastrophic forgetting | Slower convergence, more stable | If loss spikes → halve it. If barely decreasing → double it |
| batch_size (effective) | Smoother gradients, more stable training | Noisier gradients, sometimes better generalization | 16–32 effective is the sweet spot for SFT |
| epochs | More exposure to data, risk of overfitting | Less exposure, may underfit | Watch val loss — stop when it starts increasing |
| max_seq_length | Can learn from longer examples | Saves memory, faster training | Match to your data — check 95th percentile of example lengths |
| lora_layers | More of the model is adapted | Fewer changes, preserves more base knowledge | Start with 16, move to all 32 if baseline is too weak |
| weight_decay | Stronger regularization, prevents overfitting | Less regularization | Only increase if you see clear overfitting |
| warmup_ratio | Gentler start, good for stability | Faster to reach target LR | 0.03–0.1 is standard, increase if early loss is erratic |

**Training time estimate on M1 Max:** ~10–18 hours for 15K examples × 3 epochs depending on sequence length (slightly longer than 7B due to larger hidden dim).

**Monitor during training:**
- Training loss (should decrease steadily)
- Validation loss (should decrease, then plateau — stop if it rises for 2+ checkpoints)
- Save checkpoints every 200 steps

**Deliverable:** Baseline model + training curves + initial HumanEval score.

### Week 8–9: CoT Architecture Modifications (YOUR USP)

This is the centerpiece of your project — what makes it more than "I ran a fine-tuning script."

**Step 1: Add special tokens to the tokenizer**

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")

# Add CoT control tokens
special_tokens = {
    "additional_special_tokens": [
        "<think>",      # Start of reasoning
        "</think>",     # End of reasoning
        "<plan>",       # Start of implementation plan
        "</plan>",      # End of implementation plan
        "<verify>",     # Start of self-verification
        "</verify>",    # End of self-verification
    ]
}
tokenizer.add_special_tokens(special_tokens)

# Model embedding layer must be resized to accommodate new tokens
model.resize_token_embeddings(len(tokenizer))
```

**Step 2: Design your CoT structure**

This is your architectural USP. Instead of just a flat `<think>` block, implement a STRUCTURED reasoning pipeline:

```
<think>
[Understanding]: Parse the problem, identify inputs/outputs/constraints
[Approach]: Choose algorithm/pattern, justify the choice, note alternatives
[Complexity]: Analyze time and space complexity of chosen approach
[Edge Cases]: List edge cases that must be handled
</think>
<plan>
[Step 1]: ...
[Step 2]: ...
[Step N]: ...
</plan>
[Code implementation here]
<verify>
[Test]: Walk through the code with a sample input
[Edge Check]: Verify edge cases are handled
[Bugs]: Note any potential issues
</verify>
```

**Why this is a strong USP:**
- Most open-source models use flat, unstructured reasoning
- DeepSeek-R1 showed that structured reasoning transfers, but their approach is monolithic
- Your multi-stage pipeline (understand → plan → implement → verify) is more interpretable and controllable
- You can later add mechanisms to SKIP stages for simple problems (selective reasoning)

**Step 3: Train on CoT data**

Now fine-tune on your CoT dataset using the SAME base model (not the baseline SFT model — train from the original Qwen3.5-9B pretrained weights again). Use identical hyperparameters from above initially.

**Step 4: Train a MERGED model**

Fine-tune on a MIX of plain and CoT data:
- 40% plain examples (teach direct answering for simple tasks)
- 60% CoT examples (teach structured reasoning for harder tasks)

This gives the model the ability to choose when to reason deeply vs. answer directly.

### Week 10: Comparative Evaluation

Run all three models through your evaluation suite:
1. Baseline (plain SFT only)
2. CoT-only model
3. Mixed model

**Evaluation dimensions:**
- HumanEval pass@1 and pass@5
- MBPP pass@1
- Your custom benchmark (50–100 problems you've curated)
- Qualitative: read 50 outputs from each model, rate reasoning quality

**Deliverable:** Comparison table showing each model's performance. The mixed model should outperform both single-strategy models.

### Requirements for Phase 3
- Understanding of tokenizer internals and embedding resizing
- Ability to modify model forward pass (reading transformers source code)
- Note: Qwen3.5-9B already has a built-in thinking mode — your structured CoT tokens EXTEND this, adding `<plan>`, `<verify>`, and multi-stage structure on top of the native `<think>` capability
- GPU monitoring: use `sudo powermetrics --samplers gpu_power` on macOS to track utilization

---

## PHASE 4: ADVANCED TRAINING — REJECTION SAMPLING & PREFERENCE OPTIMIZATION (Weeks 11–14)
**Difficulty: ★★★★★ | Time: ~70–90 hours total**

### Week 11–12: Rejection Sampling (Best-of-N Training)

This is a powerful and underrated technique. The idea: generate MULTIPLE solutions for each problem, TEST which ones work, and retrain only on the successful ones.

**Process:**
1. Take 3,000–5,000 coding problems from your dataset (problems only, not solutions)
2. For each problem, generate N=8 candidate solutions from your best Phase 3 model
3. Execute each solution against test cases
4. Keep only solutions that pass ALL test cases
5. Among passing solutions, score by:
   - Code quality (length, readability — shorter is usually better)
   - Reasoning quality (is the CoT coherent and accurate?)
   - Execution efficiency (runtime)
6. Keep the top 1–2 solutions per problem
7. Fine-tune your model on this curated dataset

**Why this works:** You're essentially doing RLHF without a reward model — the code execution results ARE your reward signal. This is particularly powerful for coding models because correctness is verifiable.

**Parameters for this round of training:**
```yaml
# Use a LOWER learning rate since this is a refinement pass
learning_rate: 5e-6      # 4x lower than initial SFT
epochs: 2                # Less data, so fewer epochs needed
lora_rank: 32            # Can increase capacity for refinement
# Everything else same as Phase 3
```

**Training time estimate:** ~4–6 hours for the filtered dataset.

### Week 13–14: Direct Preference Optimization (DPO)

DPO is the most impactful thing you can add after SFT. It directly teaches the model to prefer good outputs over bad ones.

**Creating preference pairs:**
For each problem, you now have:
- **Chosen**: Solutions that passed test cases (from rejection sampling)
- **Rejected**: Solutions that FAILED test cases

Format as preference pairs:
```json
{
  "prompt": "Write a function to find the longest palindromic substring...",
  "chosen": "<think>[good reasoning]</think>\n<plan>...</plan>\ndef longest_palindrome(s): ...",
  "rejected": "<think>[flawed reasoning]</think>\n<plan>...</plan>\ndef longest_palindrome(s): ..."
}
```

**DPO Training Parameters:**

```yaml
# DPO-specific parameters
beta: 0.1                # KL penalty coefficient — controls how far model can drift from reference
                         # Higher beta (0.3–0.5) = more conservative, stays closer to SFT model
                         # Lower beta (0.05–0.1) = more aggressive optimization
learning_rate: 5e-7      # VERY low — DPO is sensitive to LR
epochs: 1                # Usually 1 epoch is sufficient for DPO
batch_size: 2
gradient_accumulation: 4  # Effective batch size of 8 — smaller than SFT is fine for DPO
max_seq_length: 4096
lora_rank: 16            # Can use lower rank since changes are more targeted
```

**Implementation:** Use the `trl` library from Hugging Face:
```python
from trl import DPOTrainer, DPOConfig

config = DPOConfig(
    beta=0.1,
    learning_rate=5e-7,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    warmup_ratio=0.1,
    bf16=True,  # Use bfloat16 on Apple Silicon
)
```

**Key insight for your USP:** When creating preference pairs, you can specifically target CoT QUALITY — create pairs where:
- Chosen: Has accurate reasoning that correctly predicts what the code will do
- Rejected: Has plausible-sounding but incorrect reasoning (the model "got lucky" with working code but had flawed thinking)

This teaches the model that GOOD REASONING matters, not just correct output.

**GRPO as an Alternative:**
Group Relative Policy Optimization (used by DeepSeek-R1) is newer and may give better results. It doesn't need explicit rejected examples — instead, it generates a group of outputs and uses relative ranking within the group. Implementation is more complex but the `trl` library is adding support. If it's available when you reach this phase, try both and compare.

### Requirements for Phase 4
- `trl` library (Hugging Face), `peft` for LoRA integration
- Enough coding problems with test cases (LeetCode-style)
- Deeper understanding of RLHF theory — read the DPO paper and InstructGPT paper
- ~10–15 hours of compute time for the full DPO pipeline

---

## PHASE 5: ARCHITECTURE EXPERIMENTS & USP REFINEMENT (Weeks 15–20)
**Difficulty: ★★★★★ | Time: ~80–100 hours total**

### This is your research phase. Pick 2–3 of the following experiments.

### Experiment A: Selective Reasoning (Recommended — Highest USP Value)

**Concept:** Train the model to DECIDE whether a problem needs deep reasoning or can be answered directly. Simple questions get fast answers; complex ones get full CoT.

**Implementation:**
1. Add a special `<direct>` token that signals "skip reasoning, answer immediately"
2. Label your training data:
   - Simple tasks (simple function, straightforward) → `<direct>` prefix
   - Complex tasks (multi-step, tricky edge cases) → `<think>` prefix
3. Train a lightweight classifier head (or just prompt-tune) that predicts which mode to use
4. At inference time, the model first predicts mode, then generates accordingly

**Why this is compelling:** It mirrors how human experts work — you don't carefully reason through `print("hello world")`. This is an active research direction and very few open-source models do it well.

**Parameters:** Same as Phase 3 SFT, but train on the mode-labeled dataset.

### Experiment B: Mixture of LoRA Experts (MoLoRA)

**Concept:** Instead of one monolithic LoRA adapter, train SEPARATE specialized adapters and route between them.

**Architecture:**
```
Input → Router Network → selects adapter(s)
                          ├─ LoRA-Python (trained on Python data)
                          ├─ LoRA-Debug (trained on debugging data)
                          ├─ LoRA-Design (trained on architecture/design data)
                          └─ LoRA-General (trained on everything)
```

**Implementation:**
1. Train 3–4 separate LoRA adapters, each on a subset of your data filtered by task type
2. Build a small router (a 2-layer MLP) that takes the input embedding and outputs a softmax over experts
3. At inference, either hard-route (pick best expert) or soft-route (weighted combination of expert outputs)
4. Train the router on a held-out set where you know the correct category

**Why this is compelling:** MoE (Mixture of Experts) is the dominant scaling paradigm in frontier models. Doing it at the LoRA level is novel, memory-efficient, and shows deep architectural understanding.

**Parameters for individual expert training:**
```yaml
# Each expert gets less data, so adjust accordingly
lora_rank: 8              # Lower rank per expert since each is specialized
lora_alpha: 16
epochs: 3
learning_rate: 2e-5
# Train each expert on its category subset only
```

### Experiment C: DeltaNet-Aware LoRA Targeting for Long Code Context

**Concept:** Qwen3.5-9B already has Gated DeltaNet hybrid attention (3:1 linear:full ratio) built in, which handles long contexts far better than standard attention. Instead of modifying attention from scratch, leverage this by **strategically targeting LoRA adapters** at the full-attention layers vs. the DeltaNet layers differently.

**Implementation:**
- Analyze which layer types (DeltaNet vs. full attention) contribute most to code understanding
- Apply higher-rank LoRA to the full-attention layers (which handle cross-file dependencies) and lower-rank to DeltaNet layers (which handle local context)
- Experiment with training on longer sequences (8K–16K) to take advantage of the 262K native context
- Compare performance on multi-file code tasks vs. the uniform-rank baseline

**Why this is compelling:** It shows you understand the hybrid architecture deeply and can exploit it for task-specific optimization. Few people are doing architecture-aware LoRA targeting, especially on the new DeltaNet models.

**This is less technically risky than the original sliding window approach** since you're working WITH the architecture rather than against it. A good complement to Experiment A or B.

### Experiment D: Self-Correction Loop

**Concept:** After generating code, the model generates a critique, then a revised solution.

**Training format:**
```
<think>...</think>
<plan>...</plan>
[First attempt code]
<verify>
[Run through test case... finds bug in edge case handling]
</verify>
<correction>
[Specific fix description]
</correction>
[Corrected code]
```

**Implementation:** Generate training data where the teacher model intentionally produces a first draft, critiques it, then fixes it. Train your model to do this whole loop in a single generation.

### Week 19–20: Ablation Studies

**Critical for credibility.** Run experiments to prove each component matters:

| Model Variant | HumanEval | MBPP | Custom |
|---------------|-----------|------|--------|
| Base (no fine-tune) | X% | X% | X% |
| Plain SFT only | X% | X% | X% |
| + CoT structure | X% | X% | X% |
| + Rejection sampling | X% | X% | X% |
| + DPO | X% | X% | X% |
| + Selective reasoning | X% | X% | X% |
| + MoLoRA (if done) | X% | X% | X% |

This table is the CENTERPIECE of your write-up and what makes this project credible.

---

## PHASE 6: POLISH, PACKAGE & PUBLISH (Weeks 21–24)
**Difficulty: ★★★☆☆ | Time: ~40–50 hours total**

### Week 21–22: Final Model & Quantization

1. Merge your best LoRA adapter(s) into the base model
2. Quantize for deployment:
   - 4-bit GGUF for llama.cpp (broadest compatibility)
   - MLX quantized format for Apple Silicon users
   - Keep an fp16 version for people with more VRAM
3. Create a proper model card on Hugging Face with:
   - Architecture description
   - Training methodology
   - All benchmark results
   - Intended use cases
   - Limitations

### Week 23: Documentation & Write-up

**GitHub Repository Structure:**
```
your-model-name/
├── README.md              # Detailed write-up (this IS your portfolio piece)
├── docs/
│   ├── architecture.md    # CoT structure, special tokens, modifications
│   ├── training.md        # Full training methodology, hyperparameters
│   └── evaluation.md      # All benchmark results with analysis
├── src/
│   ├── data_generation/   # Dataset creation scripts
│   ├── training/          # Training configs and scripts
│   ├── evaluation/        # Eval harnesses and custom benchmarks
│   └── inference/         # Inference code with CoT parsing
├── configs/               # All training YAML configs
├── results/               # Training curves, eval tables, ablations
└── examples/              # Sample inputs/outputs showing the model's reasoning
```

**README should read like a mini research paper:**
1. Abstract: What you built, key results
2. Motivation: Why structured CoT for coding models
3. Method: Architecture changes, training pipeline, data strategy
4. Results: Benchmark tables, ablations, qualitative examples
5. Discussion: What worked, what didn't, future directions

### Week 24: Launch & Share

- Push model weights to Hugging Face Hub
- Publish a blog post (Medium, personal blog, or Hugging Face blog)
- Share on r/LocalLLaMA, r/MachineLearning, Hacker News, X/Twitter
- Create a simple demo (Gradio app or a Hugging Face Space)

---

## PARAMETER QUICK REFERENCE CARD

### LoRA Parameters
| Parameter | Conservative | Balanced | Aggressive |
|-----------|-------------|----------|------------|
| rank | 8 | 16–32 | 64 |
| alpha | 16 | 32–64 | 128 |
| target_modules | q,v only | q,k,v,o | all linear layers |
| dropout | 0.1 | 0.05 | 0.0 |
| layers | 8 | 16 | all 32 |

### Training Parameters
| Parameter | SFT Stage | Rejection Sampling | DPO Stage |
|-----------|-----------|-------------------|-----------|
| learning_rate | 2e-5 | 5e-6 | 5e-7 |
| epochs | 3 | 2 | 1 |
| batch_size (eff.) | 16 | 16 | 8 |
| warmup | 3% | 5% | 10% |
| weight_decay | 0.01 | 0.01 | 0.0 |
| scheduler | cosine | cosine | linear |

### When to Change What
- **Loss not decreasing** → Increase learning rate, increase LoRA rank
- **Loss oscillating wildly** → Decrease learning rate, increase warmup, increase batch size
- **Overfitting (val loss rising)** → Decrease epochs, increase dropout, decrease LoRA rank, add weight decay
- **Catastrophic forgetting (base capabilities lost)** → Decrease learning rate, decrease LoRA layers, lower alpha/rank ratio
- **Output quality good but reasoning bad** → More CoT-focused DPO pairs, increase CoT data proportion
- **Slow training** → Decrease max_seq_length (if data allows), use 4-bit quantized base

---

## USP SUMMARY: WHAT MAKES YOUR MODEL SPECIAL

Your model's unique selling points, in order of importance:

1. **Structured multi-stage reasoning** — Not just `<think>`, but a full pipeline: understand → approach → plan → implement → verify. No other open-source coding model at this scale does this systematically.

2. **Selective reasoning depth** — The model chooses WHEN to reason deeply vs. answer directly. This makes it both fast for simple tasks and thorough for hard ones.

3. **Verified through execution** — Every training example's code was actually executed and tested. The model was trained on WORKING code with CORRECT reasoning, not just plausible text.

4. **Preference-optimized reasoning** — DPO specifically targeted at reasoning quality, not just output correctness. The model learned that good thinking → good code, and was penalized for lucky guesses with bad reasoning.

5. **Comprehensive ablation study** — You can demonstrate exactly how much each component contributes, which puts this above most hobbyist projects and into research territory.

---

## TOTAL TIME ESTIMATE

| Phase | Weeks | Hours | Cumulative |
|-------|-------|-------|------------|
| 1. Foundation | 1–3 | 30–40 | 30–40 |
| 2. Dataset | 4–6 | 50–60 | 80–100 |
| 3. Baseline + CoT | 7–10 | 60–80 | 140–180 |
| 4. DPO + Rejection | 11–14 | 70–90 | 210–270 |
| 5. Architecture | 15–20 | 80–100 | 290–370 |
| 6. Polish & Publish | 21–24 | 40–50 | 330–420 |

**Total: ~330–420 hours over 6 months, or roughly 15–18 hours per week.**

This is aggressive but doable as a dedicated hobby project. If you need to slow down, extend Phase 5 — the experiments can be done sequentially and you can cut less impactful ones.

---

## MILESTONES TO HIT

- [ ] Week 3: Running inference on base model, data pipeline working
- [ ] Week 6: 25K+ clean training examples generated and validated
- [ ] Week 8: First fine-tuned model beating base model on HumanEval
- [ ] Week 10: CoT model showing structured reasoning in outputs
- [ ] Week 14: DPO-trained model showing measurable improvement over SFT-only
- [ ] Week 20: Ablation table complete, USP experiments yielding results
- [ ] Week 24: Model on Hugging Face, write-up published, demo live
