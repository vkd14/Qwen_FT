# Making the 8B Model *Actually* Special
## Cutting-Edge Techniques That Go Beyond Standard Fine-Tuning

This isn't about LoRA rank and learning rates. This is about fundamental changes
to HOW the model reasons, generates, and operates — the stuff that separates a
"fine-tuned model" from a "system" that competes way above its weight class.

---

## 1. LATENT SPACE REASONING (Don't Think in Words)

This is the single most frontier technique you can implement.

**The problem with current reasoning:** Models like DeepSeek-R1 and Qwen3 "think"
by generating text tokens — actual English words that get decoded, displayed, and
eat up your context window. This is massively wasteful. The model doesn't NEED
English to reason. English is just the bottleneck we force on it.

**The breakthrough:** The "Coconut" paper (Chain of Continuous Thought, 2024) showed
that you can train a model to reason in its OWN latent space — using hidden state
vectors instead of text tokens. The model still "thinks," but the thinking happens
as continuous vectors that never get decoded into words.

**How it works:**

```
Standard reasoning (wasteful):
Input → [generate 200 thinking TOKENS as text] → Output code
Each thinking token: embed → 32 transformer layers → decode → re-embed next token
Cost: 200 × full forward pass

Latent reasoning (efficient):
Input → [manipulate hidden states for N steps] → Output code
Each thinking step: hidden_state → lightweight MLP → updated hidden_state
Cost: N × single MLP pass (100× cheaper per step)
```

**Implementation on Qwen3-8B:**

```python
class LatentReasoningModule(nn.Module):
    """
    Instead of generating text tokens for thinking,
    this module iterates on the model's hidden states directly.
    
    The key insight: after the model processes the input prompt,
    the final hidden state already contains a compressed representation
    of the problem. We iterate on this representation to "reason"
    without generating any text.
    """
    def __init__(self, hidden_size=4096, num_reasoning_steps=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_steps = num_reasoning_steps
        
        # Lightweight reasoning MLP — this is where "thinking" happens
        # Much smaller than a full transformer layer
        self.reason_step = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Dropout(0.1)
        )
        
        # Step embedding — each reasoning step has a learned position
        self.step_embed = nn.Embedding(num_reasoning_steps, hidden_size)
        
        # Confidence gate — model learns when to STOP reasoning
        self.confidence = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )
    
    def forward(self, hidden_state):
        """
        hidden_state: [batch, seq_len, hidden_size]
        We operate on the LAST token's hidden state (summary of input)
        """
        h = hidden_state[:, -1, :]  # [batch, hidden_size]
        reasoning_trace = [h]
        
        for step in range(self.num_steps):
            # Add step position information
            step_emb = self.step_embed(
                torch.tensor(step, device=h.device)
            )
            h_input = h + step_emb
            
            # One step of reasoning (residual connection)
            h = h + self.reason_step(h_input)
            reasoning_trace.append(h)
            
            # Check confidence — can we stop early?
            conf = self.confidence(h)
            if conf > 0.95 and step >= 2:  # minimum 2 steps
                break
        
        # Return enriched hidden state back to the transformer
        # This replaces the last token's hidden state
        return h, len(reasoning_trace)
```

**How to train this:**

Phase 1: Train normally with text-based CoT (your standard pipeline)
Phase 2: Distill the text reasoning INTO the latent module:
  - For each training example, run the model with full text CoT → get correct answer
  - Now run the model with latent reasoning module → must produce same answer
  - Loss = MSE(latent_output_hidden, text_cot_output_hidden) + CE(code_output)
  - The latent module learns to produce the same "enriched" hidden state
    that text-based thinking would have produced

**Why this is a killer paper contribution:**
- Coconut paper showed it works for math. YOU show it works for code.
- You get the reasoning quality of a thinking model with 10-50× fewer FLOPs
- You can do a direct comparison: same model, text CoT vs latent reasoning,
  same accuracy, fraction of the compute
- This is literally what the field is moving toward (rumors about o3-mini
  using something similar)

**Evaluation metric:** Accuracy-per-FLOP. Not just "how accurate" but
"how accurate PER UNIT OF COMPUTE." This is the metric that matters for
deployment and this is what makes small models interesting.

---

## 2. MULTI-TOKEN PREDICTION (Generate 4 Code Tokens at Once)

**The standard:** Models predict ONE token at a time. Each token requires a
full forward pass through all 32 layers.

**The innovation:** Meta's "Better & Faster Large Language Models via Multi-Token
Prediction" (2024) showed that training a model to predict the NEXT 4 TOKENS
simultaneously:
- Improves code generation by 12% on HumanEval (at the 8B scale!)
- Makes inference 3× faster with speculative decoding
- Forces the model to learn LONGER-RANGE dependencies

**Why this is especially good for code:** Code has high local predictability.
When you write `for i in range(`, the next tokens `len(` or `n):` are very
predictable. The model should be able to spit out all 4 at once.

**Architecture modification:**

```python
class MultiTokenPredictionHead(nn.Module):
    """
    Instead of one output head predicting the next token,
    we have K heads, each predicting token t+1, t+2, ..., t+K
    
    Key: Each head shares the transformer backbone but has its
    own unembedding layer. Heads are trained independently.
    """
    def __init__(self, hidden_size, vocab_size, K=4):
        super().__init__()
        self.K = K
        # Shared backbone output → K separate prediction heads
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, vocab_size, bias=False)
            )
            for _ in range(K)
        ])
    
    def forward(self, hidden_states):
        """Returns K sets of logits for next K tokens"""
        return [head(hidden_states) for head in self.heads]
    
    def training_loss(self, hidden_states, target_ids):
        """
        target_ids: [batch, seq_len + K]
        For position i, head k predicts token at position i + k + 1
        """
        total_loss = 0
        for k, head in enumerate(self.heads):
            logits = head(hidden_states)  # [batch, seq_len, vocab]
            # Shift targets by k+1
            targets = target_ids[:, k+1:k+1+logits.size(1)]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )
            # Later heads get lower weight (predicting further is harder)
            weight = 1.0 / (k + 1)
            total_loss += weight * loss
        return total_loss
```

**At inference time — Speculative Execution:**
```
Step 1: Forward pass through transformer → get hidden states
Step 2: All 4 heads predict simultaneously → 4 candidate tokens
Step 3: Run ONE more forward pass to verify all 4
Step 4: Accept tokens until first mismatch, reject the rest
Step 5: On average, 2.5-3 tokens accepted per step → 2.5-3× speedup
```

**Combining with your structured reasoning:**
During the `<think>` phase, multi-token prediction is VERY effective because
reasoning text is predictable. During `<code>` phase, it's moderately effective.
This means your thinking phase gets a disproportionate speedup — exactly
where you want it.

**Training cost:** Only adds ~15% to training time (the extra heads are tiny
compared to the transformer). Inference speedup is 2-3×. Net win.

---

## 3. GRPO — WHAT DEEPSEEK ACTUALLY USED (Not DPO)

Everyone talks about DPO, but DeepSeek-R1 used **GRPO (Group Relative Policy
Optimization)** and it's significantly better for reasoning models.

**Why DPO is suboptimal for your use case:**
- DPO needs pre-constructed preference pairs (chosen vs rejected)
- You have to decide BEFORE training what's "good" and "bad"
- It's a one-shot judgment — no nuance between "slightly wrong" and "completely wrong"
- It can't easily handle MULTIPLE quality dimensions (correctness + efficiency + style)

**Why GRPO is better:**
- Generates a GROUP of responses on-the-fly during training
- Scores ALL of them relative to each other
- No need for a separate reward model
- Naturally handles multi-dimensional rewards
- More stable training than PPO (no critic network needed)

**How GRPO works:**

```
For each problem in training batch:
  1. Generate G=8 candidate solutions from current model
  2. Score each solution: r₁, r₂, ..., r₈
  3. Compute group statistics: mean(r), std(r)
  4. Normalize: advantage_i = (rᵢ - mean(r)) / std(r)
  5. Update policy: increase probability of above-average solutions,
     decrease probability of below-average solutions
```

**Implementation:**

```python
class GRPOTrainer:
    def __init__(self, model, ref_model, group_size=8, beta=0.04):
        self.model = model
        self.ref_model = ref_model  # frozen copy of model before GRPO
        self.G = group_size
        self.beta = beta  # KL penalty weight
    
    def compute_reward(self, problem, solution, reasoning):
        """
        Multi-dimensional reward — this is where you define
        what "good" means for YOUR model.
        """
        reward = 0.0
        
        # R1: Correctness (0 or 1) — did the code pass tests?
        passed = execute_and_test(solution, problem.test_cases)
        reward += 5.0 * passed  # heavy weight on correctness
        
        # R2: Reasoning quality (0 to 1) — is the CoT accurate?
        # Check: does reasoning mention the right algorithm?
        # Check: does complexity analysis match actual complexity?
        # Check: does it identify actual edge cases?
        reasoning_score = evaluate_reasoning_quality(reasoning, solution)
        reward += 2.0 * reasoning_score
        
        # R3: Token efficiency (0 to 1) — shorter reasoning for same result
        think_tokens = count_tokens(reasoning)
        efficiency = max(0, 1 - think_tokens / 500)  # penalty over 500 tokens
        reward += 1.0 * efficiency
        
        # R4: Code quality (0 to 1)
        quality = evaluate_code_quality(solution)  # style, naming, comments
        reward += 0.5 * quality
        
        # R5: Bonus for using appropriate reasoning depth
        if problem.difficulty == "easy" and think_tokens < 50:
            reward += 1.0  # reward for NOT overthinking easy problems
        if problem.difficulty == "hard" and think_tokens > 100:
            reward += 0.5  # reward for thinking enough on hard problems
        
        return reward
    
    def train_step(self, problems):
        all_losses = []
        
        for problem in problems:
            # Generate G candidates from current policy
            candidates = []
            for _ in range(self.G):
                output = self.model.generate(
                    problem.prompt,
                    temperature=0.7,
                    max_tokens=2048
                )
                reasoning, code = parse_output(output)
                reward = self.compute_reward(problem, code, reasoning)
                candidates.append({
                    'output': output,
                    'reward': reward,
                    'log_prob': self.model.log_prob(output)
                })
            
            # Compute group-relative advantages
            rewards = [c['reward'] for c in candidates]
            mean_r = np.mean(rewards)
            std_r = np.std(rewards) + 1e-8
            
            for c in candidates:
                c['advantage'] = (c['reward'] - mean_r) / std_r
            
            # Policy gradient with KL penalty
            for c in candidates:
                # Log probability under current policy
                log_pi = self.model.log_prob(c['output'])
                # Log probability under reference policy (frozen)
                log_ref = self.ref_model.log_prob(c['output'])
                
                # GRPO loss: maximize advantage, penalize KL divergence
                kl_penalty = self.beta * (log_pi - log_ref)
                loss = -(c['advantage'] * log_pi - kl_penalty)
                all_losses.append(loss)
        
        return torch.stack(all_losses).mean()
```

**Why this produces "crazy good" reasoning:**
- The model discovers its OWN best reasoning strategies through exploration
- Solutions that are correct + efficient + well-reasoned get reinforced
- Solutions that are correct but with bad reasoning get PENALIZED (this is huge)
- The group comparison means the model always has a moving target to improve against
- You can tune reward weights to emphasize whatever you care about

**The multi-dimensional reward is the key differentiator.** DPO gives you
binary chosen/rejected. GRPO gives you a nuanced signal across correctness,
reasoning quality, efficiency, and code style simultaneously.

---

## 4. PROCESS REWARD MODEL (Score Every Step, Not Just Final Answer)

This is what separates OpenAI's o1 from everything else. Instead of checking
"did the final code work?" (Outcome Reward Model / ORM), you check
"was each STEP of reasoning correct?" (Process Reward Model / PRM).

**Why this matters:**

```
Outcome Reward (what everyone does):
  Problem → [100 thinking tokens] → Code → Execute → Pass/Fail
  Reward signal: 1 bit of information for 100 tokens of reasoning

Process Reward (what you should do):
  Problem → [Step 1: ✓] → [Step 2: ✓] → [Step 3: ✗ wrong!] → [Step 4: ✓] → Code
  Reward signal: 1 bit PER STEP — 100× more training signal
```

**Building a PRM for code reasoning:**

```python
class ProcessRewardModel(nn.Module):
    """
    Takes a reasoning trace and scores EACH STEP independently.
    Built on top of Qwen3-8B with a value head.
    
    Training data: Human-annotated or LLM-annotated reasoning traces
    where each step is marked as correct/incorrect/neutral.
    """
    def __init__(self, base_model):
        super().__init__()
        self.backbone = base_model  # Qwen3-8B (frozen or fine-tuned)
        self.value_head = nn.Linear(base_model.config.hidden_size, 1)
    
    def forward(self, input_ids, step_boundaries):
        """
        input_ids: the full reasoning trace
        step_boundaries: list of token positions where each step ends
        
        Returns: score for each step
        """
        hidden = self.backbone(input_ids).last_hidden_state
        
        step_scores = []
        for boundary in step_boundaries:
            step_hidden = hidden[:, boundary, :]
            score = torch.sigmoid(self.value_head(step_hidden))
            step_scores.append(score)
        
        return step_scores
```

**How to generate PRM training data (without human annotation):**

This is the clever part. You don't need humans to label each step.

```
Method: "Monte Carlo Step Verification"

For each problem:
1. Generate full reasoning trace with N steps
2. For each step i:
   a. Take the reasoning up to step i
   b. Generate 32 completions from that point
   c. Check how many completions lead to correct final code
   d. Step i's score = fraction of correct completions
   
If step 3 has a mistake:
  - Completions from step 1-2 → many correct (good foundation)
  - Completions from step 3 → few correct (bad step introduced)
  - Completions from step 4+ → few correct (building on mistake)

This automatically identifies which steps are good and which are bad.
```

**Using the PRM during GRPO training:**

```python
def compute_reward_with_prm(problem, solution, reasoning):
    """Enhanced reward using Process Reward Model"""
    
    # Outcome reward (did the code work?)
    outcome_reward = 5.0 * execute_and_test(solution, problem.test_cases)
    
    # Process reward (was each reasoning step good?)
    steps = parse_reasoning_steps(reasoning)
    step_scores = prm_model(reasoning, step_boundaries)
    process_reward = 2.0 * mean(step_scores)
    
    # BONUS: penalize solutions where final code is correct
    # but reasoning steps are wrong (lucky guesses)
    if outcome_reward > 0 and process_reward < 0.5:
        outcome_reward *= 0.3  # heavy penalty for lucky guesses
    
    return outcome_reward + process_reward
```

**Why this produces better reasoning than anything else:**
- The model can't get away with bad reasoning that happens to produce correct code
- Every step is accountable — the model learns that early mistakes cascade
- It learns to SELF-CORRECT mid-reasoning because wrong steps get penalized
- This is the closest thing to "teaching the model to actually think" that exists

---

## 5. GRAMMAR-CONSTRAINED DECODING (Impossible to Generate Invalid Code)

**The problem:** Even the best code models sometimes generate syntactically
invalid code — mismatched brackets, invalid indentation, wrong keywords.

**The solution:** During the CODE generation phase (not thinking), constrain
the model's output to ONLY syntactically valid Python/JS/etc.

**How it works:**

```
Normal decoding:
  Model predicts token probabilities → sample → might be invalid
  "def foo(x):" → "  ret" → "urn" → " x" → " +" → " +" → SYNTAX ERROR

Grammar-constrained decoding:
  Model predicts token probabilities → MASK invalid tokens → sample from valid only
  "def foo(x):" → "  ret" → "urn" → " x" → (mask operators, only allow valid next) → valid code guaranteed
```

**Implementation using `outlines` library (works with any model):**

```python
from outlines import models, generate
import outlines.grammars as grammars

# Load your fine-tuned Qwen3-8B
model = models.transformers("your-model-path")

# Define Python grammar (simplified)
python_grammar = grammars.PYTHON

# Create constrained generator
generator = generate.cfg(model, python_grammar)

# This will ONLY generate syntactically valid Python
code = generator("Write a function to sort a list")
# Guaranteed: no syntax errors, proper indentation, matched brackets
```

**For your structured reasoning format, define a CUSTOM grammar:**

```ebnf
response     ::= think_block code_block verify_block?
think_block  ::= "<think>" reasoning "</think>"
reasoning    ::= understand_step approach_step plan_step
understand_step ::= "<understand>" text "</understand>"
approach_step   ::= "<approach>" text "</approach>"
plan_step       ::= "<plan>" text "</plan>"
code_block   ::= "<code>" python_code "</code>"
verify_block ::= "<verify>" test_cases "</verify>"
python_code  ::= (valid_python_statement "\n")+
text         ::= (word " ")+
```

**The two-phase approach:**

```
Phase 1 — Thinking: UNCONSTRAINED generation
  Let the model think freely in natural language
  No grammar constraints — creativity matters here

Phase 2 — Code: GRAMMAR-CONSTRAINED generation
  Switch to constrained decoding
  Every token MUST be valid Python/JS/Rust
  Eliminates entire categories of errors

Phase 3 — Verification: SEMI-CONSTRAINED
  Must follow test format but content is free
```

**Why this is a major differentiator:**
- Baseline model: 85% of generated code compiles
- With grammar constraints: 99.9% compiles
- You just eliminated 15% of failures for FREE (no training needed)
- Combine with your trained reasoning → the remaining errors are LOGIC errors,
  not syntax errors → much higher effective accuracy

**Advanced: Type-Aware Constrained Decoding**

Go beyond syntax — constrain based on TYPE correctness:

```python
# If the function signature says -> List[int]:
# Constrain return statements to only return lists

def constrained_decode_typed(model, function_signature):
    return_type = parse_return_type(function_signature)
    
    if return_type == "List[int]":
        # Only allow: return [...], return sorted(...), return list(...)
        # Block: return 42, return "hello", return None
        mask = create_type_mask(return_type, vocabulary)
        # Apply mask at each return statement position
```

**This doesn't exist yet as a published technique for code LLMs.**
Type-aware constrained decoding could be a paper contribution on its own.

---

## 6. MCP AGENT ARCHITECTURE — THE REAL DEAL

Forget basic tool calling. Here's how to build a full MCP-powered coding agent
around your model.

### 6a. The Agent Loop Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    MCP CODING AGENT                          │
│                                                              │
│  ┌─────────────┐                                            │
│  │ YOUR 8B     │◄──── MCP Protocol ────┐                   │
│  │ MODEL       │                        │                   │
│  │ (reasoning  │────► Actions ──────►┌──┴──────────────┐   │
│  │  engine)    │                     │  TOOL SERVERS    │   │
│  └─────────────┘                     │                  │   │
│       ▲                              │  ├─ Filesystem   │   │
│       │                              │  ├─ Code Executor│   │
│       │ Observations                 │  ├─ Git          │   │
│       │                              │  ├─ Linter/AST   │   │
│       │                              │  ├─ Test Runner  │   │
│       └──────────────────────────────│  ├─ Debugger     │   │
│                                      │  ├─ Package Mgr  │   │
│                                      │  ├─ Doc Search   │   │
│                                      │  └─ Web Search   │   │
│                                      └──────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ STATE MANAGER                                        │   │
│  │ - Conversation history (compacted)                   │   │
│  │ - File context (currently open files)                │   │
│  │ - Execution results (last N)                         │   │
│  │ - Error stack traces                                 │   │
│  │ - Test results                                       │   │
│  └──────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
```

### 6b. MCP Tool Definitions for Code

```json
{
  "tools": [
    {
      "name": "read_file",
      "description": "Read a source file. Returns content with line numbers.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "path": {"type": "string"},
          "start_line": {"type": "integer"},
          "end_line": {"type": "integer"}
        },
        "required": ["path"]
      }
    },
    {
      "name": "write_file",
      "description": "Write or overwrite a file with new content.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "path": {"type": "string"},
          "content": {"type": "string"}
        },
        "required": ["path", "content"]
      }
    },
    {
      "name": "edit_file",
      "description": "Replace specific lines in a file. Surgical edit.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "path": {"type": "string"},
          "old_text": {"type": "string", "description": "Exact text to find"},
          "new_text": {"type": "string", "description": "Replacement text"}
        },
        "required": ["path", "old_text", "new_text"]
      }
    },
    {
      "name": "execute",
      "description": "Execute code in a sandboxed environment. Returns stdout, stderr, exit code.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "language": {"type": "string", "enum": ["python", "javascript", "rust", "go", "bash"]},
          "code": {"type": "string"},
          "timeout_seconds": {"type": "integer", "default": 30}
        },
        "required": ["language", "code"]
      }
    },
    {
      "name": "run_tests",
      "description": "Execute test suite for a project.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "test_path": {"type": "string"},
          "test_framework": {"type": "string", "enum": ["pytest", "jest", "cargo_test", "go_test"]}
        },
        "required": ["test_path"]
      }
    },
    {
      "name": "lint",
      "description": "Run linter/type checker on code.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "path": {"type": "string"},
          "tool": {"type": "string", "enum": ["ruff", "mypy", "eslint", "clippy"]}
        },
        "required": ["path"]
      }
    },
    {
      "name": "search_codebase",
      "description": "Semantic search across the codebase. Finds relevant functions, classes, patterns.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "query": {"type": "string"},
          "file_pattern": {"type": "string", "description": "Glob pattern like '*.py'"}
        },
        "required": ["query"]
      }
    },
    {
      "name": "get_ast",
      "description": "Parse file and return Abstract Syntax Tree. Shows structure without reading every line.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "path": {"type": "string"},
          "depth": {"type": "integer", "default": 2, "description": "How deep to show (1=classes/functions only, 2=methods, 3=all)"}
        },
        "required": ["path"]
      }
    },
    {
      "name": "git",
      "description": "Git operations — diff, log, blame, status.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "command": {"type": "string", "enum": ["diff", "log", "blame", "status", "show"]},
          "args": {"type": "string"}
        },
        "required": ["command"]
      }
    },
    {
      "name": "search_docs",
      "description": "Search library documentation. Returns relevant API signatures and usage examples.",
      "inputSchema": {
        "type": "object",
        "properties": {
          "library": {"type": "string"},
          "query": {"type": "string"}
        },
        "required": ["library", "query"]
      }
    }
  ]
}
```

### 6c. Training the Model for Tool Use

**This is the critical part.** You need to train the model to DECIDE when
to use tools vs when to just write code from memory.

**Training data format:**

```
<|im_start|>system
You are a coding assistant with access to tools via MCP.
Available tools: read_file, write_file, execute, run_tests, lint, search_codebase, git
Use tools when you need to: read existing code, verify your solution works,
check documentation, understand codebase structure.
Do NOT use tools when: you can confidently write the solution from knowledge alone.
<|im_end|>

<|im_start|>user
Fix the pagination bug in our API — the offset calculation is wrong
<|im_end|>

<|im_start|>assistant
<think>
  Pagination bug in offset calculation. I need to see the current implementation.
</think>

<tool_use>
{"name": "search_codebase", "input": {"query": "pagination offset", "file_pattern": "*.py"}}
</tool_use>

<tool_result>
api/views.py:45 — def get_paginated_results(page, per_page):
api/views.py:46 —     offset = page * per_page  # BUG: page is 1-indexed
api/utils.py:12 — PAGE_SIZE = 20
</tool_result>

<think>
  Found it. Line 46: `offset = page * per_page`
  If page=1 and per_page=20, offset=20, which SKIPS the first 20 items.
  Should be: offset = (page - 1) * per_page
  Let me also check if there are tests.
</think>

<tool_use>
{"name": "search_codebase", "input": {"query": "test pagination", "file_pattern": "test_*.py"}}
</tool_use>

<tool_result>
tests/test_api.py:78 — def test_pagination():
tests/test_api.py:79 —     # Only tests page=0 case
</tool_result>

<tool_use>
{"name": "read_file", "input": {"path": "api/views.py", "start_line": 40, "end_line": 55}}
</tool_use>

<tool_result>
40: def get_paginated_results(page, per_page):
41:     """Get paginated results from database."""
42:     if page < 1:
43:         page = 1
44:     if per_page > 100:
45:         per_page = 100
46:     offset = page * per_page
47:     results = db.query(Item).offset(offset).limit(per_page).all()
48:     total = db.query(Item).count()
49:     return {
50:         "items": results,
51:         "page": page,
52:         "per_page": per_page,
53:         "total": total,
54:         "pages": ceil(total / per_page)
55:     }
</tool_result>

<think>
  Confirmed. Fix is on line 46.
  offset = (page - 1) * per_page
  I should also add a proper test for page=1.
</think>

<tool_use>
{"name": "edit_file", "input": {
  "path": "api/views.py",
  "old_text": "    offset = page * per_page",
  "new_text": "    offset = (page - 1) * per_page"
}}
</tool_use>

<tool_result>
File edited successfully: api/views.py:46
</tool_result>

<tool_use>
{"name": "run_tests", "input": {"test_path": "tests/test_api.py"}}
</tool_use>

<tool_result>
tests/test_api.py::test_pagination PASSED
tests/test_api.py::test_api_health PASSED
2 passed in 0.3s
</tool_result>

The bug was on line 46 of `api/views.py`. The offset calculation used
`page * per_page` but since pages are 1-indexed, it should be
`(page - 1) * per_page`. Fixed and tests pass.

I'd also recommend adding a test for page=1 specifically:
```python
def test_pagination_first_page():
    results = get_paginated_results(page=1, per_page=20)
    assert results["items"][0].id == 1  # First item, not 21st
```
<|im_end|>
```

**Generate 3-5K examples like this** using Claude API with tool-use enabled.
The key is teaching the model the DECISION of when to use tools:
- Simple algorithm question → no tools, just think and code
- Bug in existing codebase → read files, understand context, then fix
- "Does this work?" → execute and test
- "Use library X" → search docs first

### 6d. Tool-Augmented Reasoning Loop

**The most powerful pattern: ITERATE using tools inside reasoning.**

```
Attempt 1:
<think>I'll implement quicksort with Hoare partition</think>
<code>def quicksort(arr): ...</code>
<tool_use>{"name": "execute", "input": {"language": "python", "code": "...test code..."}}</tool_use>
<tool_result>FAIL: RecursionError on [1,1,1,1,1]</tool_result>

<think>
  Hoare partition infinite loops on all-equal arrays.
  Need to handle duplicates. Switch to three-way partition (Dutch National Flag).
</think>
<code>def quicksort(arr): ... # three-way partition</code>
<tool_use>{"name": "execute", "input": {"language": "python", "code": "...test code..."}}</tool_use>
<tool_result>PASS: all test cases</tool_result>
```

**This is the agent loop.** Think → Act → Observe → Think → Act → Observe...
Training the model on traces like this teaches it to USE feedback, not just
generate one-shot answers.

---

## 7. TOKENIZER SURGERY FOR CODE

**The hidden bottleneck nobody talks about.** General-purpose tokenizers
(like Qwen's) waste tokens on code because they were trained on natural language.

**Examples of token waste:**

```
Code:                       Tokens (Qwen tokenizer):
"    def __init__(self):"   ["    ", "def", " __", "init", "__(", "self", "):"]
                            = 7 tokens

Ideal code tokenizer:
"    def __init__(self):"   ["    def ", "__init__", "(self):"]
                            = 3 tokens
```

**4 levels of indentation (Python):** `"                "` = 4 tokens of PURE WHITESPACE

**What you can do (without retraining the tokenizer from scratch):**

### 7a. Whitespace Compression Tokens

Add special tokens that represent common indentation patterns:

```python
special_tokens = {
    "<indent1>": "    ",           # 4 spaces (1 level)
    "<indent2>": "        ",       # 8 spaces (2 levels)
    "<indent3>": "            ",   # 12 spaces (3 levels)
    "<indent4>": "                ",# 16 spaces (4 levels)
    "<newline_indent1>": "\n    ",
    "<newline_indent2>": "\n        ",
    "<newline_indent3>": "\n            ",
    "<empty_line>": "\n\n",
}

# Before tokenization, replace patterns:
code = code.replace("\n    ", "<newline_indent1>")
code = code.replace("\n        ", "<newline_indent2>")
# etc.

# This saves ~15-20% of tokens for Python code
# Which means: faster training, longer effective context, cheaper inference
```

### 7b. Common Code Pattern Tokens

Add tokens for the most frequent code patterns:

```python
code_pattern_tokens = {
    "<def_init>": "def __init__(self",
    "<def_forward>": "def forward(self",
    "<import_from>": "from ",
    "<return_self>": "return self",
    "<if_none>": "if x is None:",
    "<for_range>": "for i in range(",
    "<try_except>": "try:\n        ",
    "<list_comp>": "[x for x in ",
    "<dict_comp>": "{k: v for k, v in ",
    "<async_def>": "async def ",
    "<self_dot>": "self.",
    "<cls_dot>": "cls.",
    "<np_array>": "np.array(",
    "<torch_tensor>": "torch.tensor(",
}
```

**Token savings analysis:**

| Pattern | Standard Tokens | With Special Token | Savings |
|---------|----------------|-------------------|---------|
| `def __init__(self):` | 7 | 2 (`<def_init>` + `):`) | 71% |
| `for i in range(len(` | 8 | 3 (`<for_range>` + `len(`) | 62% |
| 4-level indented line | 4-5 waste tokens | 1 token | 80% |
| Average Python function | ~150 tokens | ~110 tokens | 27% |

**27% fewer tokens means:**
- 27% faster training and inference
- 27% longer effective context window (8192 → effective 10,400)
- 27% less memory for KV cache

### 7c. AST-Aware Tokenization

**Most advanced approach:** Don't tokenize code as text at all. Parse it into
an AST (Abstract Syntax Tree) and tokenize the STRUCTURE.

```python
# Standard tokenization of:
# result = [x**2 for x in range(10) if x % 2 == 0]

# Text tokens (15+ tokens):
# ["result", " =", " [", "x", "**", "2", " for", " x", " in", " range", 
#  "(", "10", ")", " if", " x", " %", " 2", " ==", " 0", "]"]

# AST tokenization (8 tokens):
# [<assign>, "result", <listcomp>, <power>, "x", "2", 
#  <range>, "10", <filter>, <mod>, "x", "2", <eq>, "0"]

# The AST version captures STRUCTURE, not syntax
# The model learns operations, not formatting
```

**This is a research contribution on its own.** AST-aware tokenization for
code LLMs hasn't been done well at the 8B scale. If you show that it improves
code generation accuracy AND reduces token count, that's publishable.

---

## 8. ACTIVATION STEERING (Zero-Shot Capability Enhancement)

**The idea:** Find specific directions in the model's activation space that
correspond to "reasoning quality" or "code correctness," then AMPLIFY those
directions at inference time. No training needed.

**How it works:**

```python
def find_reasoning_direction(model, good_examples, bad_examples):
    """
    good_examples: prompts where model reasons well and gets correct code
    bad_examples: same prompts where model reasons poorly or gets wrong code
    
    The difference in activations = the "reasoning direction"
    """
    good_activations = []
    bad_activations = []
    
    for good, bad in zip(good_examples, bad_examples):
        # Get hidden states at a specific layer (typically layer 16-24)
        h_good = model.get_hidden_states(good, layer=20)  # [seq, hidden]
        h_bad = model.get_hidden_states(bad, layer=20)
        
        # Take mean across sequence positions
        good_activations.append(h_good.mean(dim=0))
        bad_activations.append(h_bad.mean(dim=0))
    
    # The reasoning direction = mean(good) - mean(bad)
    good_mean = torch.stack(good_activations).mean(dim=0)
    bad_mean = torch.stack(bad_activations).mean(dim=0)
    
    reasoning_direction = good_mean - bad_mean
    reasoning_direction = reasoning_direction / reasoning_direction.norm()
    
    return reasoning_direction

def steer_generation(model, prompt, reasoning_direction, alpha=1.5):
    """
    During generation, ADD the reasoning direction to hidden states.
    alpha controls strength: 1.0 = subtle, 2.0 = strong, 3.0 = too much
    """
    def hook_fn(module, input, output):
        # Add reasoning direction to hidden states
        output[0] = output[0] + alpha * reasoning_direction
        return output
    
    # Register hook on layer 20
    handle = model.layers[20].register_forward_hook(hook_fn)
    
    # Generate with steering active
    output = model.generate(prompt)
    
    handle.remove()
    return output
```

**What directions to find and amplify:**

```
1. "Careful reasoning" direction
   Good: examples where model checks edge cases, considers alternatives
   Bad: examples where model rushes to first solution

2. "Code correctness" direction  
   Good: examples producing code that passes all tests
   Bad: examples with subtle bugs

3. "Efficiency awareness" direction
   Good: examples where model chooses optimal algorithm
   Bad: examples where model uses brute force

4. "Tool use" direction
   Good: examples where model appropriately uses tools
   Bad: examples where model hallucinates instead of checking

5. "Concise reasoning" direction
   Good: examples with tight, focused reasoning
   Bad: examples with rambling, unfocused thinking
```

**Why this is powerful:** You can combine multiple steering vectors with different
weights. At inference time, you literally DIAL UP reasoning quality, code correctness,
and efficiency. No retraining. And you can adjust per-problem:

```python
# Easy problem: low reasoning, high correctness
steer(reasoning_alpha=0.5, correctness_alpha=2.0, efficiency_alpha=1.0)

# Hard problem: high reasoning, high correctness, high efficiency
steer(reasoning_alpha=2.0, correctness_alpha=2.0, efficiency_alpha=2.0)
```

---

## 9. CONTEXT WINDOW ENGINEERING

### 9a. Hierarchical Context for Large Codebases

**The problem:** 8192 tokens can't fit an entire codebase. But the model needs
to understand project structure to write good code.

**The solution: Three-tier context system:**

```
Tier 1 — Project Map (always present, ~500 tokens):
  project/
  ├── src/
  │   ├── models/     # Data models (User, Product, Order)
  │   ├── api/        # REST endpoints
  │   ├── services/   # Business logic
  │   └── utils/      # Helpers
  ├── tests/
  └── config/

Tier 2 — Relevant File Summaries (loaded on demand, ~1000 tokens):
  src/models/user.py: User class with fields (id, name, email, role)
    Methods: create(), update(), delete(), authenticate()
  src/api/auth.py: Authentication endpoints
    Routes: POST /login, POST /register, POST /refresh

Tier 3 — Actual Code (only the files being worked on, ~4000 tokens):
  [Full content of the specific file being edited]
```

**Training the model to work with this hierarchy:**

Generate training data where the model receives hierarchical context and must:
1. Use Tier 1 to understand project structure
2. Request Tier 2 summaries for relevant files (via tool use)
3. Request Tier 3 full code only when needed
4. Make changes with awareness of the full project

### 9b. Context Compression via Summarization

**At inference time:** Before filling the context window, compress earlier
parts of the conversation:

```python
def compress_context(conversation_history, model, max_tokens=1024):
    """
    Keep recent messages in full, compress older messages.
    """
    recent = conversation_history[-3:]    # Last 3 messages: full text
    older = conversation_history[:-3]     # Older messages: summarize
    
    if older:
        summary_prompt = f"""Summarize the key information from this conversation 
        in bullet points. Focus on: decisions made, code written, bugs found, 
        files modified. Be extremely concise.
        
        {format_messages(older)}"""
        
        summary = model.generate(summary_prompt, max_tokens=200)
        compressed = [{"role": "system", "content": f"Previous context: {summary}"}]
    else:
        compressed = []
    
    return compressed + recent
```

### 9c. Instruction Caching for Repeated Patterns

**The idea:** Pre-compute and cache the KV states for your system prompt and
common instruction patterns. Don't re-process them for every query.

```python
class InstructionCache:
    def __init__(self, model):
        self.model = model
        self.cache = {}
    
    def precompute(self, system_prompt):
        """Run system prompt through model once, cache KV states"""
        with torch.no_grad():
            outputs = self.model(
                tokenize(system_prompt),
                use_cache=True
            )
            self.cache["system"] = outputs.past_key_values
    
    def generate_with_cache(self, user_prompt):
        """Start generation from cached KV states — skip system prompt processing"""
        return self.model.generate(
            tokenize(user_prompt),
            past_key_values=self.cache["system"]
        )
```

**Savings:** Your structured reasoning system prompt is ~500 tokens.
At 32 layers, that's 500 × 32 × 2 (K+V) × 4096 (hidden) × 2 (bytes) = ~250MB
of KV states that you compute ONCE and reuse forever.

---

## 10. EVALUATION BEYOND HUMANEVAL

HumanEval is necessary but NOT sufficient. Here's your evaluation suite:

### 10a. Multi-Dimensional Benchmark Suite

```
Benchmark          | What It Tests                     | Your Target
-------------------|-----------------------------------|------------
HumanEval          | Basic function generation          | 88-92%
HumanEval+         | Same but with harder tests         | 82-87%
MBPP               | Broader basic coding               | 82-88%
MBPP+              | Harder test cases                  | 75-82%
LiveCodeBench      | New problems (no contamination)    | 60-70%
BigCodeBench       | Complex real-world tasks           | 35-45%
CRUXEval           | Code reasoning/understanding       | 65-75%
SWE-bench Lite     | Real GitHub issues                 | 15-25%
```

### 10b. Your Custom Benchmarks (This Is What Makes The Paper Strong)

Create benchmarks that test YOUR specific innovations:

```
1. Reasoning Accuracy Benchmark
   - 500 problems with ANNOTATED correct reasoning traces
   - Score: is the model's reasoning correct, not just the code?
   - No existing benchmark does this for code

2. Token Efficiency Benchmark
   - 500 problems across 5 difficulty levels
   - Metric: accuracy per token generated
   - Pareto curve: accuracy vs compute

3. Adaptive Reasoning Benchmark
   - 100 trivial problems + 100 medium + 100 hard
   - Metric: does the model use MORE reasoning for harder problems?
   - Ideal: <20 thinking tokens for trivial, 100-200 for hard

4. Tool Use Appropriateness Benchmark
   - 200 problems: 100 where tools are needed, 100 where they're not
   - Metric: does the model use tools when (and only when) appropriate?

5. Self-Correction Benchmark
   - 200 problems where first attempt is likely to fail
   - Metric: how often does the model catch and fix its own errors?
   - Separate score for: identified the bug + fixed the bug

6. Multi-File Understanding Benchmark
   - 50 coding tasks that require understanding 2-3 files
   - Metric: correct code that properly interfaces with existing code
```

**Creating these benchmarks IS a paper contribution.** You can release them
as community resources.

---

## IMPLEMENTATION PRIORITY — THE REAL ROADMAP

### Phase 1: Foundation (Month 1-2)
- Standard SFT with structured CoT ← you already have this planned
- Add whitespace compression tokens to tokenizer
- Implement curriculum learning (easy → hard)
- Build evaluation suite (all benchmarks above)

### Phase 2: Make It Smart (Month 2-3)  
- GRPO with multi-dimensional rewards (replace DPO in your plan)
- Process Reward Model (Monte Carlo step verification)
- Contrastive reasoning training
- Tool-use training data generation

### Phase 3: Make It Efficient (Month 3-4)
- Token budget controller (learned compute allocation)
- Grammar-constrained decoding for code phase
- Multi-token prediction heads
- Activation steering vectors

### Phase 4: Make It Agentic (Month 4-5)
- MCP tool integration training
- Execution-guided refinement loop
- Hierarchical context management
- Self-correction training

### Phase 5: Make It Ship (Month 5-6)
- Full evaluation across all benchmarks
- Ablation study (each component's contribution)
- Latent reasoning distillation (stretch goal)
- Quantize (GGUF + MLX), push to HuggingFace
- Write paper, release benchmarks

---

## THE PAPER THIS BUILDS

**Title:** "Efficient Structured Reasoning with Adaptive Compute for Code Generation
in Small Language Models"

**Contributions (each is novel):**
1. Structured multi-stage reasoning architecture for code with learned depth allocation
2. GRPO with process-level rewards for reasoning quality (not just code correctness)
3. Grammar-constrained decoding eliminating syntactic errors at zero training cost
4. Token efficiency analysis showing 60% compute reduction at matched accuracy
5. MCP-integrated agent architecture for real-world coding tasks
6. New benchmarks: Reasoning Accuracy, Token Efficiency, Tool Appropriateness

**Why a venue would accept this:**
- It's a SYSTEM paper with multiple controlled ablations
- Each component is independently useful
- The efficiency angle is timely (everyone wants smaller, faster models)
- Benchmarks are a community contribution
- Everything is reproducible on consumer hardware
- Open-source model + benchmarks + training code

This isn't just a fine-tuning exercise. This is a research SYSTEM.