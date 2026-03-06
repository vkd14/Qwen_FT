# EMNLP 2026 Submission Battle Plan
## ARR Deadline: May 25, 2026 | Start: March 3, 2026 | 12 Weeks

---

## PAPER SCOPE

**Title:** Structured Reasoning with Adaptive Depth Allocation
        for Code Generation in Small Language Models

**Venue:** EMNLP 2026 (Budapest, October 22-26)
**Submission:** ACL Rolling Review, May 25 cycle
**Format:** Long paper (8 pages + references)

**Three Contributions:**
1. Structured multi-stage CoT vs flat CoT for code (architecture)
2. Reasoning-quality DPO alignment (training innovation)
3. Adaptive reasoning depth with token efficiency analysis (efficiency)

---

## WEEK-BY-WEEK PLAN

### WEEK 1: March 3-9 — ENVIRONMENT + DATA PIPELINE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Install MLX stack: mlx, mlx-lm, mlx-lm-lora
- [ ] Download Qwen3-8B-4bit, verify generation works
- [ ] Set up data generation pipeline with Claude API
- [ ] Design data format (ChatML with structured CoT tokens)
- [ ] Start generating first batch of training examples

**Data format design:**
```
Three variants of SAME problems:
  A) Plain: prompt → code only (no thinking)
  B) Flat CoT: prompt → <think>free text</think> → code
  C) Structured CoT: prompt → <think><understand>...</understand>
     <approach>...</approach><plan>...</plan></think> → code → <verify>...</verify>
```

**API budget:** ~$50-80 for 15K examples from Claude
**Hours this week:** 15-18

---

### WEEK 2: March 10-16 — DATA GENERATION (MAIN PUSH)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Generate 5K plain code examples (variant A)
- [ ] Generate 5K flat CoT examples (variant B)
- [ ] Generate 5K structured CoT examples (variant C)
- [ ] Execute ALL generated code in sandbox
- [ ] Filter to passing examples only
- [ ] Label difficulty: easy/medium/hard (by problem complexity)

**Dataset composition:**
- Code generation: 30%
- Debugging: 15%
- Multi-step algorithms: 20%
- Explanation + code: 10%
- Refactoring: 10%
- Architecture/design: 10%
- Test writing: 5%

**Language mix:** Python 50%, JS/TS 20%, Rust/Go 15%, Other 15%

**Quality gate:** Only keep examples where code passes ALL test cases.
Expected yield: ~70-80% pass rate → ~10-12K clean examples.

**Hours this week:** 20+ (data quality is everything)

---

### WEEK 3: March 17-23 — ARCHITECTURE + FIRST SFT RUN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Add special tokens to tokenizer:
      <think>, </think>, <understand>, </understand>,
      <approach>, </approach>, <plan>, </plan>,
      <code>, </code>, <verify>, </verify>, <direct>
- [ ] Resize model embeddings
- [ ] Format all three dataset variants as JSONL
- [ ] Run FIRST SFT experiment: Variant A (plain, baseline)
- [ ] Track training loss, validation loss

**SFT Config:**
```yaml
model: mlx-community/Qwen3-8B-4bit
train_type: lora
lora_rank: 16
lora_alpha: 32
learning_rate: 2e-5
batch_size: 2
gradient_accumulation_steps: 8
max_seq_length: 4096
iters: 1500  # ~3 epochs over 5K examples
```

**Training time estimate:** ~8-10 hours per run on M1 Max
**Hours this week:** 18-20

---

### WEEK 4: March 24-30 — THREE-VARIANT SFT TRAINING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Run SFT Variant B: Flat CoT data
- [ ] Run SFT Variant C: Structured CoT data
- [ ] Run SFT Variant D: Mixed (40% plain + 60% structured)
- [ ] Quick eval: HumanEval pass@1 for all 4 variants
- [ ] Identify best-performing variant → base for next phase

**Expected results:**
| Variant | Data | Expected HumanEval |
|---------|------|--------------------|
| Base Qwen3-8B | none | ~72-78% |
| A: Plain SFT | code only | ~78-84% |
| B: Flat CoT | <think>...</think> | ~80-86% |
| C: Structured CoT | multi-stage | ~82-88% |
| D: Mixed | 40/60 | ~83-89% |

**This is your FIRST ablation row.** If C/D > B > A, you already
have a publishable result (structured > flat for code).

**Hours this week:** 15-18 (mostly waiting for training runs)

---

### WEEK 5: March 31 - April 6 — REJECTION SAMPLING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Take best SFT model (likely D: Mixed)
- [ ] Generate N=8 solutions for 3K problems
- [ ] Execute all solutions → filter passing ones
- [ ] Score: correctness (binary) + reasoning quality (0-1)
- [ ] Keep top 2 solutions per problem → ~4-5K curated examples
- [ ] Retrain with lower LR (5e-6), rank=32, 2 epochs

**Reasoning quality scoring (automated):**
- Does thinking mention correct algorithm? (+0.3)
- Does it identify edge cases? (+0.3)
- Does it match actual code complexity? (+0.2)
- Is reasoning concise (not verbose)? (+0.2)

**CRITICAL:** Separate "correct code + good reasoning" from
"correct code + bad reasoning". You need BOTH categories for
the DPO phase. SAVE the bad-reasoning-correct-code pairs.

**Hours this week:** 20+

---

### WEEK 6: April 7-13 — DPO ALIGNMENT (CONTRIBUTION 2)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Create preference pairs:
      Chosen: correct reasoning → correct code
      Rejected TYPE 1: wrong reasoning → correct code (lucky guess)
      Rejected TYPE 2: wrong reasoning → wrong code
- [ ] Run DPO on best rejection-sampled model
- [ ] Compare: DPO with standard pairs vs reasoning-quality pairs
- [ ] Eval: HumanEval, MBPP

**DPO Config:**
```yaml
model: [best model from Week 5]
train_mode: dpo
beta: 0.1
dpo_cpo_loss_type: sigmoid
batch_size: 2
learning_rate: 5e-6
iters: 300
```

**The key experiment:** Train two DPO variants:
  DPO-Standard: chosen=passes tests, rejected=fails tests
  DPO-Reasoning: chosen=good reasoning+passes, rejected=bad reasoning+passes

If DPO-Reasoning > DPO-Standard on HARDER unseen problems,
you've shown reasoning quality causally affects generalization.
That's Contribution 2.

**Hours this week:** 18-20

---

### WEEK 7: April 14-20 — ADAPTIVE DEPTH EXPERIMENTS (CONTRIBUTION 3)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Measure thinking tokens per problem across easy/medium/hard
- [ ] Does the model naturally use MORE tokens for harder problems?
- [ ] Create accuracy-vs-tokens Pareto curve
- [ ] Test <direct> mode: skip thinking for easy problems
- [ ] Compare: always-think vs never-think vs adaptive
- [ ] Measure: total tokens, accuracy, tokens-per-correct-answer

**The key result:**
"Our model achieves X% accuracy with Y average thinking tokens.
Always-thinking achieves X+2% but uses 3Y tokens.
Never-thinking achieves X-8% with 0 thinking tokens.
Adaptive reasoning finds the optimal tradeoff."

Plot this as a Pareto curve → this IS the efficiency story.

**Also this week:** Start running additional benchmarks:
- MBPP / MBPP+
- LiveCodeBench (if available, no contamination)
- CRUXEval (code reasoning/understanding)

**Hours this week:** 18-20

---

### WEEK 8: April 21-27 — FULL EVALUATION + ERROR ANALYSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Run ALL models on ALL benchmarks (3 random seeds each!)
- [ ] Compute mean ± std for every cell in ablation table
- [ ] Deep error analysis: 15-20 carefully analyzed examples
      - Where does structured reasoning help most?
      - Where does it hurt?
      - What types of problems benefit from adaptive depth?
- [ ] Qualitative examples: 5-6 side-by-side comparisons showing
      structured vs flat vs no reasoning on same problem

**THE ABLATION TABLE (core of the paper):**

| Model | HumanEval | MBPP | CRUXEval | Tokens/Problem |
|-------|-----------|------|----------|----------------|
| Qwen3-8B base | | | | — |
| + Plain SFT (A) | | | | — |
| + Flat CoT SFT (B) | | | | T |
| + Structured CoT SFT (C) | | | | T' |
| + Mixed SFT (D) | | | | T'' |
| + Rejection Sampling | | | | |
| + DPO-Standard | | | | |
| + DPO-Reasoning (ours) | | | | |
| + Adaptive Depth | | | | ↓↓ |

Each row = controlled experiment, one variable changed.
Must have 3 seeds minimum, report mean ± std.

**Hours this week:** 20+

---

### WEEK 9: April 28 - May 4 — ADDITIONAL EXPERIMENTS + WRITING START
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Any missing experiments / re-runs needed
- [ ] Significance tests (bootstrap or paired t-test)
- [ ] Start paper writing: Introduction + Related Work
- [ ] Create all figures: Pareto curve, ablation bar chart, examples
- [ ] Paper outline with all section headings

**Paper structure (8 pages):**
```
1. Introduction (1 page)
   - Code LLMs reason wastefully / flat thinking
   - We propose structured multi-stage reasoning + adaptive depth
   - Three contributions listed

2. Related Work (1 page)
   - Chain-of-thought for code (DeepSeek-R1, Qwen3 thinking)
   - Preference optimization (DPO, GRPO)
   - Test-time compute allocation
   - Small model distillation

3. Method (2 pages)
   3.1 Structured Multi-Stage Reasoning Format
   3.2 Training Pipeline (SFT → Rejection Sampling → DPO)
   3.3 Reasoning-Quality DPO
   3.4 Adaptive Depth Allocation

4. Experimental Setup (0.5 pages)
   - Model, data, hyperparameters, benchmarks, baselines

5. Results (2 pages)
   5.1 Main Results (ablation table)
   5.2 Structured vs Flat CoT Analysis
   5.3 Reasoning-Quality DPO vs Standard DPO
   5.4 Adaptive Depth Efficiency Analysis
   5.5 Error Analysis + Qualitative Examples

6. Discussion + Limitations (0.5 pages)

7. Conclusion (0.5 pages)

References
Appendix: full hyperparameters, more examples, dataset details
```

**Hours this week:** 25+

---

### WEEK 10: May 5-11 — WRITING (MAIN PUSH)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Complete first draft of Method section
- [ ] Complete first draft of Results section
- [ ] All tables and figures finalized
- [ ] Advisor review of results and framing

**Writing tips for EMNLP:**
- Lead with the RESULT, not the method
- Every claim must be backed by a number in a table
- Related work must position you clearly: "X did Y, but not Z. We do Z."
- Limitations section is MANDATORY (desk reject without it)
- Use ACL template (LaTeX, not Word — Word is desk reject at ARR)

**Hours this week:** 30+

---

### WEEK 11: May 12-18 — WRITING (POLISH + ADVISOR FEEDBACK)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Complete full draft
- [ ] Send to advisor for review
- [ ] Address advisor feedback
- [ ] Write abstract (LAST — after everything else is done)
- [ ] Write Limitations section
- [ ] Write Ethics statement
- [ ] Responsible NLP checklist (required by ARR)
- [ ] Proofread all tables and numbers

**Pre-submission checks:**
- [ ] All numbers in abstract match numbers in paper
- [ ] All claims have citations or experimental evidence
- [ ] No author names visible in PDF (anonymous submission)
- [ ] Page count: ≤ 8 pages (excluding references, appendix)
- [ ] LaTeX compiles cleanly with ACL template
- [ ] Figures readable at print size
- [ ] Supplementary materials prepared (code, data description)

**Hours this week:** 30+

---

### WEEK 12: May 19-25 — FINAL POLISH + SUBMIT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Deliverables:**
- [ ] Final proofreading pass
- [ ] Check all references (no broken citations)
- [ ] Submit to ARR May 2026 cycle by May 25 11:59 PM AoE
- [ ] Complete author registration form by May 27
- [ ] All co-authors registered as reviewers (mandatory!)

**SUBMIT DATE: May 25, 2026**

---

## POST-SUBMISSION TIMELINE

| Date | Action |
|------|--------|
| May 25 | Submit to ARR |
| May 27 | Author registration (ALL authors) |
| July 7-13 | Author response period |
| July 30 | Meta-review released |
| Aug 2 | Commit to EMNLP 2026 |
| Aug 20 | Notification |
| Sep 20 | Camera-ready |
| Oct 22-26 | Conference (Budapest) |

---

## WHAT'S LEFT FOR AFTER SUBMISSION

Everything you CAN'T finish in 12 weeks becomes either:
(a) Camera-ready additions (if accepted)
(b) Extended version / follow-up paper

**For camera-ready (1 extra page allowed):**
- GRPO experiments (if you get them running)
- Additional benchmarks (BigCodeBench, SWE-bench lite)
- More languages in evaluation

**For follow-up paper (NeurIPS 2027 workshop or ACL 2027):**
- GRPO with process-level rewards
- Latent reasoning module
- MCP agent integration
- Grammar-constrained decoding
- Activation steering
- Custom benchmarks as community resource
- 14B model validation (generalization across scales)

---

## RISK MITIGATION

**Risk: Structured CoT doesn't beat flat CoT**
Mitigation: This would actually be a NEGATIVE RESULT which is
explicitly welcome at EMNLP. "We found that structured reasoning
doesn't help for code, and here's why" is still publishable if
the experiment is clean. But based on existing reasoning literature,
structured > flat is very likely.

**Risk: DPO-Reasoning doesn't beat DPO-Standard**
Mitigation: Report it honestly. Even a null result with clean
methodology is publishable. But also: the difference may appear
only on HARDER problems. Make sure to break results by difficulty.

**Risk: Adaptive depth doesn't show clear pattern**
Mitigation: Even just reporting the token efficiency analysis
(Pareto curve) is a contribution. Show that there EXISTS a
tradeoff and characterize it.

**Risk: Not enough time to write well**
Mitigation: Start writing in Week 9, not Week 11. Bad writing is
the #1 reason good papers get rejected. Allocate 3 full weeks.

**Risk: Advisor doesn't approve topic**
Mitigation: Talk to advisor THIS WEEK. Frame it as:
"I want to publish a paper on structured reasoning for code LLMs
at EMNLP 2026. The deadline is May 25. Here's my plan."
Get buy-in before starting.

---

## MINIMUM VIABLE PAPER (IF THINGS GO WRONG)

If training takes longer than expected or results are messy,
you can still submit a SHORT PAPER (4 pages) with:

- Just Contribution 1: Structured vs Flat CoT comparison
- Clean ablation with 3 seeds
- Error analysis
- Token efficiency reporting

A well-executed short paper > a messy long paper. Always.

---

## THIS WEEK'S ACTION ITEMS

1. □ Talk to advisor about EMNLP 2026 target
2. □ Install MLX stack, verify Qwen3-8B runs
3. □ Set up Claude API for data generation
4. □ Design data format and generation prompts
5. □ Start generating first 1K examples
6. □ Create OpenReview account if you don't have one
7. □ Read 3-4 recent EMNLP papers on code reasoning for positioning
