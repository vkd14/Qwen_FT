import { useState } from "react";

const phases = [
  {
    id: "data",
    label: "01",
    title: "Data Generation",
    subtitle: "Distillation Dataset",
    weeks: "Weeks 4-6",
    color: "#E8453C",
    accent: "#FF6B63",
    steps: [
      {
        name: "Prompt Frontier Model",
        detail: "Claude / GPT-4 as teacher",
        icon: "🧠",
      },
      {
        name: "Generate 30K Examples",
        detail: "15K plain + 15K with CoT traces",
        icon: "📊",
      },
      {
        name: "Execute & Filter",
        detail: "Run code, keep only passing examples",
        icon: "✅",
      },
      {
        name: "Format as ChatML",
        detail: "<|im_start|>system/user/assistant<|im_end|>",
        icon: "📝",
      },
    ],
    dataBreakdown: {
      title: "Dataset Composition",
      items: [
        { label: "Code Generation", pct: 25 },
        { label: "Debugging & Fix", pct: 15 },
        { label: "Multi-step Problems", pct: 15 },
        { label: "Code Explanation", pct: 10 },
        { label: "Refactoring", pct: 10 },
        { label: "Architecture/Design", pct: 10 },
        { label: "Code Review", pct: 5 },
        { label: "Test Writing", pct: 5 },
        { label: "Multi-turn", pct: 5 },
      ],
    },
  },
  {
    id: "arch",
    label: "02",
    title: "Architecture Mods",
    subtitle: "CoT Token Structure",
    weeks: "Weeks 8-9",
    color: "#D97706",
    accent: "#F59E0B",
    steps: [
      {
        name: "Add Special Tokens",
        detail: "<think> </think> <plan> </plan> <verify> </verify>",
        icon: "🔤",
      },
      {
        name: "Resize Embeddings",
        detail: "model.resize_token_embeddings(len(tokenizer))",
        icon: "📐",
      },
      {
        name: "Design CoT Pipeline",
        detail: "Understand → Approach → Plan → Code → Verify",
        icon: "🔗",
      },
      {
        name: "Selective Reasoning",
        detail: "<direct> for easy, <think> for hard problems",
        icon: "⚡",
      },
    ],
    cotStructure: {
      stages: [
        {
          token: "<think>",
          name: "Reason",
          desc: "Parse problem, identify edge cases, choose approach",
          color: "#F59E0B",
        },
        {
          token: "<plan>",
          name: "Plan",
          desc: "Step-by-step implementation blueprint",
          color: "#D97706",
        },
        {
          token: "CODE",
          name: "Implement",
          desc: "Write the actual solution",
          color: "#B45309",
        },
        {
          token: "<verify>",
          name: "Verify",
          desc: "Test with inputs, check edge cases, find bugs",
          color: "#92400E",
        },
      ],
    },
  },
  {
    id: "sft",
    label: "03",
    title: "Supervised Fine-Tune",
    subtitle: "LoRA Training on M1 Max",
    weeks: "Weeks 7-10",
    color: "#059669",
    accent: "#34D399",
    steps: [
      {
        name: "Baseline SFT",
        detail: "Train on plain data (no CoT), 15K examples",
        icon: "1️⃣",
      },
      {
        name: "CoT-Only SFT",
        detail: "Train on CoT data only, same base model",
        icon: "2️⃣",
      },
      {
        name: "Mixed SFT",
        detail: "40% plain + 60% CoT data combined",
        icon: "3️⃣",
      },
      {
        name: "Evaluate All Three",
        detail: "HumanEval, MBPP, custom benchmark",
        icon: "📈",
      },
    ],
    params: {
      title: "SFT Parameters",
      items: [
        { key: "lora_rank", value: "16", note: "capacity of adapter" },
        { key: "lora_alpha", value: "32", note: "2× rank scaling" },
        { key: "learning_rate", value: "2e-5", note: "standard for SFT" },
        { key: "batch_size", value: "2", note: "M1 Max limit" },
        { key: "grad_accum", value: "8", note: "effective batch = 16" },
        { key: "epochs", value: "3", note: "watch val loss" },
        { key: "max_seq_len", value: "4096", note: "start here" },
        { key: "scheduler", value: "cosine", note: "with 3% warmup" },
      ],
    },
  },
  {
    id: "reject",
    label: "04",
    title: "Rejection Sampling",
    subtitle: "Best-of-N Filtering",
    weeks: "Weeks 11-12",
    color: "#7C3AED",
    accent: "#A78BFA",
    steps: [
      {
        name: "Take 5K Problems",
        detail: "Problems only, no solutions",
        icon: "📋",
      },
      {
        name: "Generate N=8 Solutions",
        detail: "Per problem from your best SFT model",
        icon: "🔄",
      },
      {
        name: "Execute All Solutions",
        detail: "Against test cases in sandbox",
        icon: "🧪",
      },
      {
        name: "Keep Top 1-2",
        detail: "Score by correctness + quality + efficiency",
        icon: "🏆",
      },
      {
        name: "Retrain on Winners",
        detail: "Lower LR (5e-6), 2 epochs",
        icon: "🎯",
      },
    ],
    params: {
      title: "Rejection Sampling Params",
      items: [
        { key: "learning_rate", value: "5e-6", note: "4× lower than SFT" },
        { key: "lora_rank", value: "32", note: "more capacity for refinement" },
        { key: "epochs", value: "2", note: "less data, fewer passes" },
      ],
    },
  },
  {
    id: "dpo",
    label: "05",
    title: "DPO Alignment",
    subtitle: "Preference Optimization",
    weeks: "Weeks 13-14",
    color: "#2563EB",
    accent: "#60A5FA",
    steps: [
      {
        name: "Create Preference Pairs",
        detail: "Chosen = passed tests, Rejected = failed tests",
        icon: "⚖️",
      },
      {
        name: "Target CoT Quality",
        detail: "Penalize lucky guesses with bad reasoning",
        icon: "🧠",
      },
      {
        name: "DPO Training",
        detail: "beta=0.1, very low LR (5e-7), 1 epoch",
        icon: "🔧",
      },
      {
        name: "Final Evaluation",
        detail: "Full benchmark suite + qualitative review",
        icon: "🏁",
      },
    ],
    params: {
      title: "DPO Parameters",
      items: [
        { key: "beta", value: "0.1", note: "KL penalty coefficient" },
        { key: "learning_rate", value: "5e-7", note: "very gentle updates" },
        { key: "epochs", value: "1", note: "usually sufficient" },
        { key: "batch_size_eff", value: "8", note: "smaller than SFT" },
        { key: "scheduler", value: "linear", note: "not cosine" },
      ],
    },
  },
  {
    id: "eval",
    label: "06",
    title: "Evaluate & Ship",
    subtitle: "Ablation + Publish",
    weeks: "Weeks 15-24",
    color: "#DB2777",
    accent: "#F472B6",
    steps: [
      {
        name: "Ablation Table",
        detail: "Show each component's contribution",
        icon: "📊",
      },
      {
        name: "Quantize Model",
        detail: "4-bit GGUF + MLX format + fp16",
        icon: "🗜️",
      },
      {
        name: "Push to HuggingFace",
        detail: "Model card, weights, training code",
        icon: "🤗",
      },
      {
        name: "Write Paper",
        detail: "Target EMNLP or ACL ARR submission",
        icon: "📄",
      },
    ],
  },
];

const baseModelInfo = {
  name: "Qwen3.5-9B",
  specs: [
    { label: "Parameters", value: "9B" },
    { label: "Layers", value: "32" },
    { label: "Hidden Dim", value: "4096" },
    { label: "Attention", value: "GDN Hybrid (3:1)" },
    { label: "FFN Dim", value: "12,288" },
    { label: "Context", value: "262K" },
    { label: "Multimodal", value: "Text+Img+Vid" },
    { label: "MLP", value: "SwiGLU" },
  ],
};

const trainingPipeline = [
  { stage: "Base Model", arrow: true, color: "#6B7280" },
  { stage: "SFT (Plain)", arrow: true, color: "#059669" },
  { stage: "+ CoT Structure", arrow: true, color: "#D97706" },
  { stage: "Rejection Sample", arrow: true, color: "#7C3AED" },
  { stage: "DPO Align", arrow: true, color: "#2563EB" },
  { stage: "Final Model", arrow: false, color: "#DB2777" },
];

const lrProgression = [
  { stage: "SFT", value: "2e-5", bar: 100 },
  { stage: "Rejection", value: "5e-6", bar: 25 },
  { stage: "DPO", value: "5e-7", bar: 2.5 },
];

export default function LLMTrainingDashboard() {
  const [activePhase, setActivePhase] = useState("data");
  const active = phases.find((p) => p.id === activePhase);

  return (
    <div
      style={{
        fontFamily:
          "'JetBrains Mono', 'SF Mono', 'Fira Code', 'Cascadia Code', monospace",
        background: "#0A0A0F",
        color: "#E4E4E7",
        minHeight: "100vh",
        padding: "24px",
        boxSizing: "border-box",
      }}
    >
      {/* Header */}
      <div style={{ marginBottom: 32 }}>
        <div
          style={{
            fontSize: 10,
            letterSpacing: 4,
            color: "#71717A",
            textTransform: "uppercase",
            marginBottom: 6,
          }}
        >
          LLM Fine-Tuning Pipeline
        </div>
        <h1
          style={{
            fontSize: 28,
            fontWeight: 700,
            margin: 0,
            background: "linear-gradient(135deg, #E8453C, #F59E0B, #34D399, #60A5FA, #F472B6)",
            WebkitBackgroundClip: "text",
            WebkitTextFillColor: "transparent",
            lineHeight: 1.2,
          }}
        >
          Distillation → CoT Architecture → SFT → RLHF → Ship
        </h1>
        <div style={{ fontSize: 12, color: "#71717A", marginTop: 6 }}>
          Base: Qwen3.5-9B • Hardware: M1 Max 64GB • Framework:
          MLX + PyTorch
        </div>
      </div>

      {/* Training Pipeline Flow */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 0,
          marginBottom: 28,
          padding: "14px 16px",
          background: "#111118",
          borderRadius: 10,
          border: "1px solid #1E1E2A",
          overflowX: "auto",
          flexWrap: "wrap",
          justifyContent: "center",
        }}
      >
        {trainingPipeline.map((item, i) => (
          <div
            key={i}
            style={{ display: "flex", alignItems: "center", gap: 0 }}
          >
            <div
              style={{
                padding: "6px 14px",
                borderRadius: 6,
                background: item.color + "18",
                border: `1px solid ${item.color}55`,
                fontSize: 11,
                fontWeight: 600,
                color: item.color,
                whiteSpace: "nowrap",
              }}
            >
              {item.stage}
            </div>
            {item.arrow && (
              <div
                style={{
                  padding: "0 6px",
                  color: "#3F3F50",
                  fontSize: 16,
                  fontWeight: 700,
                }}
              >
                →
              </div>
            )}
          </div>
        ))}
      </div>

      {/* Base Model Card */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: 16,
          marginBottom: 28,
        }}
      >
        <div
          style={{
            background: "#111118",
            borderRadius: 10,
            border: "1px solid #1E1E2A",
            padding: 16,
          }}
        >
          <div
            style={{
              fontSize: 10,
              letterSpacing: 3,
              color: "#71717A",
              textTransform: "uppercase",
              marginBottom: 10,
            }}
          >
            Base Model Architecture
          </div>
          <div
            style={{
              fontSize: 15,
              fontWeight: 700,
              color: "#FAFAFA",
              marginBottom: 12,
            }}
          >
            {baseModelInfo.name}
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 6,
            }}
          >
            {baseModelInfo.specs.map((s, i) => (
              <div
                key={i}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  padding: "4px 8px",
                  background: "#0A0A0F",
                  borderRadius: 4,
                  fontSize: 11,
                }}
              >
                <span style={{ color: "#71717A" }}>{s.label}</span>
                <span style={{ color: "#FAFAFA", fontWeight: 600 }}>
                  {s.value}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* LR Progression */}
        <div
          style={{
            background: "#111118",
            borderRadius: 10,
            border: "1px solid #1E1E2A",
            padding: 16,
          }}
        >
          <div
            style={{
              fontSize: 10,
              letterSpacing: 3,
              color: "#71717A",
              textTransform: "uppercase",
              marginBottom: 10,
            }}
          >
            Learning Rate Progression
          </div>
          <div
            style={{
              fontSize: 11,
              color: "#A1A1AA",
              marginBottom: 14,
            }}
          >
            Each stage uses progressively gentler updates
          </div>
          {lrProgression.map((lr, i) => (
            <div key={i} style={{ marginBottom: 10 }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  marginBottom: 4,
                  fontSize: 11,
                }}
              >
                <span style={{ color: "#A1A1AA" }}>{lr.stage}</span>
                <span style={{ color: "#FAFAFA", fontWeight: 700 }}>
                  {lr.value}
                </span>
              </div>
              <div
                style={{
                  height: 6,
                  background: "#1E1E2A",
                  borderRadius: 3,
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    width: `${lr.bar}%`,
                    height: "100%",
                    background:
                      i === 0
                        ? "#34D399"
                        : i === 1
                          ? "#A78BFA"
                          : "#60A5FA",
                    borderRadius: 3,
                    transition: "width 0.5s ease",
                  }}
                />
              </div>
            </div>
          ))}
          <div
            style={{
              marginTop: 14,
              padding: "8px 10px",
              background: "#0A0A0F",
              borderRadius: 6,
              fontSize: 10,
              color: "#71717A",
              lineHeight: 1.5,
            }}
          >
            Why? Each stage refines the model further. Aggressive LR early = learn
            from data. Gentle LR later = polish without breaking what's learned.
          </div>
        </div>
      </div>

      {/* Phase Navigator */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(6, 1fr)",
          gap: 6,
          marginBottom: 20,
        }}
      >
        {phases.map((phase) => (
          <button
            key={phase.id}
            onClick={() => setActivePhase(phase.id)}
            style={{
              background:
                activePhase === phase.id ? phase.color + "22" : "#111118",
              border: `1px solid ${activePhase === phase.id ? phase.color : "#1E1E2A"}`,
              borderRadius: 8,
              padding: "10px 8px",
              cursor: "pointer",
              transition: "all 0.2s ease",
              textAlign: "center",
            }}
          >
            <div
              style={{
                fontSize: 18,
                fontWeight: 800,
                color:
                  activePhase === phase.id ? phase.color : "#3F3F50",
                marginBottom: 2,
              }}
            >
              {phase.label}
            </div>
            <div
              style={{
                fontSize: 10,
                fontWeight: 600,
                color:
                  activePhase === phase.id ? "#E4E4E7" : "#71717A",
                lineHeight: 1.3,
              }}
            >
              {phase.title}
            </div>
            <div style={{ fontSize: 9, color: "#52525B", marginTop: 2 }}>
              {phase.weeks}
            </div>
          </button>
        ))}
      </div>

      {/* Active Phase Detail */}
      {active && (
        <div
          style={{
            background: "#111118",
            borderRadius: 12,
            border: `1px solid ${active.color}44`,
            padding: 20,
            marginBottom: 24,
          }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "baseline",
              gap: 12,
              marginBottom: 16,
            }}
          >
            <span
              style={{ fontSize: 32, fontWeight: 800, color: active.color }}
            >
              {active.label}
            </span>
            <div>
              <div
                style={{
                  fontSize: 18,
                  fontWeight: 700,
                  color: "#FAFAFA",
                }}
              >
                {active.title}
              </div>
              <div style={{ fontSize: 12, color: "#71717A" }}>
                {active.subtitle} • {active.weeks}
              </div>
            </div>
          </div>

          {/* Steps */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns:
                active.steps.length <= 4 ? "repeat(4, 1fr)" : "repeat(5, 1fr)",
              gap: 8,
              marginBottom: 20,
            }}
          >
            {active.steps.map((step, i) => (
              <div
                key={i}
                style={{
                  background: "#0A0A0F",
                  borderRadius: 8,
                  padding: 12,
                  borderLeft: `3px solid ${active.color}`,
                  position: "relative",
                }}
              >
                <div style={{ fontSize: 18, marginBottom: 6 }}>
                  {step.icon}
                </div>
                <div
                  style={{
                    fontSize: 11,
                    fontWeight: 700,
                    color: "#FAFAFA",
                    marginBottom: 4,
                    lineHeight: 1.3,
                  }}
                >
                  {step.name}
                </div>
                <div
                  style={{
                    fontSize: 10,
                    color: "#71717A",
                    lineHeight: 1.4,
                    wordBreak: "break-word",
                  }}
                >
                  {step.detail}
                </div>
              </div>
            ))}
          </div>

          {/* Phase-specific content */}
          <div style={{ display: "grid", gridTemplateColumns: active.dataBreakdown || active.cotStructure ? "1fr 1fr" : "1fr", gap: 16 }}>
            {/* Dataset breakdown */}
            {active.dataBreakdown && (
              <div
                style={{
                  background: "#0A0A0F",
                  borderRadius: 8,
                  padding: 14,
                }}
              >
                <div
                  style={{
                    fontSize: 10,
                    letterSpacing: 2,
                    color: "#71717A",
                    textTransform: "uppercase",
                    marginBottom: 10,
                  }}
                >
                  {active.dataBreakdown.title}
                </div>
                {active.dataBreakdown.items.map((item, i) => (
                  <div
                    key={i}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 8,
                      marginBottom: 5,
                    }}
                  >
                    <div
                      style={{
                        width: 28,
                        fontSize: 10,
                        color: "#A1A1AA",
                        textAlign: "right",
                        flexShrink: 0,
                      }}
                    >
                      {item.pct}%
                    </div>
                    <div
                      style={{
                        flex: 1,
                        height: 10,
                        background: "#1E1E2A",
                        borderRadius: 3,
                        overflow: "hidden",
                      }}
                    >
                      <div
                        style={{
                          width: `${item.pct * 4}%`,
                          height: "100%",
                          background: active.color,
                          borderRadius: 3,
                          opacity: 1 - i * 0.07,
                        }}
                      />
                    </div>
                    <div
                      style={{
                        fontSize: 10,
                        color: "#A1A1AA",
                        minWidth: 100,
                      }}
                    >
                      {item.label}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* CoT Structure */}
            {active.cotStructure && (
              <div
                style={{
                  background: "#0A0A0F",
                  borderRadius: 8,
                  padding: 14,
                }}
              >
                <div
                  style={{
                    fontSize: 10,
                    letterSpacing: 2,
                    color: "#71717A",
                    textTransform: "uppercase",
                    marginBottom: 10,
                  }}
                >
                  Structured CoT Pipeline (YOUR USP)
                </div>
                {active.cotStructure.stages.map((stage, i) => (
                  <div key={i} style={{ display: "flex", gap: 10, marginBottom: 8 }}>
                    <div
                      style={{
                        width: 60,
                        padding: "4px 0",
                        textAlign: "center",
                        background: stage.color + "22",
                        border: `1px solid ${stage.color}`,
                        borderRadius: 4,
                        fontSize: 9,
                        fontWeight: 700,
                        color: stage.color,
                        flexShrink: 0,
                      }}
                    >
                      {stage.token}
                    </div>
                    <div>
                      <div
                        style={{
                          fontSize: 11,
                          fontWeight: 700,
                          color: "#FAFAFA",
                        }}
                      >
                        {stage.name}
                      </div>
                      <div style={{ fontSize: 10, color: "#71717A" }}>
                        {stage.desc}
                      </div>
                    </div>
                    {i < active.cotStructure.stages.length - 1 && (
                      <div style={{ position: "absolute", left: 44 }}>↓</div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Params table */}
            {active.params && (
              <div
                style={{
                  background: "#0A0A0F",
                  borderRadius: 8,
                  padding: 14,
                  gridColumn: active.dataBreakdown || active.cotStructure ? "auto" : "1 / -1",
                }}
              >
                <div
                  style={{
                    fontSize: 10,
                    letterSpacing: 2,
                    color: "#71717A",
                    textTransform: "uppercase",
                    marginBottom: 10,
                  }}
                >
                  {active.params.title}
                </div>
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "1fr",
                    gap: 4,
                  }}
                >
                  {active.params.items.map((param, i) => (
                    <div
                      key={i}
                      style={{
                        display: "grid",
                        gridTemplateColumns: "90px 60px 1fr",
                        gap: 8,
                        padding: "5px 8px",
                        background: i % 2 === 0 ? "#111118" : "transparent",
                        borderRadius: 4,
                        fontSize: 11,
                        alignItems: "center",
                      }}
                    >
                      <span style={{ color: active.accent, fontWeight: 600 }}>
                        {param.key}
                      </span>
                      <span style={{ color: "#FAFAFA", fontWeight: 700 }}>
                        {param.value}
                      </span>
                      <span style={{ color: "#52525B", fontSize: 10 }}>
                        {param.note}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Ablation Table Preview */}
      <div
        style={{
          background: "#111118",
          borderRadius: 12,
          border: "1px solid #1E1E2A",
          padding: 20,
          marginBottom: 24,
        }}
      >
        <div
          style={{
            fontSize: 10,
            letterSpacing: 3,
            color: "#71717A",
            textTransform: "uppercase",
            marginBottom: 14,
          }}
        >
          Target Ablation Table — What You're Building Toward
        </div>
        <div style={{ overflowX: "auto" }}>
          <table
            style={{
              width: "100%",
              borderCollapse: "collapse",
              fontSize: 11,
            }}
          >
            <thead>
              <tr>
                {[
                  "Model Variant",
                  "HumanEval",
                  "MBPP",
                  "Custom",
                  "Δ from Base",
                ].map((h, i) => (
                  <th
                    key={i}
                    style={{
                      textAlign: i === 0 ? "left" : "center",
                      padding: "8px 10px",
                      color: "#71717A",
                      borderBottom: "1px solid #1E1E2A",
                      fontWeight: 600,
                      fontSize: 10,
                      letterSpacing: 1,
                      textTransform: "uppercase",
                    }}
                  >
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[
                {
                  name: "Base (no fine-tune)",
                  he: "—",
                  mb: "—",
                  cu: "—",
                  delta: "baseline",
                  color: "#6B7280",
                },
                {
                  name: "Plain SFT only",
                  he: "?%",
                  mb: "?%",
                  cu: "?%",
                  delta: "+?%",
                  color: "#059669",
                },
                {
                  name: "+ CoT structure",
                  he: "?%",
                  mb: "?%",
                  cu: "?%",
                  delta: "+?%",
                  color: "#D97706",
                },
                {
                  name: "+ Rejection sampling",
                  he: "?%",
                  mb: "?%",
                  cu: "?%",
                  delta: "+?%",
                  color: "#7C3AED",
                },
                {
                  name: "+ DPO alignment",
                  he: "?%",
                  mb: "?%",
                  cu: "?%",
                  delta: "+?%",
                  color: "#2563EB",
                },
                {
                  name: "+ Selective reasoning",
                  he: "?%",
                  mb: "?%",
                  cu: "?%",
                  delta: "+?%",
                  color: "#DB2777",
                },
              ].map((row, i) => (
                <tr key={i}>
                  <td
                    style={{
                      padding: "8px 10px",
                      borderBottom: "1px solid #1E1E2A",
                      fontWeight: 600,
                      color: row.color,
                    }}
                  >
                    <span
                      style={{
                        display: "inline-block",
                        width: 8,
                        height: 8,
                        borderRadius: "50%",
                        background: row.color,
                        marginRight: 8,
                      }}
                    />
                    {row.name}
                  </td>
                  {[row.he, row.mb, row.cu, row.delta].map((val, j) => (
                    <td
                      key={j}
                      style={{
                        padding: "8px 10px",
                        borderBottom: "1px solid #1E1E2A",
                        textAlign: "center",
                        color:
                          val === "baseline"
                            ? "#52525B"
                            : j === 3
                              ? "#34D399"
                              : "#A1A1AA",
                        fontWeight: j === 3 ? 700 : 400,
                      }}
                    >
                      {val}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div
          style={{
            marginTop: 12,
            fontSize: 10,
            color: "#52525B",
            textAlign: "center",
            fontStyle: "italic",
          }}
        >
          Fill these numbers as you complete each phase — this table is the
          centerpiece of your paper & portfolio
        </div>
      </div>

      {/* Troubleshooting Quick Reference */}
      <div
        style={{
          background: "#111118",
          borderRadius: 12,
          border: "1px solid #1E1E2A",
          padding: 20,
        }}
      >
        <div
          style={{
            fontSize: 10,
            letterSpacing: 3,
            color: "#71717A",
            textTransform: "uppercase",
            marginBottom: 14,
          }}
        >
          Troubleshooting — When Things Go Wrong
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 8,
          }}
        >
          {[
            {
              problem: "Loss not decreasing",
              fix: "↑ learning rate, ↑ LoRA rank",
              emoji: "📉",
            },
            {
              problem: "Loss oscillating wildly",
              fix: "↓ learning rate, ↑ warmup, ↑ batch size",
              emoji: "📊",
            },
            {
              problem: "Overfitting (val loss rising)",
              fix: "↓ epochs, ↑ dropout, ↓ LoRA rank",
              emoji: "🔥",
            },
            {
              problem: "Catastrophic forgetting",
              fix: "↓ learning rate, ↓ LoRA layers, ↓ alpha",
              emoji: "🧠",
            },
            {
              problem: "Good output, bad reasoning",
              fix: "More CoT DPO pairs, ↑ CoT data %",
              emoji: "🤔",
            },
            {
              problem: "Training too slow",
              fix: "↓ max_seq_length, use 4-bit quantized base",
              emoji: "🐢",
            },
          ].map((item, i) => (
            <div
              key={i}
              style={{
                display: "flex",
                gap: 10,
                padding: "10px 12px",
                background: "#0A0A0F",
                borderRadius: 6,
                alignItems: "flex-start",
              }}
            >
              <div style={{ fontSize: 18, flexShrink: 0 }}>{item.emoji}</div>
              <div>
                <div
                  style={{
                    fontSize: 11,
                    fontWeight: 700,
                    color: "#E8453C",
                    marginBottom: 2,
                  }}
                >
                  {item.problem}
                </div>
                <div style={{ fontSize: 10, color: "#A1A1AA" }}>
                  {item.fix}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
