// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Blend-in scroll walkthrough of the Intervention Efficacy Protocol (Section 3 & Appendix D.3).
import { useState } from "react";
import { COST_WEIGHT_SENSITIVITY } from "../content";
import { ArrowLink, ScrollReveal, Section } from "./ui";

/** SVG diagram: freezing the baseline stack and attaching exactly one intervention Δ. */
function InterventionSvg() {
  return (
    <svg viewBox="0 0 540 194" className="h-auto w-full border border-rule bg-white" role="img" aria-label="Single intervention diagram">
      <defs>
        <pattern id="proto-grid" width="16" height="16" patternUnits="userSpaceOnUse">
          <path d="M 16 0 L 0 0 0 16" fill="none" stroke="#f1f5f9" strokeWidth="1" />
        </pattern>
      </defs>
      <rect width="540" height="194" fill="url(#proto-grid)" />
      <rect x="18" y="20" width="220" height="154" fill="#f8fafc" stroke="#cbd5e1" strokeWidth="1.2" />
      <rect x="18" y="20" width="220" height="24" fill="#0b1120" />
      <text x="30" y="36" fontSize="10" fontWeight="700" fill="#ffffff" fontFamily="monospace">
        FROZEN CONTROL STACK
      </text>
      {[
        ["Model", "Qwen3.8 / Kimi / OSS-120B"],
        ["Harness", "Claude Code (pinned)"],
        ["Hardware", "MI300A · OCI Container"],
        ["Kernels K", "Fixed quota per level"],
        ["Limits", "50M total / 12M out tok"],
      ].map(([k, v], i) => (
        <g key={k} transform={`translate(28, ${62 + i * 22})`}>
          <rect x="0" y="-12" width="200" height="18" fill="#ffffff" stroke="#e2e8f0" />
          <text x="6" y="1" fontSize="9.2" fontWeight="700" fill="#0a0e17" fontFamily="monospace">
            {k}
          </text>
          <text x="68" y="1" fontSize="8.8" fill="#475569" fontFamily="monospace">
            {v}
          </text>
        </g>
      ))}
      <line x1="238" y1="97" x2="256" y2="97" stroke="#0f4c81" strokeWidth="1.8" />
      <polygon points="270,79 286,109 254,109" fill="#0f4c81" />
      <text x="270" y="105" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#ffffff" fontFamily="monospace">
        Δ
      </text>
      <line x1="284" y1="97" x2="302" y2="97" stroke="#0f4c81" strokeWidth="1.8" />
      <rect x="302" y="20" width="220" height="154" fill="#f0f7ff" stroke="#0f4c81" strokeWidth="1.5" strokeDasharray="5 3" />
      <rect x="302" y="20" width="220" height="24" fill="#0f4c81" />
      <text x="314" y="36" fontSize="10" fontWeight="700" fill="#ffffff" fontFamily="monospace">
        ONE INTERVENTION (Δ)
      </text>
      {[
        ["+ Skill", "Language / Perf / Terse"],
        ["+ IR", "Canonical Parallel Form"],
        ["± Loop", "/score timing feedback"],
        ["⇄ Pose", "Bare kernel vs. Git repo"],
        ["⇄ Agent", "OpenHands / mini-SWE"],
      ].map(([k, v], i) => (
        <g key={k} transform={`translate(312, ${62 + i * 22})`}>
          <rect x="0" y="-12" width="200" height="18" fill="#ffffff" stroke="#bfdbfe" />
          <text x="6" y="1" fontSize="9.2" fontWeight="700" fill="#0f4c81" fontFamily="monospace">
            {k}
          </text>
          <text x="64" y="1" fontSize="8.8" fill="#1e293b" fontFamily="monospace">
            {v}
          </text>
        </g>
      ))}
    </svg>
  );
}

/** SVG diagram: paired A (control) vs B (+Δ treated) execution routed into the sealed external judge. */
function PairedABSvg() {
  return (
    <svg viewBox="0 0 540 208" className="h-auto w-full border border-rule bg-white" role="img" aria-label="Paired A/B protocol diagram">
      <rect x="16" y="62" width="96" height="84" fill="#0b1120" />
      <text x="64" y="92" textAnchor="middle" fontSize="11" fontWeight="700" fill="#ffffff" fontFamily="monospace">
        Kernels K
      </text>
      <text x="64" y="110" textAnchor="middle" fontSize="8.8" fill="#94a3b8" fontFamily="monospace">
        Identical set
      </text>
      <text x="64" y="124" textAnchor="middle" fontSize="8.8" fill="#94a3b8" fontFamily="monospace">
        1 ep / kernel
      </text>
      <path d="M 112 86 L 152 52" stroke="#64748b" strokeWidth="1.6" fill="none" />
      <path d="M 112 122 L 152 156" stroke="#0f4c81" strokeWidth="1.8" fill="none" />
      <rect x="152" y="18" width="168" height="68" fill="#f8fafc" stroke="#64748b" strokeWidth="1.4" />
      <rect x="152" y="18" width="32" height="68" fill="#475569" />
      <text x="168" y="57" textAnchor="middle" fontSize="15" fontWeight="700" fill="#ffffff" fontFamily="monospace">
        A
      </text>
      <text x="194" y="39" fontSize="10" fontWeight="700" fill="#0a0e17" fontFamily="monospace">
        CONTROL (Before)
      </text>
      <text x="194" y="56" fontSize="8.8" fill="#475569" fontFamily="monospace">
        Unchanged setup
      </text>
      <text x="194" y="72" fontSize="8.5" fill="#64748b" fontFamily="monospace">
        50M tot / 12M out
      </text>
      <rect x="152" y="122" width="168" height="68" fill="#f0f7ff" stroke="#0f4c81" strokeWidth="1.6" />
      <rect x="152" y="122" width="32" height="68" fill="#0f4c81" />
      <text x="168" y="161" textAnchor="middle" fontSize="15" fontWeight="700" fill="#ffffff" fontFamily="monospace">
        B
      </text>
      <text x="194" y="143" fontSize="10" fontWeight="700" fill="#0f4c81" fontFamily="monospace">
        TREATED (+ Δ After)
      </text>
      <text x="194" y="160" fontSize="8.8" fill="#1e3a5f" fontFamily="monospace">
        Only Δ changed
      </text>
      <text x="194" y="176" fontSize="8.5" fill="#0f4c81" fontFamily="monospace">
        Matched limits
      </text>
      <path d="M 320 52 L 360 90" stroke="#64748b" strokeWidth="1.6" fill="none" />
      <path d="M 320 156 L 360 118" stroke="#0f4c81" strokeWidth="1.8" fill="none" />
      <rect x="360" y="20" width="164" height="168" fill="#0b1120" />
      <text x="442" y="42" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#38bdf8" fontFamily="monospace">
        EXTERNAL JUDGE
      </text>
      <line x1="374" y1="50" x2="510" y2="50" stroke="#1e293b" />
      <text x="374" y="69" fontSize="8.8" fill="#e2e8f0" fontFamily="monospace">
        • /score: secret seed 1
      </text>
      <text x="374" y="87" fontSize="8.8" fill="#e2e8f0" fontFamily="monospace">
        • /submit: secret seed 2
      </text>
      <text x="374" y="105" fontSize="8.8" fill="#e2e8f0" fontFamily="monospace">
        • Mann-Whitney U (p&lt;0.1)
      </text>
      <text x="374" y="123" fontSize="8.8" fill="#e2e8f0" fontFamily="monospace">
        • Roofline + dlopen audit
      </text>
      <rect x="374" y="140" width="136" height="32" fill="#162136" stroke="#38bdf8" strokeWidth="0.9" />
      <text x="442" y="160" textAnchor="middle" fontSize="9.8" fontWeight="700" fill="#ffffff" fontFamily="monospace">
        Paired (ρ_R, ρ_S, ρ_C)
      </text>
    </svg>
  );
}

/** SVG triad visualizing the 3 comparison axes and TOST equivalence zone. */
function ThreeAxesSvg() {
  return (
    <svg viewBox="0 0 280 210" className="h-auto w-full border border-rule bg-white" role="img" aria-label="Three comparison axes diagram">
      <polygon points="140,42 222,162 58,162" fill="#f1f5f9" stroke="#cbd5e1" strokeDasharray="3 2" />
      <circle cx="140" cy="122" r="3" fill="#0a0e17" />
      <line x1="140" y1="122" x2="140" y2="24" stroke="#0f4c81" strokeWidth="2" />
      <line x1="140" y1="122" x2="236" y2="174" stroke="#0d7368" strokeWidth="2" />
      <line x1="140" y1="122" x2="44" y2="174" stroke="#b45309" strokeWidth="2" />
      <circle cx="140" cy="24" r="5" fill="#0f4c81" />
      <circle cx="236" cy="174" r="5" fill="#0d7368" />
      <circle cx="44" cy="174" r="5" fill="#b45309" />
      <text x="140" y="15" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0f4c81" fontFamily="monospace">
        ρ_R · Solve Rate
      </text>
      <text x="234" y="194" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0d7368" fontFamily="monospace">
        ρ_S · Speedup
      </text>
      <text x="46" y="194" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#b45309" fontFamily="monospace">
        ρ_C · Token Cost
      </text>
      <text x="140" y="148" textAnchor="middle" fontSize="8.5" fill="#64748b" fontFamily="monospace">
        TOST ±1.2× / ±10 pts
      </text>
    </svg>
  );
}

/** Interactive SVG reconstruction of Figure 6: Cost ratio ρ_C across effective, billed, and total cards. */
function CostWeightSensitivityChart() {
  const [hovered, setHovered] = useState<string | null>(null);
  const W = 540;
  const H = 224;
  const pad = { top: 22, right: 24, bottom: 44, left: 54 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const yMin = Math.log2(0.45);
  const yMax = Math.log2(4.4);
  const yPos = (v: number) => pad.top + ((yMax - Math.log2(v)) / (yMax - yMin)) * plotH;
  const ticks = [0.5, 1, 2, 4];
  const cols = [
    { key: "effective" as const, label: "(1, 0, 1)", sub: "effective" },
    { key: "billed" as const, label: "(1, 0.1, 1)", sub: "billed (default)" },
    { key: "total" as const, label: "(1, 1, 1)", sub: "total" },
  ];
  const colX = (idx: number) => pad.left + (idx + 0.5) * (plotW / cols.length);
  const offsets = [-24, 0, 24];

  return (
    <div className="border border-rule bg-white p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2">
        <div className="font-mono-num text-[11px] font-bold tracking-wider text-slate-800 uppercase">
          Figure 6 · Cost Ratio ρ_C by Weight Vector (&gt;1× = Cheaper)
        </div>
        <div className="flex flex-wrap gap-3 text-[11px]">
          {COST_WEIGHT_SENSITIVITY.map((s) => (
            <span
              key={s.id}
              onMouseEnter={() => setHovered(s.id)}
              onMouseLeave={() => setHovered(null)}
              className="inline-flex cursor-pointer items-center gap-1.5 font-mono-num text-slate-700"
            >
              <span className="h-2.5 w-2.5" style={{ backgroundColor: s.color }} />
              {s.model}: {s.label}
            </span>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label="Cost ratio sensitivity chart">
        {ticks.map((t) => {
          const y = yPos(t);
          return (
            <g key={t}>
              <line
                x1={pad.left}
                x2={W - pad.right}
                y1={y}
                y2={y}
                stroke={t === 1 ? "#0a0e17" : "#e2e8f0"}
                strokeDasharray={t === 1 ? "4 3" : undefined}
                strokeWidth={t === 1 ? 1.2 : 1}
              />
              <text x={pad.left - 8} y={y + 3.5} textAnchor="end" fontSize="10" fill="#475569" fontFamily="monospace">
                {t === 0.5 ? "0.5×" : `${t}×`}
              </text>
            </g>
          );
        })}
        {cols.map((c, ci) => {
          const cx = colX(ci);
          return (
            <g key={c.key}>
              <text x={cx} y={H - 20} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0a0e17" fontFamily="monospace">
                {c.label}
              </text>
              <text x={cx} y={H - 7} textAnchor="middle" fontSize="9" fill="#64748b" fontFamily="monospace">
                {c.sub}
              </text>
              {COST_WEIGHT_SENSITIVITY.map((series, si) => {
                const pt = series[c.key];
                const x = cx + offsets[si];
                const dimmed = hovered !== null && hovered !== series.id;
                return (
                  <g
                    key={series.id}
                    opacity={dimmed ? 0.25 : 1}
                    onMouseEnter={() => setHovered(series.id)}
                    onMouseLeave={() => setHovered(null)}
                    className="cursor-pointer transition-opacity"
                  >
                    <line x1={x} x2={x} y1={yPos(pt.low)} y2={yPos(pt.high)} stroke={series.color} strokeWidth="2" />
                    <circle cx={x} cy={yPos(pt.ratio)} r="4.5" fill={series.color} stroke="#ffffff" strokeWidth="1.2" />
                    <text
                      x={x}
                      y={yPos(pt.high) - 5}
                      textAnchor="middle"
                      fontSize="8.8"
                      fontWeight="600"
                      fill={series.color}
                      fontFamily="monospace"
                    >
                      {pt.ratio.toFixed(2)}×
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
      <p className="mt-2 border-t border-slate-100 pt-2 text-xs text-slate-600">
        Weighting alone moves OpenHands vs. Claude Code (Qwen3.8-27B) from{" "}
        <span className="font-mono-num font-semibold">0.96×</span> (not significant) under{" "}
        <code className="font-mono-num">effective</code> to{" "}
        <span className="font-mono-num font-semibold">2.34× cheaper</span> under{" "}
        <code className="font-mono-num">total</code>, a <span className="font-mono-num font-semibold">2.4×</span> swing
        driven by multi-turn cached prefix replays.
      </p>
    </div>
  );
}

const AXES = [
  {
    symbol: "ρ_R",
    name: "Solve Rate Ratio",
    formula: "R^after / R^before  (+ gained g, lost ℓ)",
    domain: "All kernels K",
    test: "Exact McNemar (pooled: Tango score)",
    margin: "TOST ±10 percentage points",
    accent: "#0f4c81",
  },
  {
    symbol: "ρ_S",
    name: "Speedup Ratio",
    formula: "GM_{i ∈ B}(S_i^after) / GM_{i ∈ B}(S_i^before)",
    domain: "Jointly solved set B ⊆ K",
    test: "Paired sign-flip permutation",
    margin: "TOST ±1.2× equivalence band",
    accent: "#0d7368",
  },
  {
    symbol: "ρ_C",
    name: "Weighted Token Cost Ratio",
    formula: "GM_{i ∈ K}(C_i^before) / GM_{i ∈ K}(C_i^after)",
    domain: "All kernels K (incl. failures)",
    test: "Paired sign-flip · BH FDR 5%",
    margin: "TOST ±1.2× (> 1× = cheaper)",
    accent: "#b45309",
  },
];

const STEPS = [
  ["#proto-01", "01", "Intervention Δ"],
  ["#proto-02", "02", "Paired A vs. B"],
  ["#proto-03", "03", "3 Axes & Tests"],
  ["#proto-04", "04", "Cost Weighting"],
];

export function EfficacyProtocolSection({ docsUrl }: { docsUrl: string }) {
  return (
    <Section
      id="protocol"
      band
      eyebrow="Methodology · Section 3 & Appendix D.3"
      title="The Intervention Efficacy Protocol"
      lead="A paired ablation protocol for testing whether a skill, tool, prompt framing, or harness genuinely improves speed or lowers token cost."
      aside={<ArrowLink href={`${docsUrl}extending/protocol.html`}>Protocol specification</ArrowLink>}
    >
      <div className="mt-8 grid gap-8 lg:grid-cols-12">
        <aside className="hidden lg:col-span-2 lg:block">
          <div className="sticky top-20 space-y-2 border-l-2 border-slate-200 pl-3.5">
            <div className="font-mono-num text-[10px] font-bold tracking-widest text-slate-400 uppercase">
              Protocol Steps
            </div>
            {STEPS.map(([href, num, label]) => (
              <a
                key={href}
                href={href}
                className="block py-1 text-xs font-medium text-slate-600 transition hover:text-cobalt"
              >
                <span className="font-mono-num mr-1.5 font-bold text-cobalt">{num}</span>
                {label}
              </a>
            ))}
          </div>
        </aside>

        <div className="space-y-8 lg:col-span-10">
          {/* Step 01 */}
          <ScrollReveal>
            <div id="proto-01" className="scroll-mt-20 grid items-center gap-6 border border-rule bg-white p-6 xl:grid-cols-12">
              <div className="xl:col-span-5">
                <div className="font-mono-num text-xs font-bold tracking-widest text-cobalt uppercase">
                  Step 01 · Isolate One Intervention (Δ)
                </div>
                <h3 className="mt-1.5 text-xl font-bold text-ink">Freeze the stack, change one variable</h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-600">
                  Fix the model, language, hardware target, OCI container image, kernel set{" "}
                  <span className="font-mono-num font-semibold text-ink">K</span>, and token limits. An intervention{" "}
                  <span className="font-mono-num font-semibold text-cobalt">Δ</span> adds or removes one element: a
                  skill packet, profiler toolkit, Canonical Parallel Form source, prompt framing, or harness.
                </p>
              </div>
              <div className="xl:col-span-7">
                <InterventionSvg />
              </div>
            </div>
          </ScrollReveal>

          {/* Step 02 */}
          <ScrollReveal delayMs={60}>
            <div id="proto-02" className="scroll-mt-20 grid items-center gap-6 border border-rule bg-white p-6 xl:grid-cols-12">
              <div className="order-2 xl:order-1 xl:col-span-7">
                <PairedABSvg />
              </div>
              <div className="order-1 xl:order-2 xl:col-span-5">
                <div className="font-mono-num text-xs font-bold tracking-widest text-cobalt uppercase">
                  Step 02 · Paired A / B Execution
                </div>
                <h3 className="mt-1.5 text-xl font-bold text-ink">Same kernels, matched limits, secret seeds</h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-600">
                  Control <span className="font-mono-num font-semibold text-ink">A</span> and Treated{" "}
                  <span className="font-mono-num font-semibold text-cobalt">B (+Δ)</span> run one scored episode per
                  kernel under identical budgets. The external judge draws{" "}
                  <code className="font-mono-num text-xs">/score</code> and final{" "}
                  <code className="font-mono-num text-xs">/submit</code> inputs from two disjoint secret seeds and
                  credits a speedup only when a one-sided Mann-Whitney U test gives{" "}
                  <span className="font-mono-num">p &lt; 0.1</span>.
                </p>
              </div>
            </div>
          </ScrollReveal>

          {/* Step 03 */}
          <ScrollReveal delayMs={80}>
            <div id="proto-03" className="scroll-mt-20 border border-rule bg-white p-6">
              <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
                <div>
                  <div className="font-mono-num text-xs font-bold tracking-widest text-cobalt uppercase">
                    Step 03 · Compare on 3 Axes &amp; Issue a 3-Way Verdict
                  </div>
                  <h3 className="mt-1.5 text-xl font-bold text-ink">
                    Solve Rate (ρ_R), Speedup (ρ_S), and Token Cost (ρ_C)
                  </h3>
                </div>
                <div className="flex flex-wrap gap-1.5 font-mono-num text-[10.5px]">
                  <span className="border border-ink bg-ink px-2 py-0.5 font-bold text-white">d · Different</span>
                  <span className="border border-slate-300 bg-slate-100 px-2 py-0.5 font-bold text-slate-800">
                    e · Equivalent
                  </span>
                  <span className="border border-slate-300 bg-white px-2 py-0.5 font-bold text-slate-500">
                    i · Inconclusive
                  </span>
                </div>
              </div>
              <div className="mt-5 grid items-center gap-4 lg:grid-cols-12">
                <div className="lg:col-span-3">
                  <ThreeAxesSvg />
                </div>
                <div className="grid gap-3 md:grid-cols-3 lg:col-span-9">
                  {AXES.map((ax) => (
                    <div key={ax.symbol} className="border border-rule bg-surface p-3.5">
                      <div className="flex items-center justify-between">
                        <span
                          className="font-mono-num px-2 py-0.5 text-xs font-bold text-white"
                          style={{ backgroundColor: ax.accent }}
                        >
                          {ax.symbol}
                        </span>
                        <span className="font-mono-num text-[10px] font-semibold text-slate-500">&gt;1× better</span>
                      </div>
                      <h4 className="mt-2.5 text-sm font-bold text-ink">{ax.name}</h4>
                      <div className="mt-1.5 border border-rule bg-white px-2 py-1 font-mono-num text-[10.5px] text-ink">
                        {ax.formula}
                      </div>
                      <dl className="mt-2.5 space-y-1 text-[11.5px] text-slate-600">
                        <div>
                          <dt className="inline font-semibold text-slate-800">Set: </dt>
                          <dd className="inline">{ax.domain}</dd>
                        </div>
                        <div>
                          <dt className="inline font-semibold text-slate-800">Test: </dt>
                          <dd className="inline">{ax.test}</dd>
                        </div>
                        <div>
                          <dt className="inline font-semibold text-slate-800">Equiv: </dt>
                          <dd className="inline">{ax.margin}</dd>
                        </div>
                      </dl>
                    </div>
                  ))}
                </div>
              </div>
              <div className="mt-4 flex flex-col justify-between gap-2 border-t border-slate-100 pt-3 text-xs text-slate-600 sm:flex-row sm:items-center">
                <p>
                  <span className="font-semibold text-ink">Decision rule:</span> Benjamini-Hochberg controls false
                  discovery rate at 5% per experiment and measure. Adopt an intervention that is equivalent in solve
                  rate and speed while cutting cost; weigh confirmed speed gains against{" "}
                  <span className="font-mono-num font-semibold">ρ_C</span>.
                </p>
                <span className="font-mono-num shrink-0 border border-rule bg-surface px-2.5 py-1 text-[10.5px] text-slate-700">
                  Worked example (App. D.3): 7→8 solved (g=1, ℓ=0), ρ_S = 1.22× [0.71, 2.00], p = 0.63 → i
                </span>
              </div>
            </div>
          </ScrollReveal>

          {/* Step 04 */}
          <ScrollReveal delayMs={100}>
            <div id="proto-04" className="scroll-mt-20 grid items-center gap-6 border border-rule bg-white p-6 xl:grid-cols-12">
              <div className="xl:col-span-5">
                <div className="font-mono-num text-xs font-bold tracking-widest text-cobalt uppercase">
                  Step 04 · Why Token Weighting Changes Verdicts
                </div>
                <h3 className="mt-1.5 text-xl font-bold text-ink">
                  Release raw (T_in, T_cache, T_out) and state w
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-600">
                  Dollar bills expire as hosting prices change, and unweighted prompt sums hide prompt caching. Because
                  the weight vector alone can change whether a cost saving is statistically significant, every run
                  releases all three transcript counts under a perfect-prefix model (independent of serving-engine KV
                  cache policy).
                </p>
                <div className="mt-3.5 border-l-2 border-cobalt pl-3 text-xs text-slate-700">
                  Use the interactive cost-card switcher in the{" "}
                  <a href="#scores" className="font-semibold text-cobalt hover:underline">
                    3-Track Leaderboard
                  </a>{" "}
                  above to recompute every model&apos;s cost under <code className="font-mono-num">billed</code>,{" "}
                  <code className="font-mono-num">api-priced</code>, <code className="font-mono-num">effective</code>,
                  or <code className="font-mono-num">total</code>.
                </div>
              </div>
              <div className="xl:col-span-7">
                <CostWeightSensitivityChart />
              </div>
            </div>
          </ScrollReveal>
        </div>
      </div>
    </Section>
  );
}
