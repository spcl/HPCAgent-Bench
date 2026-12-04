// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { useState } from "react";
import type { AblationEntry, Verdict, VerdictCode } from "../types/leaderboard";
import { ArrowLink, CopyBlock, ScrollReveal, Section } from "./ui";

export const VERDICT_STYLES: Record<Verdict, string> = {
  better: "bg-emerald-50 text-emerald-900 border-emerald-700/30",
  worse: "bg-rose-50 text-rose-900 border-rose-700/30",
  tradeoff: "bg-amber-50 text-amber-950 border-amber-700/30",
  equivalent: "bg-slate-100 text-slate-800 border-slate-300",
  inconclusive: "bg-sky-50 text-sky-900 border-sky-700/30",
};

const CODE_STYLES: Record<VerdictCode, string> = {
  d: "bg-ink text-white",
  e: "bg-slate-200 text-slate-800",
  i: "bg-white text-slate-500 border border-slate-300",
};

export function VerdictBadge({ ab }: { ab: AblationEntry }) {
  return (
    <span className={`font-mono-num inline-block border px-2 py-0.5 text-[10.5px] font-semibold ${VERDICT_STYLES[ab.verdict]}`}>
      {ab.verdict_label}
    </span>
  );
}

/** Inline log-scale SVG CI bar with shaded ±1.2x TOST equivalence band. */
function RatioIntervalBar({
  ratio,
  low,
  high,
  accent,
}: {
  ratio: number;
  low: number;
  high: number;
  accent: string;
}) {
  const W = 132;
  const H = 22;
  const minL = Math.log2(0.55);
  const maxL = Math.log2(2.25);
  const x = (v: number) => {
    const clamped = Math.min(2.25, Math.max(0.55, v));
    return 6 + ((Math.log2(clamped) - minL) / (maxL - minL)) * (W - 12);
  };
  const eqLeft = x(1 / 1.2);
  const eqRight = x(1.2);
  const x1 = x(1);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-[22px] w-[132px]" aria-hidden="true">
      <rect x={eqLeft} y={3} width={eqRight - eqLeft} height={H - 6} fill="#e2e8f0" fillOpacity="0.65" />
      <line x1={x1} x2={x1} y1={2} y2={H - 2} stroke="#64748b" strokeDasharray="2 2" strokeWidth="1" />
      <line x1={x(low)} x2={x(high)} y1={H / 2} y2={H / 2} stroke={accent} strokeWidth="2" />
      <circle cx={x(ratio)} cy={H / 2} r="3.4" fill={accent} />
    </svg>
  );
}

const REPORT_MD = String.raw`| Intervention / Setup | Kernels (n) | Solved ΔR (g / ℓ) | Speed ρ_S [95% CI] | Cost ρ_C @ w=(1,0.1,1) [95% CI] | R / S / C | MDE_S / MDE_C |
|---|---:|---:|---:|---:|:---:|---:|
| Perf. Toolkit (SciComp40) | 40 × 7 | -1.1 pts (-5.9 to 3.7) | 0.96× [0.84, 1.09] | 1.21× [1.08, 1.36] | e / i / d | 1.15–1.94 / 1.24–1.84 |

# Release raw per-task token counts so readers can recompute under any cost card:
# fresh_input_per_task (T_in), cached_input_per_task (T_cache), output_per_task (T_out)`;

const REPORT_TEX = String.raw`\begin{tabular}{lrrrrcl}
\toprule
Intervention & $n$ & $\Delta R$ (pts) & $\rho_S$ [95\% CI] & $\rho_C^{(1,0.1,1)}$ [95\% CI] & R/S/C & MDE$_S$/MDE$_C$ \\
\midrule
Perf.\ toolkit & $40\times 7$ & $-1.1$ & $0.96\times$ [0.84, 1.09] & $1.21\times$ [1.08, 1.36] & e/i/d & 1.15--1.94 / 1.24--1.84 \\
\bottomrule
\end{tabular}`;

const REPORT_CHECKLIST = [
  {
    num: "01",
    title: "Paired Speedup + 95% CI over Jointly Solved Set B",
    detail: "Report geometric mean ratio ρ_S with sign-flip permutation CI and one-sided Mann-Whitney U crediting (α = 0.1).",
  },
  {
    num: "02",
    title: "Solve Rate ΔR with Discordant Counts (g, ℓ)",
    detail: "Report net solve-rate change plus kernels gained (g) vs. lost (ℓ), tested with exact McNemar or Tango score.",
  },
  {
    num: "03",
    title: "Raw Token Components + Explicit Weight Vector w",
    detail: "Release (T_in, T_cache, T_out) across all kernels K (including failed runs) and state w explicitly.",
  },
  {
    num: "04",
    title: "3-Way Verdict (d / e / i) & 80%-Power MDE",
    detail: "Apply Benjamini-Hochberg (5% FDR) plus TOST (±1.2×, ±10 pts) and report MDE so underpowered nulls are not misread as equivalence.",
  },
];

export function AblationStudySection({ ablations, docsUrl }: { ablations: AblationEntry[]; docsUrl: string }) {
  const [filter, setFilter] = useState<"all" | Verdict>("all");
  const [templateTab, setTemplateTab] = useState<"md" | "tex">("md");

  const visible = filter === "all" ? ablations : ablations.filter((a) => a.verdict === filter);

  return (
    <Section
      id="ablations"
      eyebrow="Pooled Efficacy Results · Table 18 (48 Paired Comparisons)"
      title="Ablation study results"
      lead="Of 48 intervention comparisons, 6 change speed and 9 change token cost significantly after Benjamini-Hochberg correction, while 5 leave speed equivalent. Shaded bars mark the ±1.2× TOST band."
      aside={<ArrowLink href={`${docsUrl}measurement_statistics.html`}>Statistical tests &amp; code</ArrowLink>}
    >
      <div className="mt-5 flex flex-wrap items-center justify-between gap-2">
        <div role="group" aria-label="Filter ablations by verdict" className="flex flex-wrap gap-1.5 font-mono-num text-xs">
          {(
            [
              ["all", `All (${ablations.length})`],
              ["better", "Helpful"],
              ["equivalent", "Equivalent"],
              ["worse", "Worse"],
              ["inconclusive", "Inconclusive"],
            ] as const
          ).map(([val, label]) => (
            <button
              key={val}
              type="button"
              aria-pressed={filter === val}
              onClick={() => setFilter(val)}
              className={`border px-2.5 py-1 transition ${
                filter === val
                  ? "border-ink bg-ink text-white"
                  : "border-slate-300 bg-white text-slate-700 hover:border-ink"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <div className="font-mono-num text-[11px] text-slate-500">
          R/S/C codes: <strong className="text-ink">d</strong>=different · <strong className="text-ink">e</strong>
          =equivalent · <strong className="text-ink">i</strong>=inconclusive
        </div>
      </div>

      <div className="data-scroll mt-4 overflow-x-auto border border-rule bg-white">
        <table className="w-full border-collapse text-left text-xs sm:text-sm">
          <thead>
            <tr className="border-b border-rule bg-[#0b1120] font-mono-num text-[11px] font-semibold tracking-wider text-white uppercase">
              <th className="px-4 py-3">Intervention (Scope)</th>
              <th className="border-l border-slate-800 px-4 py-3">Speed ρ_S [95% CI]</th>
              <th className="border-l border-slate-800 px-4 py-3">Solve ΔR</th>
              <th className="border-l border-slate-800 px-4 py-3">Cost ρ_C @ (1,0.1,1)</th>
              <th className="border-l border-slate-800 px-4 py-3">R / S / C</th>
              <th className="border-l border-slate-800 px-4 py-3">Verdict</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200">
            {visible.map((ab) => (
              <tr key={ab.id} className="align-top transition hover:bg-slate-50">
                <td className="px-4 py-3.5">
                  <div className="font-semibold text-ink">{ab.intervention}</div>
                  <div className="font-mono-num text-[11px] text-slate-500">{ab.scope}</div>
                  {ab.note && <p className="mt-1 max-w-md text-xs text-slate-600">{ab.note}</p>}
                </td>
                <td className="border-l border-slate-100 px-4 py-3.5 whitespace-nowrap">
                  <div className="font-mono-num font-bold text-ink">{ab.speed_ratio}</div>
                  <div className="font-mono-num text-[10.5px] text-slate-500">[{ab.speed_ci}]</div>
                  <div className="mt-1">
                    <RatioIntervalBar
                      ratio={ab.speed_ratio_num}
                      low={ab.speed_ci_low}
                      high={ab.speed_ci_high}
                      accent={
                        ab.verdict_rsc[1] === "d"
                          ? ab.speed_ratio_num >= 1
                            ? "#047857"
                            : "#be123c"
                          : "#0f4c81"
                      }
                    />
                  </div>
                </td>
                <td className="border-l border-slate-100 px-4 py-3.5 font-mono-num text-xs whitespace-nowrap text-slate-700">
                  {ab.solve_delta}
                </td>
                <td className="border-l border-slate-100 px-4 py-3.5 whitespace-nowrap">
                  <div className="font-mono-num font-bold text-ink">{ab.cost_ratio}</div>
                  <div className="font-mono-num text-[10.5px] text-slate-500">[{ab.cost_ci}]</div>
                  <div className="mt-1">
                    <RatioIntervalBar
                      ratio={ab.cost_ratio_num}
                      low={ab.cost_ci_low}
                      high={ab.cost_ci_high}
                      accent={ab.verdict_rsc[2] === "d" ? "#0d7368" : "#64748b"}
                    />
                  </div>
                </td>
                <td className="border-l border-slate-100 px-4 py-3.5 whitespace-nowrap">
                  <div className="flex items-center gap-1 font-mono-num text-[11px] font-bold">
                    {ab.verdict_rsc.map((code, i) => (
                      <span
                        key={`${ab.id}-${i}`}
                        title={code === "d" ? "Different" : code === "e" ? "Equivalent" : "Inconclusive"}
                        className={`inline-flex h-5 w-5 items-center justify-center ${CODE_STYLES[code]}`}
                      >
                        {code}
                      </span>
                    ))}
                  </div>
                </td>
                <td className="border-l border-slate-100 px-4 py-3.5 whitespace-nowrap">
                  <VerdictBadge ab={ab} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* How to Report Agent Speedup & Costs */}
      <ScrollReveal className="mt-12">
        <div id="report" className="scroll-mt-20 border border-rule bg-surface p-6">
          <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
            <div>
              <p className="font-mono-num text-[11px] font-semibold tracking-[0.14em] text-cobalt uppercase">
                Reporting Standard
              </p>
              <h3 className="mt-1 text-xl font-bold text-ink">How to report agent speedup and token costs</h3>
            </div>
            <div className="flex items-center gap-3">
              <div role="group" aria-label="Template format" className="flex border border-slate-300 bg-white font-mono-num text-[11px]">
                <button
                  type="button"
                  aria-pressed={templateTab === "md"}
                  onClick={() => setTemplateTab("md")}
                  className={`px-2.5 py-1 font-semibold ${
                    templateTab === "md" ? "bg-ink text-white" : "text-slate-600"
                  }`}
                >
                  Markdown
                </button>
                <button
                  type="button"
                  aria-pressed={templateTab === "tex"}
                  onClick={() => setTemplateTab("tex")}
                  className={`px-2.5 py-1 font-semibold ${
                    templateTab === "tex" ? "bg-ink text-white" : "text-slate-600"
                  }`}
                >
                  LaTeX
                </button>
              </div>
              <ArrowLink href={`${docsUrl}token_accounting.html`}>Token accounting</ArrowLink>
            </div>
          </div>
          <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {REPORT_CHECKLIST.map((item) => (
              <div key={item.num} className="border border-rule bg-white p-4">
                <div className="font-mono-num text-xs font-bold text-cobalt">{item.num}</div>
                <h4 className="mt-1.5 text-sm font-bold text-ink">{item.title}</h4>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{item.detail}</p>
              </div>
            ))}
          </div>
          <div className="mt-5">
            <CopyBlock
              title={
                templateTab === "md"
                  ? "Markdown Reporting Table Template"
                  : "LaTeX Booktabs Reporting Table Template"
              }
              text={templateTab === "md" ? REPORT_MD : REPORT_TEX}
            />
          </div>
        </div>
      </ScrollReveal>
    </Section>
  );
}
