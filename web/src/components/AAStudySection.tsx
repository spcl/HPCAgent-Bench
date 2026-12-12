// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Native 3-panel SVG reconstruction of Figure 2 (A/A Study, Tables 12-13 of arXiv:2610.20673).
import { useState } from "react";
import { AA_STUDY_GROUPS, KMP_STRATEGIES } from "../content";
import type { AAStudyGroup } from "../types/leaderboard";
import { Section } from "./ui";

const KERNELS = [
  { id: "scan_affine_decay", label: "scan", domain: "LLR · C" },
  { id: "kmp", label: "KMP Search", domain: "SC · C" },
  { id: "addusxx_g", label: "addusxx_g", domain: "SC · C" },
  { id: "gelu", label: "GELU", domain: "ML · HIP" },
];

const MODEL_COLOR: Record<AAStudyGroup["model"], string> = {
  "Qwen3.8-27B": "#0F4C81",
  "OSS-120B": "#A34D08",
};

const SPEED_TICKS = [1 / 32, 1 / 8, 1, 8, 64, 128];
const TOKEN_TICKS = [0.05, 0.1, 0.2, 0.5, 1.0];
const fmtSpeedTick = (v: number) => (v < 1 ? `1/${Math.round(1 / v)}×` : `${v}×`);
const fmtTokTick = (v: number) => (v >= 1 ? `${v.toFixed(0)}M` : `${Math.round(v * 1000)}K`);

/** Deterministic horizontal jitter in [-4.2, 4.2] for reproducible beeswarm placement. */
function jitterOffset(index: number, count: number): number {
  if (count <= 1) return 0;
  const ring = ((index * 7) % 9) - 4;
  return ring * 1.05;
}

function AAInteractivePlot({
  tempFilter,
  showDots,
  showTokens,
  selected,
  onSelect,
}: {
  tempFilter: "both" | 0 | 1;
  showDots: boolean;
  showTokens: boolean;
  selected: AAStudyGroup;
  onSelect: (g: AAStudyGroup) => void;
}) {
  const temps: (0 | 1)[] = tempFilter === "both" ? [0, 1] : [tempFilter];
  const W = 860;
  const pad = { top: 32, right: 20, bottom: 52, left: 62 };
  const speedH = 178;
  const tokTop = pad.top + speedH + 22;
  const tokH = showTokens ? 128 : 0;
  const solvedTop = showTokens ? tokTop + tokH + 22 : pad.top + speedH + 24;
  const solvedH = 56;
  const H = solvedTop + solvedH + pad.bottom;
  const plotW = W - pad.left - pad.right;

  const sMin = Math.log2(1 / 32);
  const sMax = Math.log2(160);
  const ySpeed = (val: number) => {
    const c = Math.max(1 / 32, Math.min(160, val));
    return pad.top + ((sMax - Math.log2(c)) / (sMax - sMin)) * speedH;
  };

  const tMin = Math.log10(0.025);
  const tMax = Math.log10(2.2);
  const yTok = (val: number) => {
    const c = Math.max(0.025, Math.min(2.2, val));
    return tokTop + ((tMax - Math.log10(c)) / (tMax - tMin)) * tokH;
  };

  const ySolved = (pct: number) => solvedTop + ((100 - pct) / 100) * solvedH;

  const totalSlots = temps.length * KERNELS.length;
  const slotW = plotW / totalSlots;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="h-auto w-full select-none"
      style={{ minWidth: W }}
      role="group"
      aria-labelledby="aa-plot-title aa-plot-description"
    >
      <title id="aa-plot-title">A/A run-to-run variation</title>
      <desc id="aa-plot-description">
        Speedup, billed tokens, and solve rates for repeated identical episodes. Each model group is a button; focus
        it or press Enter or Space to inspect its exact values.
      </desc>
      {/* Panel 1: Speedup */}
      {SPEED_TICKS.map((t) => {
        const y = ySpeed(t);
        const isOne = t === 1;
        return (
          <g key={`s-${t}`}>
            <line
              x1={pad.left}
              x2={W - pad.right}
              y1={y}
              y2={y}
              stroke={isOne ? "var(--color-ink)" : "var(--color-rule)"}
              strokeWidth={isOne ? 1.4 : 1}
            />
            <text x={pad.left - 8} y={y + 3.5} textAnchor="end" fontSize="13" fill="var(--color-ink)" fontFamily="Liberation Mono, monospace">
              {fmtSpeedTick(t)}
            </text>
          </g>
        );
      })}
      <text
        x={15}
        y={pad.top + speedH / 2}
        transform={`rotate(-90 15 ${pad.top + speedH / 2})`}
        textAnchor="middle"
        fontSize="13"
        fontWeight="700"
        fill="var(--color-ink)"
        fontFamily="Liberation Mono, monospace"
      >
        SPEEDUP (LOG)
      </text>

      {/* Panel 2: Billed Tokens */}
      {showTokens && (
        <>
          {TOKEN_TICKS.map((t) => {
            const y = yTok(t);
            return (
              <g key={`t-${t}`}>
                <line x1={pad.left} x2={W - pad.right} y1={y} y2={y} stroke="var(--color-rule)" strokeWidth="1" />
                <text x={pad.left - 8} y={y + 3.5} textAnchor="end" fontSize="13" fill="var(--color-ink)" fontFamily="Liberation Mono, monospace">
                  {fmtTokTick(t)}
                </text>
              </g>
            );
          })}
          <text
            x={15}
            y={tokTop + tokH / 2}
            transform={`rotate(-90 15 ${tokTop + tokH / 2})`}
            textAnchor="middle"
            fontSize="13"
            fontWeight="700"
            fill="var(--color-ink)"
            fontFamily="Liberation Mono, monospace"
          >
            BILLED TOK (1,0.1,1)
          </text>
        </>
      )}

      {/* Panel 3: Solved Rate */}
      {[0, 50, 100].map((pct) => {
        const y = ySolved(pct);
        return (
          <g key={`p-${pct}`}>
            <line x1={pad.left} x2={W - pad.right} y1={y} y2={y} stroke="var(--color-rule)" strokeWidth="1" />
            <text x={pad.left - 8} y={y + 3.5} textAnchor="end" fontSize="13" fill="var(--color-ink)" fontFamily="Liberation Mono, monospace">
              {pct}%
            </text>
          </g>
        );
      })}
      <text
        x={15}
        y={solvedTop + solvedH / 2}
        transform={`rotate(-90 15 ${solvedTop + solvedH / 2})`}
        textAnchor="middle"
        fontSize="13"
        fontWeight="700"
        fill="var(--color-ink)"
        fontFamily="Liberation Mono, monospace"
      >
        SOLVED
      </text>

      {/* Temperature column headers */}
      {temps.map((t, ti) => {
        const xStart = pad.left + ti * KERNELS.length * slotW;
        const xMid = xStart + (KERNELS.length * slotW) / 2;
        return (
          <g key={t}>
            {ti > 0 && (
              <line
                x1={xStart}
                x2={xStart}
                y1={12}
                y2={solvedTop + solvedH + 6}
                stroke="var(--color-ink)"
                strokeDasharray="5 4"
                strokeWidth="1.2"
              />
            )}
            <text x={xMid} y={18} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-ink)" fontFamily="Liberation Mono, monospace">
              {t === 0 ? "T = 0 (Greedy decoding)" : "T = 1 (Default sampling)"}
            </text>
          </g>
        );
      })}

      {/* 16 groups across 3 panels */}
      {temps.map((temp, ti) =>
        KERNELS.map((k, ki) => {
          const slotIdx = ti * KERNELS.length + ki;
          const cx = pad.left + (slotIdx + 0.5) * slotW;
          const groups = AA_STUDY_GROUPS.filter((g) => g.temperature === temp && g.kernel === k.id);
          return (
            <g key={`${temp}-${k.id}`}>
              <text
                x={cx}
                y={solvedTop + solvedH + 22}
                textAnchor="middle"
                fontSize="13"
                fontWeight="700"
                fill="var(--color-ink)"
                fontFamily="Liberation Mono, monospace"
              >
                {k.label}
              </text>
              <text x={cx} y={solvedTop + solvedH + 35} textAnchor="middle" fontSize="11.5" fill="var(--color-ink)" fontFamily="Liberation Mono, monospace">
                {k.domain}
              </text>

              {groups.map((g) => {
                const dx = g.model === "Qwen3.8-27B" ? -15 : 15;
                const gx = cx + dx;
                const color = MODEL_COLOR[g.model];
                const isSelected =
                  selected.kernel === g.kernel &&
                  selected.model === g.model &&
                  selected.temperature === g.temperature;

                const sTop = ySpeed(g.q3);
                const sBot = ySpeed(g.q1);
                const sBoxH = Math.max(2.5, sBot - sTop);
                const solvedPct = (g.solved / g.total) * 100;
                const barY = ySolved(solvedPct);
                const unsolvedCount = g.total - g.solved;

                const tMinVal = g.billedTokensM[0] ?? g.billedTokensQ1M;
                const tMaxVal = g.billedTokensM[g.billedTokensM.length - 1] ?? g.billedTokensQ3M;
                const tTop = yTok(g.billedTokensQ3M);
                const tBot = yTok(g.billedTokensQ1M);
                const tBoxH = Math.max(2.5, tBot - tTop);

                return (
                  <g
                    key={g.model}
                    role="button"
                    tabIndex={0}
                    aria-label={`${g.model}, ${g.kernelLabel}, T=${g.temperature}: ${g.solved}/${g.total} solved; median speedup ${g.median.toFixed(2)}×; interquartile range ${g.q1.toFixed(2)}× to ${g.q3.toFixed(2)}×; median billed tokens ${g.billedTokensMedianM.toFixed(3)} million`}
                    onMouseEnter={() => onSelect(g)}
                    onFocus={() => onSelect(g)}
                    onClick={() => onSelect(g)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        onSelect(g);
                      }
                    }}
                    className="cursor-pointer"
                  >
                    <rect
                      x={gx - 14}
                      y={pad.top}
                      width={28}
                      height={solvedTop + solvedH - pad.top}
                      fill={color}
                      fillOpacity={isSelected ? 0.07 : 0}
                    />

                    {/* Panel 1: Speedup box + whiskers + dots + unsolved x markers at 1x */}
                    <line x1={gx} x2={gx} y1={ySpeed(g.max)} y2={ySpeed(g.min)} stroke={color} strokeWidth={isSelected ? 1.8 : 1.2} />
                    <line x1={gx - 4} x2={gx + 4} y1={ySpeed(g.max)} y2={ySpeed(g.max)} stroke={color} strokeWidth="1.2" />
                    <line x1={gx - 4} x2={gx + 4} y1={ySpeed(g.min)} y2={ySpeed(g.min)} stroke={color} strokeWidth="1.2" />
                    <rect
                      x={gx - 6.5}
                      y={sTop}
                      width={13}
                      height={sBoxH}
                      fill={color}
                      fillOpacity={isSelected ? 0.3 : 0.18}
                      stroke={color}
                      strokeWidth={isSelected ? 1.6 : 1.1}
                    />
                    {showDots &&
                      g.speedups.map((sv, idx) => (
                        <circle
                          key={`sd-${idx}`}
                          cx={gx + jitterOffset(idx, g.speedups.length)}
                          cy={ySpeed(sv)}
                          r={isSelected ? 2.1 : 1.7}
                          fill={color}
                          fillOpacity={isSelected ? 0.92 : 0.72}
                        />
                      ))}
                    {showDots && unsolvedCount > 0 && (
                      <text
                        x={gx}
                        y={ySpeed(1) + 3.5}
                        textAnchor="middle"
                        fontSize="13"
                        fontWeight="700"
                        fill={color}
                        fontFamily="Liberation Mono, monospace"
                      >
                        ×
                      </text>
                    )}
                    <line x1={gx - 7} x2={gx + 7} y1={ySpeed(g.median)} y2={ySpeed(g.median)} stroke="var(--color-ink)" strokeWidth="2.1" />

                    {/* Panel 2: Billed tokens */}
                    {showTokens && g.billedTokensM.length > 0 && (
                      <>
                        <line x1={gx} x2={gx} y1={yTok(tMaxVal)} y2={yTok(tMinVal)} stroke={color} strokeWidth={isSelected ? 1.8 : 1.2} />
                        <line x1={gx - 4} x2={gx + 4} y1={yTok(tMaxVal)} y2={yTok(tMaxVal)} stroke={color} strokeWidth="1.2" />
                        <line x1={gx - 4} x2={gx + 4} y1={yTok(tMinVal)} y2={yTok(tMinVal)} stroke={color} strokeWidth="1.2" />
                        <rect
                          x={gx - 6.5}
                          y={tTop}
                          width={13}
                          height={tBoxH}
                          fill={color}
                          fillOpacity={isSelected ? 0.3 : 0.18}
                          stroke={color}
                          strokeWidth={isSelected ? 1.6 : 1.1}
                        />
                        {showDots &&
                          g.billedTokensM.map((tv, idx) => (
                            <circle
                              key={`td-${idx}`}
                              cx={gx + jitterOffset(idx, g.billedTokensM.length)}
                              cy={yTok(tv)}
                              r={isSelected ? 2.0 : 1.6}
                              fill={color}
                              fillOpacity={isSelected ? 0.92 : 0.72}
                            />
                          ))}
                        <line
                          x1={gx - 7}
                          x2={gx + 7}
                          y1={yTok(g.billedTokensMedianM)}
                          y2={yTok(g.billedTokensMedianM)}
                          stroke="var(--color-ink)"
                          strokeWidth="2.0"
                        />
                      </>
                    )}

                    {/* Panel 3: Solved rate bar */}
                    <rect
                      x={gx - 5.5}
                      y={barY}
                      width={11}
                      height={Math.max(1, ySolved(0) - barY)}
                      fill={color}
                      fillOpacity={isSelected ? 0.95 : 0.72}
                    />
                    <text
                      x={gx}
                      y={barY - 4}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="700"
                      fill="var(--color-ink)"
                      fontFamily="Liberation Mono, monospace"
                    >
                      {g.solved}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })
      )}
    </svg>
  );
}

export function AAStudySection() {
  const [tempFilter, setTempFilter] = useState<"both" | 0 | 1>("both");
  const [showDots, setShowDots] = useState<boolean>(true);
  const [showTokens, setShowTokens] = useState<boolean>(true);

  const defaultGroup =
    AA_STUDY_GROUPS.find((g) => g.kernel === "kmp" && g.model === "Qwen3.8-27B" && g.temperature === 1) ??
    AA_STUDY_GROUPS[0];
  const [selected, setSelected] = useState<AAStudyGroup>(defaultGroup);
  const changeTemperature = (next: "both" | 0 | 1) => {
    setTempFilter(next);
    if (next === "both" || next === selected.temperature) return;
    const nextGroup =
      AA_STUDY_GROUPS.find(
        (group) => group.temperature === next && group.kernel === selected.kernel && group.model === selected.model,
      ) ?? AA_STUDY_GROUPS.find((group) => group.temperature === next);
    if (nextGroup) setSelected(nextGroup);
  };

  return (
    <Section
      id="aa-study"
      band
      eyebrow="Run-to-run variability"
      title="Identical prompts still produce different algorithms"
      lead="Twenty repeats per group. Select a group to inspect its speed and token distribution."
    >
      <>
        <div className="mt-6 chart-panel">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule pb-4">
            <div className="flex flex-wrap items-center gap-4 font-mono-num text-sm">
              <span className="inline-flex items-center gap-1.5 font-bold text-ink">
                <span className="model-key-dot" style={{ backgroundColor: MODEL_COLOR["Qwen3.8-27B"] }} aria-hidden="true" />
                Qwen3.8-27B (left)
              </span>
              <span className="inline-flex items-center gap-1.5 font-bold text-ink">
                <span className="model-key-dot" style={{ backgroundColor: MODEL_COLOR["OSS-120B"] }} aria-hidden="true" />
                OSS-120B (right)
              </span>
              <span className="font-bold text-ink">× Unsolved (at 1×)</span>
              <label className="inline-flex min-h-7 cursor-pointer items-center gap-1.5 text-stone-700">
                <input
                  type="checkbox"
                  checked={showDots}
                  onChange={(e) => setShowDots(e.target.checked)}
                  className="accent-accent"
                />
                Episode dots
              </label>
              <label className="inline-flex min-h-7 cursor-pointer items-center gap-1.5 text-stone-700">
                <input
                  type="checkbox"
                  checked={showTokens}
                  onChange={(e) => setShowTokens(e.target.checked)}
                  className="accent-accent"
                />
                Billed tokens panel
              </label>
            </div>
            <div role="group" aria-label="Temperature filter" className="flex flex-wrap items-center gap-1 font-mono-num text-sm">
              {(
                [
                  ["both", "T=0 & T=1"],
                  [1, "T=1 (Default)"],
                  [0, "T=0 (Greedy decoding)"],
                ] as const
              ).map(([val, label]) => (
                <button
                  key={String(val)}
                  type="button"
                  aria-pressed={tempFilter === val}
                  onClick={() => changeTemperature(val)}
                  className={`border px-3 py-1.5 transition ${
                    tempFilter === val
                      ? "border-accent bg-accent text-white"
                      : "border-stone-300 bg-white text-stone-700 hover:border-ink"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-5 grid gap-5">
            <p className="overflow-hint">↔ Scroll for all temperatures and kernels.</p>
            <div
              className="data-scroll min-w-0 overflow-x-auto"
              role="region"
              aria-label="A/A variability plot; scroll horizontally for all temperatures and kernels"
              tabIndex={0}
            >
              <AAInteractivePlot
                tempFilter={tempFilter}
                showDots={showDots}
                showTokens={showTokens}
                selected={selected}
                onSelect={setSelected}
              />
            </div>

            <div className="chart-inspector flex flex-col justify-between border border-rule bg-surface p-5">
              <div>
                <div className="font-mono-num text-sm font-bold tracking-wider text-stone-600 uppercase">
                  Group Inspector ({selected.solved} / {selected.total} solved)
                </div>
                <div className="mt-1 flex items-center gap-2">
                  <h3 className="text-lg font-bold text-ink">
                    {selected.model} · {selected.kernelLabel}
                  </h3>
                </div>
                <div className="font-mono-num mt-0.5 text-sm text-stone-600">
                  {selected.domain} · Temperature T = {selected.temperature}
                </div>
                <dl className="mt-4 grid grid-cols-2 gap-2 font-mono-num text-sm sm:grid-cols-3 lg:grid-cols-6">
                  {[
                    ["Median Speedup", `${selected.median.toFixed(2)}×`],
                    ["Min – Max", `${selected.min}× – ${selected.max}×`],
                    ["IQR (Q1 – Q3)", `${selected.q1.toFixed(2)}× – ${selected.q3.toFixed(2)}×`],
                    ["SD_ln (Speed)", selected.sdLn.toFixed(2)],
                    [
                      "Billed Tok Med",
                      selected.tokensMedianTable12M == null
                        ? `${(selected.billedTokensMedianM * 1000).toFixed(0)}K*`
                        : `${(selected.billedTokensMedianM * 1000).toFixed(0)}K`,
                    ],
                    ["SD_ln (Tokens)", selected.tokensSdLn.toFixed(2)],
                  ].map(([k, v]) => (
                    <div key={k} className="border border-rule bg-white p-2.5">
                      <dt className="text-xs text-stone-600 uppercase">{k}</dt>
                      <dd className="mt-0.5 text-base font-bold text-ink">{v}</dd>
                    </div>
                  ))}
                </dl>
                {selected.tokensMedianTable12M == null && (
                  <p className="mt-2 text-sm text-stone-600">
                    *GELU uses the plotted billed-token median because relaunches reset raw totals.
                  </p>
                )}
              </div>
              <p className="mt-4 border-t border-rule pt-3 text-sm leading-relaxed text-stone-600">
                <span className="font-semibold text-ink">Power guide · original three-kernel study:</span> With 40
                kernels, 80% power starts at <span className="font-mono-num font-semibold">1.3×</span> for OSS-120B,
                <span className="font-mono-num font-semibold"> 2.0×</span> for Qwen3.8-27B, and
                <span className="font-mono-num font-semibold"> 1.4×</span> for token cost.
              </p>
            </div>
          </div>
        </div>

        {/* Table 13 */}
        <div className="mt-6 chart-panel">
          <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-baseline">
            <h3 className="text-lg font-bold text-ink">Six algorithms from one KMP prompt</h3>
            <span className="font-mono-num text-sm text-stone-600">20 runs · T = 1 · 0.51×–99.5×</span>
          </div>
          <p className="overflow-hint mt-3">↔ Scroll for both models.</p>
          <div
            className="data-scroll mt-2 overflow-x-auto"
            role="region"
            aria-label="Algorithmic divergence table; scroll horizontally for both models"
            tabIndex={0}
          >
            <table className="w-full border-collapse text-left font-mono-num text-sm">
              <thead>
                <tr className="border-b border-rule bg-surface text-xs text-stone-600 uppercase">
                  <th scope="col" className="px-3 py-3">Implemented Optimization</th>
                  <th scope="col" className="border-l border-rule px-3 py-3">Qwen3.8-27B Runs</th>
                  <th scope="col" className="px-3 py-3">Qwen Median</th>
                  <th scope="col" className="border-l border-rule px-3 py-3">OSS-120B Runs</th>
                  <th scope="col" className="px-3 py-3">OSS Median</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-100">
                {KMP_STRATEGIES.map((row) => (
                  <tr key={row.strategy} className="hover:bg-stone-50">
                    <th scope="row" className="px-3 py-3 text-left font-sans font-medium text-ink">{row.strategy}</th>
                    <td className="border-l border-stone-100 px-3 py-3 text-stone-700">{row.qwenRuns}</td>
                    <td className="px-3 py-3 font-semibold" style={{ color: MODEL_COLOR["Qwen3.8-27B"] }}>{row.qwenMedian}</td>
                    <td className="border-l border-stone-100 px-3 py-3 text-stone-700">{row.ossRuns}</td>
                    <td className="px-3 py-3 font-semibold text-secondary">{row.ossMedian}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </>
    </Section>
  );
}
