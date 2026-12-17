// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { lazy, Suspense, useEffect, useRef, useState } from "react";
import type { AblationEntry, Verdict } from "../types/leaderboard";
import { AblationForestPlot } from "./AblationForestPlot";
import { ArrowLink, Section } from "./ui";

const CostWeightSensitivityChart = lazy(() => import("./CostWeightSensitivityChart").then((module) => ({ default: module.CostWeightSensitivityChart })));

export const VERDICT_STYLES: Record<Verdict, string> = {
  better: "border-[#a8c8b2] bg-[#eef6ed] text-[#285d3b]",
  worse: "border-[#dbb1a4] bg-[#fbefea] text-[#874735]",
  tradeoff: "border-[#d5bd7f] bg-[#faf4e3] text-[#6f5720]",
  equivalent: "border-[#bdc7b8] bg-[#f1f3ed] text-[#4d5c4d]",
  inconclusive: "border-[#a9c5d3] bg-[#edf4f7] text-[#365f70]",
};

const VERDICT_SYMBOLS: Record<Verdict, string> = {
  better: "+",
  worse: "−",
  tradeoff: "±",
  equivalent: "=",
  inconclusive: "?",
};

export function VerdictBadge({ ab }: { ab: AblationEntry }) {
  return (
    <span className={`inline-block rounded border px-2 py-0.5 font-mono-num text-[11px] ${VERDICT_STYLES[ab.verdict]}`}>
      <span aria-hidden="true" className="mr-1">{VERDICT_SYMBOLS[ab.verdict]}</span>
      {ab.verdict_label}
    </span>
  );
}

function SpeedRatioFigure({ ratio }: { ratio: number }) {
  const position = 50 + Math.log2(Math.max(0.5, Math.min(2, ratio))) * 50;
  const direction = ratio < 1 ? "down" : ratio > 1 ? "up" : "neutral";
  return (
    <span className="speed-ratio-figure" data-direction={direction} aria-hidden="true">
      <span className="speed-ratio-baseline" />
      <span
        className={`speed-ratio-fill ${direction}`}
        style={{ left: `${Math.min(50, position)}%`, width: `${Math.abs(50 - position)}%` }}
      />
    </span>
  );
}

export function AblationStudySection({ ablations, docsUrl }: { ablations: AblationEntry[]; docsUrl: string }) {
  const [filter, setFilter] = useState<"all" | Verdict>("all");
  const [viewMode, setViewMode] = useState<"plot" | "table">("table");
  const [loadCostChart, setLoadCostChart] = useState(false);
  const costResultsRef = useRef<HTMLDivElement>(null);
  const visible = filter === "all" ? ablations : ablations.filter((ablation) => ablation.verdict === filter);

  useEffect(() => {
    const element = costResultsRef.current;
    if (!element) return;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry?.isIntersecting) return;
      setLoadCostChart(true);
      observer.disconnect();
    }, { rootMargin: "600px" });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return (
    <Section
      id="ablations"
      band
      eyebrow="Controlled interventions"
      title="Keep /score feedback. Performance Toolkit cuts tokens 1.21×."
      aside={
        <div className="segmented-control" role="group" aria-label="Ablation result view">
          {(["table", "plot"] as const).map((mode) => (
            <button key={mode} type="button" aria-pressed={viewMode === mode} onClick={() => setViewMode(mode)}>
              {mode === "plot" ? "Forest plot" : "Exact values"}
            </button>
          ))}
        </div>
      }
    >
      <div className="mt-6 flex flex-wrap items-center justify-between gap-3">
        <div role="group" aria-label="Filter interventions by verdict" className="flex flex-wrap gap-2">
          {(
            [
              ["all", `All pooled rows (${ablations.length})`],
              ["better", "Helpful"],
              ["equivalent", "Equivalent"],
              ["worse", "Worse"],
              ["inconclusive", "Inconclusive"],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              aria-pressed={filter === value}
              onClick={() => setFilter(value)}
              className="filter-button"
            >
              {label}
            </button>
          ))}
        </div>
        <span className="text-xs text-stone-600">
          Verdicts follow the order <span className="font-mono-num">solve / speed / cost</span>:{" "}
          <span className="font-mono-num">d = different · e = equivalent · i = inconclusive</span>.
        </span>
      </div>

      <div className="mt-4">
        {viewMode === "table" && <p className="overflow-hint">↔ Scroll for all intervention columns.</p>}
        {viewMode === "plot" ? (
          <AblationForestPlot items={visible} />
        ) : (
          <>
          <div
            className="data-scroll mt-2 overflow-x-auto rounded border border-rule bg-white shadow-[0_1px_2px_rgb(23_33_43/4%)]"
            role="region"
            aria-label="Exact intervention values; scroll horizontally for all columns"
            tabIndex={0}
          >
            <table className="data-table">
              <thead>
                <tr>
                  <th>Intervention (Scope)</th>
                  <th>Speed ρ_S [95% CI]</th>
                  <th>Solve ΔR</th>
                  <th>Cost ρ_C @ (1,0.1,1)</th>
                  <th>R / S / C</th>
                  <th>Verdict</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((ablation) => (
                  <tr key={ablation.id}>
                    <th scope="row">
                      <strong>{ablation.intervention}</strong>
                      <span className="table-subtitle">{ablation.scope}</span>
                    </th>
                    <td className="font-mono-num whitespace-nowrap">
                      <strong>{ablation.speed_ratio}</strong>
                      <span className="table-interval">[{ablation.speed_ci}]</span>
                      <SpeedRatioFigure ratio={ablation.speed_ratio_num} />
                    </td>
                    <td className="font-mono-num text-xs whitespace-nowrap">{ablation.solve_delta}</td>
                    <td className="font-mono-num whitespace-nowrap">
                      <strong>{ablation.cost_ratio}</strong>
                      <span className="table-interval">[{ablation.cost_ci}]</span>
                    </td>
                    <td className="whitespace-nowrap">
                      <div
                        className="rsc-codes"
                        role="img"
                        aria-label={ablation.verdict_rsc.map((code, index) => `${["Solve rate", "Speed", "Cost"][index]}: ${code === "d" ? "Different" : code === "e" ? "Equivalent" : "Inconclusive"}`).join("; ")}
                      >
                        <span aria-hidden="true">{ablation.verdict_rsc.join(" / ")}</span>
                      </div>
                    </td>
                    <td className="whitespace-nowrap">
                      <VerdictBadge ab={ablation} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {visible.some((ablation) => ablation.note) && (
            <details className="intervention-notes">
              <summary>Intervention notes</summary>
              <ul>
                {visible.filter((ablation) => ablation.note).map((ablation) => (
                  <li key={ablation.id}><strong>{ablation.intervention}:</strong> {ablation.note}</li>
                ))}
              </ul>
            </details>
          )}
          </>
        )}
      </div>

      <div className="cost-results" ref={costResultsRef}>
        <div className="cost-explanation">
          <span className="eyebrow">Paper Figure 6</span>
          <h3>Token accounting changes cost conclusions</h3>
          <p>
            The weight vector changes one reported cost ratio by up to 2.4×. Publish the three transcript counts and
            state the weights so readers can apply their own provider prices or accounting convention.
          </p>
          <div
            className="cost-formula data-scroll font-mono-num"
            role="region"
            aria-label="Weighted token-cost formula; scroll horizontally on small screens"
            tabIndex={0}
          >
            C<sup>w</sup> = w<sub>in</sub>T<sub>in</sub> + w<sub>cache</sub>T<sub>cache</sub> + w<sub>out</sub>T<sub>out</sub>
          </div>
          <dl className="cost-definitions">
            <div>
              <dt>T<sub>in</sub></dt>
              <dd>fresh input tokens</dd>
            </div>
            <div>
              <dt>T<sub>cache</sub></dt>
              <dd>cached input tokens</dd>
            </div>
            <div>
              <dt>T<sub>out</sub></dt>
              <dd>output and reasoning tokens</dd>
            </div>
          </dl>
          <ArrowLink href={`${docsUrl}token_accounting.html`}>Token accounting</ArrowLink>
          <span className="mx-3 text-stone-300" aria-hidden="true">·</span>
          <ArrowLink href={`${docsUrl}measurement_statistics.html`}>Statistical tests and code</ArrowLink>
        </div>
        {loadCostChart ? (
          <Suspense fallback={<div className="cost-sensitivity min-h-96" role="status">Loading cost chart…</div>}>
            <CostWeightSensitivityChart />
          </Suspense>
        ) : (
          <div className="cost-sensitivity min-h-96" role="status">Loading cost chart…</div>
        )}
      </div>
    </Section>
  );
}
