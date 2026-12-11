// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import type { AblationEntry, VerdictCode } from "../types/leaderboard";

const SHORT_LABELS: Record<string, string> = {
  "perf-toolkit": "Performance Toolkit",
  "cpf-source": "CPF starting source",
  "language-packet": "Language skill packet",
  terse: "Caveman",
  "blind-single-llr": "No /score · LLR",
  "blind-single-sc": "No /score · SciComp",
  "blind-open-llr": "Blind vs. open submission",
  "git-framing": "Git repository framing",
  harnesses: "Alternative harnesses",
  autokernel: "AutoKernel add-on",
};

const MIN_RATIO = 0.55;
const MAX_RATIO = 2.25;
const MIN_LOG = Math.log2(MIN_RATIO);
const MAX_LOG = Math.log2(MAX_RATIO);
const RATIO_TICKS = [0.5, 1, 2];
const MIN_SOLVE = -22;
const MAX_SOLVE = 22;
const SOLVE_TICKS = [-20, 0, 20];

function EffectPoint({
  entry,
  code,
  value,
  low,
  high,
  x,
  y,
  scale,
  format,
  neutral,
}: {
  entry: AblationEntry;
  code: VerdictCode;
  value: number;
  low: number;
  high: number;
  x: number;
  y: number;
  scale: (value: number) => number;
  format: (value: number) => string;
  neutral: number;
}) {
  const color = code === "d" ? (value >= neutral ? "#0D7368" : "#A33A32") : code === "e" ? "#0F4C81" : "#637787";
  const cx = scale(value);
  const verdict = code === "d" ? "different" : code === "e" ? "equivalent" : "inconclusive";
  return (
    <g>
      <title>{`${entry.intervention}: ${format(value)} [${format(low)}, ${format(high)}], ${verdict}`}</title>
      <line x1={scale(low)} x2={scale(high)} y1={y} y2={y} stroke={color} strokeWidth={1.6} />
      <line x1={scale(low)} x2={scale(low)} y1={y - 3} y2={y + 3} stroke={color} strokeWidth={1.3} />
      <line x1={scale(high)} x2={scale(high)} y1={y - 3} y2={y + 3} stroke={color} strokeWidth={1.3} />
      {code === "e" ? (
        <rect x={cx - 4} y={y - 4} width={8} height={8} transform={`rotate(45 ${cx} ${y})`} fill="var(--color-surface)" stroke={color} strokeWidth={1.8} />
      ) : (
        <circle cx={cx} cy={y} r={4.4} fill={code === "d" ? color : "var(--color-surface)"} stroke={color} strokeWidth={1.8} />
      )}
      <text x={x} y={y - 9} textAnchor="middle" className="forest-value">
        {format(value)}
      </text>
    </g>
  );
}

function RatioAxis({ left, width, title }: { left: number; width: number; title: string }) {
  return (
    <g>
      <text x={left + width / 2} y={12} textAnchor="middle" className="forest-heading">{title}</text>
      {RATIO_TICKS.map((tick) => {
        const x = left + ((Math.log2(tick) - MIN_LOG) / (MAX_LOG - MIN_LOG)) * width;
        return <text key={tick} x={x} y={34} textAnchor="middle" className="forest-tick">{tick}×</text>;
      })}
    </g>
  );
}

function RatioScale({ left, top, width, height }: { left: number; top: number; width: number; height: number }) {
  const position = (value: number) => left + ((Math.log2(value) - MIN_LOG) / (MAX_LOG - MIN_LOG)) * width;
  return (
    <g>
      <rect x={position(1 / 1.2)} y={top} width={position(1.2) - position(1 / 1.2)} height={height} fill="var(--color-surface)" />
      {RATIO_TICKS.map((tick) => (
        <line
          key={tick}
          x1={position(tick)}
          x2={position(tick)}
          y1={top}
          y2={top + height}
          stroke={tick === 1 ? "var(--color-ink)" : "var(--color-rule)"}
          strokeDasharray={tick === 1 ? "4 4" : undefined}
        />
      ))}
    </g>
  );
}

function SolveAxis({ left, width }: { left: number; width: number }) {
  return (
    <g>
      <text x={left + width / 2} y={12} textAnchor="middle" className="forest-heading">Solve-rate ΔR (points)</text>
      {SOLVE_TICKS.map((tick) => {
        const x = left + ((tick - MIN_SOLVE) / (MAX_SOLVE - MIN_SOLVE)) * width;
        return <text key={tick} x={x} y={34} textAnchor="middle" className="forest-tick">{tick > 0 ? "+" : ""}{tick}</text>;
      })}
    </g>
  );
}

function SolveScale({ left, top, width, height }: { left: number; top: number; width: number; height: number }) {
  const position = (value: number) => left + ((value - MIN_SOLVE) / (MAX_SOLVE - MIN_SOLVE)) * width;
  return (
    <g>
      <rect x={position(-10)} y={top} width={position(10) - position(-10)} height={height} fill="var(--color-surface)" />
      {SOLVE_TICKS.map((tick) => (
        <line
          key={tick}
          x1={position(tick)}
          x2={position(tick)}
          y1={top}
          y2={top + height}
          stroke={tick === 0 ? "var(--color-ink)" : "var(--color-rule)"}
          strokeDasharray={tick === 0 ? "4 4" : undefined}
        />
      ))}
    </g>
  );
}

function solveNumbers(value: string): [number, number, number] {
  const match = value.match(/^([+-]?\d+(?:\.\d+)?) pts \(([+-]?\d+(?:\.\d+)?) to ([+-]?\d+(?:\.\d+)?)\)$/);
  if (!match) throw new Error(`Invalid solve-rate effect: ${value}`);
  return [Number(match[1]), Number(match[2]), Number(match[3])];
}

export function AblationForestPlot({ items }: { items: AblationEntry[] }) {
  const width = 1060;
  const rowHeight = 46;
  const top = 51;
  const height = top + items.length * rowHeight + 30;
  const labelX = 16;
  const speedLeft = 250;
  const ratioWidth = 220;
  const solveLeft = 510;
  const solveWidth = 220;
  const costLeft = 790;
  const costWidth = 230;
  const speedScale = (value: number) => {
    const clamped = Math.max(MIN_RATIO, Math.min(MAX_RATIO, value));
    return speedLeft + ((Math.log2(clamped) - MIN_LOG) / (MAX_LOG - MIN_LOG)) * ratioWidth;
  };
  const solveScale = (value: number) => {
    const clamped = Math.max(MIN_SOLVE, Math.min(MAX_SOLVE, value));
    return solveLeft + ((clamped - MIN_SOLVE) / (MAX_SOLVE - MIN_SOLVE)) * solveWidth;
  };
  const costScale = (value: number) => {
    const clamped = Math.max(MIN_RATIO, Math.min(MAX_RATIO, value));
    return costLeft + ((Math.log2(clamped) - MIN_LOG) / (MAX_LOG - MIN_LOG)) * costWidth;
  };
  const formatRatio = (value: number) => `${value.toFixed(2)}×`;
  const formatSolve = (value: number) => `${value > 0 ? "+" : ""}${value.toFixed(1)}`;

  return (
    <figure className="forest-plot">
      <p className="overflow-hint">↔ Scroll for speed, solve-rate, and cost effects.</p>
      <div
        className="data-scroll mt-2 overflow-x-auto"
        role="region"
        aria-label="Intervention forest plot; scroll horizontally for speed, solve-rate, and cost effects"
        tabIndex={0}
      >
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full min-w-[940px]"
          role="img"
          aria-label="Paired speed, solve-rate, and token-cost effects with 95% confidence intervals"
        >
          <RatioAxis left={speedLeft} width={ratioWidth} title="Speed ratio ρS" />
          <SolveAxis left={solveLeft} width={solveWidth} />
          <RatioAxis left={costLeft} width={costWidth} title="Cost ratio ρC" />
          <text x={labelX} y={12} className="forest-heading">Intervention</text>
          <line x1={labelX} x2={width - labelX} y1={43} y2={43} stroke="var(--color-rule)" />
          <RatioScale left={speedLeft} top={top} width={ratioWidth} height={items.length * rowHeight} />
          <SolveScale left={solveLeft} top={top} width={solveWidth} height={items.length * rowHeight} />
          <RatioScale left={costLeft} top={top} width={costWidth} height={items.length * rowHeight} />
          {items.map((entry, index) => {
            const y = top + index * rowHeight + rowHeight / 2;
            const [solve, solveLow, solveHigh] = solveNumbers(entry.solve_delta);
            return (
              <g key={entry.id}>
                {index % 2 === 0 && <rect x={8} y={top + index * rowHeight} width={width - 16} height={rowHeight} fill="#ffffff" fillOpacity={0.58} />}
                <text x={labelX} y={y - 2} className="forest-label">
                  {SHORT_LABELS[entry.id] ?? entry.intervention}
                  <title>{entry.scope}</title>
                </text>
                <text x={labelX} y={y + 13} className="forest-subtitle">
                  {entry.comparisons} paired {entry.comparisons === 1 ? "comparison" : "comparisons"}
                </text>
                <EffectPoint entry={entry} code={entry.verdict_rsc[1]} value={entry.speed_ratio_num} low={entry.speed_ci_low} high={entry.speed_ci_high} x={speedLeft + ratioWidth / 2} y={y} scale={speedScale} format={formatRatio} neutral={1} />
                <EffectPoint entry={entry} code={entry.verdict_rsc[0]} value={solve} low={solveLow} high={solveHigh} x={solveLeft + solveWidth / 2} y={y} scale={solveScale} format={formatSolve} neutral={0} />
                <EffectPoint entry={entry} code={entry.verdict_rsc[2]} value={entry.cost_ratio_num} low={entry.cost_ci_low} high={entry.cost_ci_high} x={costLeft + costWidth / 2} y={y} scale={costScale} format={formatRatio} neutral={1} />
              </g>
            );
          })}
        </svg>
      </div>
      <figcaption className="figure-caption">
        Filled circles mark statistically different outcomes, diamonds mark equivalence, and open circles mark inconclusive outcomes.
        Shaded bands mark ±1.2× or ±10-point equivalence. Ratios above 1× and positive solve-rate changes favor the intervention;
        cost uses w = (1, 0.1, 1). Select <strong>Exact values</strong> for scopes, intervals, and notes.
      </figcaption>
    </figure>
  );
}
