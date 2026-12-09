// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import {
  CartesianGrid,
  Cell,
  ErrorBar,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Symbols,
  Tooltip,
  XAxis,
  YAxis,
  type ScatterShapeProps,
  type TooltipContentProps,
} from "recharts";
import type { LeaderboardData, ModelEntry, TokenWeights, TrackMeta } from "../types/leaderboard";
import { weightedTokens } from "../types/leaderboard";

const SPEED_TICKS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32];
const POINT_SHAPES = ["circle", "triangle", "square"] as const;

interface ScoreRow {
  modelId: string;
  modelName: string;
  color: string;
  speedup: number;
  interval: [number, number];
  error: [number, number];
  label: string;
  solved: number;
  kernels: number;
  cost: number | null;
}

function ModelPointShape(props: ScatterShapeProps) {
  return <Symbols {...props} type={POINT_SHAPES[props.index % POINT_SHAPES.length]} />;
}

function formatSpeedup(value: number) {
  return `${value >= 10 ? value.toFixed(1) : value.toFixed(2)}×`;
}

function formatTokens(millions: number | null) {
  if (millions == null) return "Not recorded";
  return millions >= 1 ? `${millions.toFixed(2)}M` : `${Math.round(millions * 1000)}K`;
}

function ScoreTooltip({ active, payload, confidence }: TooltipContentProps & { confidence: number }) {
  if (!active) return null;
  const row = payload[0]?.payload as ScoreRow | undefined;
  if (!row) return null;
  return (
    <div className="chart-tooltip" role="status">
      <strong>{row.modelName}</strong>
      <dl>
        <div>
          <dt>Score</dt>
          <dd>{formatSpeedup(row.speedup)}</dd>
        </div>
        <div>
          <dt>{confidence}% CI</dt>
          <dd>
            [{formatSpeedup(row.interval[0])}, {formatSpeedup(row.interval[1])}]
          </dd>
        </div>
        <div>
          <dt>Solved</dt>
          <dd>
            {row.solved}/{row.kernels}
          </dd>
        </div>
        <div>
          <dt>Weighted tokens</dt>
          <dd>{formatTokens(row.cost)}</dd>
        </div>
      </dl>
    </div>
  );
}

export function speedDomain(intervals: [number, number][]) {
  const top = Math.max(2, ...intervals.map((interval) => interval[1]));
  const bottom = Math.min(1, ...intervals.map((interval) => interval[0]));
  const yMax = top * 1.18;
  const yMin = Math.max(Number.EPSILON, bottom * 0.82);
  const ticks = SPEED_TICKS.filter((tick) => tick >= yMin && tick <= yMax);
  return { yMin, yMax, ticks };
}

export function chartRows(models: ModelEntry[], trackId: string, weights: TokenWeights): ScoreRow[] {
  return models.flatMap<ScoreRow>((model) => {
    const score = model.tracks[trackId];
    if (!score || score.geomean_speedup == null) return [];
    const low = score.ci_low ?? score.geomean_speedup;
    const high = score.ci_high ?? score.geomean_speedup;
    return [
      {
        modelId: model.id,
        modelName: model.name,
        color: model.color,
        speedup: score.geomean_speedup,
        interval: [low, high],
        error: [score.geomean_speedup - low, high - score.geomean_speedup],
        label: formatSpeedup(score.geomean_speedup),
        solved: Math.round(score.success_rate * score.kernels),
        kernels: score.kernels,
        cost: weightedTokens(score, weights),
      },
    ];
  });
}

function TrackChart({ track, rows, confidence }: { track: TrackMeta; rows: ScoreRow[]; confidence: number }) {
  const { yMin, yMax, ticks } = speedDomain(rows.map((row) => row.interval));
  const counts = [...new Set(rows.map((row) => row.kernels))];
  const coverage = counts.length === 0
    ? "No exported scores"
    : counts.length === 1
      ? `${counts[0]} observed kernels per agent`
      : `${Math.min(...counts)}–${Math.max(...counts)} observed kernels per agent`;
  return (
    <figure className="score-chart">
      <figcaption>
        <span className="track-code" style={{ color: track.accent_hex }}>{track.short_name}</span>
        <span>{track.name}</span>
        <small>{coverage}</small>
      </figcaption>
      <div className="h-[240px] w-full" role="img" aria-label={`${track.name} agent scores and confidence intervals`}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart data={rows} margin={{ top: 30, right: 18, bottom: 4, left: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--color-rule)" />
            <XAxis
              dataKey="modelId"
              type="category"
              allowDuplicatedCategory={false}
              tickFormatter={(id: string) => rows.find((row) => row.modelId === id)?.modelName ?? id}
              axisLine={{ stroke: "var(--color-ink)" }}
              tickLine={false}
              tick={{ fill: "var(--color-ink)", fontSize: 12 }}
              padding={{ left: 28, right: 28 }}
            />
            <YAxis
              type="number"
              scale="log"
              domain={[yMin, yMax]}
              ticks={ticks}
              allowDataOverflow
              tickLine={false}
              axisLine={false}
              width={42}
              tick={{ fill: "var(--color-ink)", fontSize: 11 }}
              tickFormatter={(value: number) => `${value}×`}
            />
            <Tooltip
              content={(props) => <ScoreTooltip {...props} confidence={confidence} />}
              cursor={{ stroke: "var(--color-rule)", strokeDasharray: "3 3" }}
            />
            <ReferenceLine y={1} stroke="var(--color-ink)" strokeDasharray="4 4" />
            <Scatter dataKey="speedup" name="Geometric-mean speedup" shape={ModelPointShape} isAnimationActive={false}>
              {rows.map((row) => (
                <Cell key={row.modelName} fill={row.color} stroke="#ffffff" strokeWidth={1.5} r={6} />
              ))}
              <ErrorBar dataKey="error" direction="y" width={7} stroke="var(--color-ink)" strokeWidth={1.4} />
              <LabelList dataKey="label" position="top" fill="var(--color-ink)" fontSize={11} fontWeight={650} />
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <dl className="score-values">
        {rows.map((row) => (
          <div key={row.modelName}>
            <dt>{row.modelName}</dt>
            <dd>
              {row.solved}/{row.kernels} solved · {formatTokens(row.cost)} tokens
            </dd>
          </div>
        ))}
      </dl>
    </figure>
  );
}

export function AgentScoreCharts({
  data,
  weights,
  weightLabel,
}: {
  data: LeaderboardData;
  weights: TokenWeights;
  weightLabel: string;
}) {
  const confidence = Math.round((data.board?.confidence ?? 0.95) * 100);
  return (
    <div className="mt-6">
      <div className="grid gap-5 lg:grid-cols-3">
        {data.tracks.map((track) => (
          <TrackChart
            key={track.id}
            track={track}
            rows={chartRows(data.models, track.id, weights)}
            confidence={confidence}
          />
        ))}
      </div>
      <p className="figure-caption">
        Points show geometric-mean speedup on a logarithmic axis; whiskers show {confidence}% bootstrap intervals.
        The dashed line marks the baseline.{" "}
        {data.board?.policy === "solved" ? "Only verified tasks enter the score." : "Failed tasks count at 1×."}{" "}
        Visible costs use w = {weightLabel}. Select <strong>Score table</strong> for all intervals, solve counts, and token components.
      </p>
    </div>
  );
}
