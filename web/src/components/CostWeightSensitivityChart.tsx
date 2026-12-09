// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { useState } from "react";
import {
  CartesianGrid,
  ErrorBar,
  LabelList,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from "recharts";
import { COST_WEIGHT_SENSITIVITY } from "../content";

const CARDS = [
  { id: "effective", name: "Effective", weight: "(1, 0, 1)" },
  { id: "billed", name: "Billed", weight: "(1, 0.1, 1)" },
  { id: "total", name: "Total", weight: "(1, 1, 1)" },
] as const;

export function CostWeightSensitivityChart() {
  const [seriesId, setSeriesId] = useState(COST_WEIGHT_SENSITIVITY[0].id);
  const series = COST_WEIGHT_SENSITIVITY.find((item) => item.id === seriesId) ?? COST_WEIGHT_SENSITIVITY[0];
  const rows = CARDS.map((card) => {
    const point = series[card.id];
    return {
      ...card,
      ratio: point.ratio,
      error: [point.ratio - point.low, point.high - point.ratio],
      label: `${point.ratio.toFixed(2)}×`,
      low: point.low,
      high: point.high,
    };
  });

  return (
    <figure className="cost-sensitivity">
      <div role="group" aria-label="Cost sensitivity intervention" className="cost-series-selector">
        {COST_WEIGHT_SENSITIVITY.map((item) => (
          <button
            key={item.id}
            type="button"
            aria-pressed={series.id === item.id}
            onClick={() => setSeriesId(item.id)}
          >
            <span className="cost-series-mark" style={{ backgroundColor: "var(--color-accent)" }} aria-hidden="true" />
            <span>{item.label}</span>
            <small>{item.model}</small>
          </button>
        ))}
      </div>

      <div className="h-[290px] w-full" aria-hidden="true">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 28, right: 28, bottom: 8, left: 8 }} accessibilityLayer={false}>
            <CartesianGrid vertical={false} stroke="var(--color-rule)" />
            <XAxis
              dataKey="name"
              tickLine={false}
              axisLine={{ stroke: "var(--color-ink)" }}
              tick={{ fill: "var(--color-ink)", fontSize: 13 }}
            />
            <YAxis
              scale="log"
              domain={[0.45, 4.4]}
              ticks={[0.5, 1, 2, 4]}
              allowDataOverflow
              tickLine={false}
              axisLine={false}
              tick={{ fill: "var(--color-ink)", fontSize: 12 }}
              tickFormatter={(value: number) => `${value}×`}
              label={{
                value: "cost ratio ρC (log scale)",
                angle: -90,
                position: "insideLeft",
                fill: "var(--color-ink)",
                fontSize: 12,
              }}
            />
            <ReferenceLine y={1} stroke="var(--color-ink)" strokeDasharray="4 4" />
            <Line
              type="linear"
              dataKey="ratio"
              name={`${series.label} · ${series.model}`}
              stroke="var(--color-accent)"
              strokeWidth={2.5}
              dot={{ fill: "var(--color-accent)", stroke: "#ffffff", strokeWidth: 1.5, r: 5 }}
              isAnimationActive={false}
            >
              <ErrorBar dataKey="error" stroke="var(--color-accent)" strokeWidth={1.6} width={8} />
              <LabelList dataKey="label" position="top" fill="var(--color-ink)" fontSize={13} fontWeight={700} />
            </Line>
          </LineChart>
        </ResponsiveContainer>
      </div>

      <dl className="cost-point-values">
        {rows.map((row) => (
          <div key={row.id}>
            <dt>
              {row.name} <span>w = {row.weight}</span>
            </dt>
            <dd>
              <strong>{row.ratio.toFixed(2)}×</strong>
              <span>95% CI [{row.low.toFixed(2)}, {row.high.toFixed(2)}]</span>
            </dd>
          </div>
        ))}
      </dl>
      <figcaption className="figure-caption">
        Ratios above 1× favor the intervention. Points and exact values show how the conclusion changes with token
        accounting; whiskers show 95% sign-flip intervals. CPF uses retained first-run observations.
      </figcaption>
    </figure>
  );
}
