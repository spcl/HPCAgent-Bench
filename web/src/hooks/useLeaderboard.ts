// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { useEffect, useState } from "react";
import { ABLATIONS, MODELS, PAPER, TRACKS } from "../content";
import type { ExportBoard, ExportScore, LeaderboardData, ModelEntry, TrackMetrics } from "../types/leaderboard";

const MILLION = 1e6;
const toMillions = (tokens: number | null) => (tokens == null ? null : tokens / MILLION);
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;
const isNumber = (value: unknown) => typeof value === "number" && Number.isFinite(value);
const isNullableNumber = (value: unknown) => value === null || isNumber(value);
const isString = (value: unknown) => typeof value === "string";
const hasFields = (record: Record<string, unknown>, fields: string[], valid: (value: unknown) => boolean) =>
  fields.every((field) => valid(record[field]));

function validKernel(value: unknown): boolean {
  return isRecord(value) && isString(value.kernel) && isNumber(value.speedup) && typeof value.solved === "boolean";
}

function validScore(value: unknown): boolean {
  return (
    isRecord(value) &&
    hasFields(value, ["setup", "model", "condition", "track", "denominator"], isString) &&
    hasFields(value, ["kernels", "solved", "geomean", "ci_low", "ci_high", "median"], isNumber) &&
    hasFields(
      value,
      ["tokens_per_task", "fresh_input_per_task", "cached_input_per_task", "output_per_task"],
      isNullableNumber,
    ) &&
    Array.isArray(value.per_kernel) &&
    value.per_kernel.every(validKernel)
  );
}

/** Validate the JSON trust boundary before any component reads nested score fields. */
export function parseLeaderboard(value: unknown): ExportBoard {
  const valid =
    isRecord(value) &&
    value.schema_version === 2 &&
    hasFields(value, ["score_rule", "policy"], isString) &&
    isNumber(value.confidence) &&
    isRecord(value.cost) &&
    isString(value.cost.key) &&
    hasFields(value.cost, ["fresh_input", "cached_input", "output"], isNumber) &&
    Array.isArray(value.selections) &&
    value.selections.every(
      (selection) => isRecord(selection) && hasFields(selection, ["experiment", "language"], isString),
    ) &&
    Array.isArray(value.sources) &&
    value.sources.every(isString) &&
    Array.isArray(value.scores) &&
    value.scores.every(validScore);
  if (!valid) throw new Error("The score export does not have the expected schema version 2 structure.");
  return value as unknown as ExportBoard;
}

function trackMetrics(score: ExportScore): TrackMetrics {
  return {
    geomean_speedup: score.geomean,
    ci_low: score.ci_low,
    ci_high: score.ci_high,
    success_rate: score.kernels ? score.solved / score.kernels : 0,
    kernels: score.kernels,
    mean_t_in_m: toMillions(score.fresh_input_per_task),
    mean_t_cache_m: toMillions(score.cached_input_per_task),
    mean_t_out_m: toMillions(score.output_per_task),
    per_kernel: score.per_kernel,
  };
}

/** Group control setups (condition === "") into one row per model across all three tracks. */
export function modelsOf(board: ExportBoard): ModelEntry[] {
  const byModel = new Map<string, ExportScore[]>();
  for (const score of board.scores.filter((s) => s.condition === "")) {
    byModel.set(score.model, [...(byModel.get(score.model) ?? []), score]);
  }
  return [...byModel.entries()].map(([token, scores]) => {
    const meta = MODELS[token] ?? {
      name: token,
      provider: "",
      harness: "",
      params_label: "",
      color: "#1D2B36",
    };
    const tracks: Record<string, TrackMetrics> = {};
    for (const track of TRACKS) {
      const matching = scores.filter((score) => score.track === track.track);
      if (matching.length > 1) throw new Error(`The export has duplicate control scores for ${token} on ${track.name}.`);
      if (matching[0]) tracks[track.id] = trackMetrics(matching[0]);
    }
    const setups = scores.map((s) => s.setup).join(", ");
    return { ...meta, id: token, setup: setups, tracks };
  });
}

export function useLeaderboard() {
  const [data, setData] = useState<LeaderboardData | null>(null);
  useEffect(() => {
    let active = true;
    const fixed = { paper: PAPER, tracks: TRACKS, ablations: ABLATIONS };
    const fallback = (loadError: string): LeaderboardData => ({
      ...fixed,
      board: null,
      models: [],
      treatments: [],
      token_weights: { in: 1, cache: 0.1, out: 1 },
      loadError,
    });
    const load = async () => {
      try {
        const response = await fetch("./data/leaderboard.json");
        if (!response.ok) throw new Error(`The score export returned HTTP ${response.status}.`);
        const board = parseLeaderboard(await response.json());
        if (!active) return;
        const card = board.cost;
        setData({
          ...fixed,
          board,
          models: modelsOf(board),
          treatments: board.scores.filter((score) => score.condition !== ""),
          token_weights: { in: card.fresh_input, cache: card.cached_input, out: card.output },
          loadError: null,
        });
      } catch (error) {
        if (active) setData(fallback(error instanceof Error ? error.message : "The score export could not be read."));
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, []);
  return data;
}
