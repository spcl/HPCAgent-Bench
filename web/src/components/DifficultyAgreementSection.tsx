// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import type { TrackMeta } from "../types/leaderboard";
import { Section } from "./ui";

function CorrelationBar({ t }: { t: TrackMeta }) {
  const left = t.rank_corr_low * 100;
  const width = (t.rank_corr_high - t.rank_corr_low) * 100;
  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
        <span className="font-mono-num font-bold" style={{ color: t.accent_hex }}>
          {t.short_name} · {t.name}
        </span>
        <span className="font-mono-num text-sm font-semibold text-ink">
          r_s = {t.rank_corr_low.toFixed(2)} – {t.rank_corr_high.toFixed(2)}
        </span>
      </div>
      <div className="relative mt-2 h-4 w-full border border-rule bg-stone-100" aria-hidden="true">
        <div
          className="absolute top-0 h-full"
          style={{ left: `${left}%`, width: `${width}%`, backgroundColor: t.accent_hex }}
        />
      </div>
    </div>
  );
}

export function DifficultyAgreementSection({ tracks }: { tracks: TrackMeta[] }) {
  return (
    <Section
      id="difficulty"
      band
      eyebrow="Cross-Track Agreement · Section 4.3"
      title="How similarly do models rank kernel difficulty?"
      lead="Pairwise Spearman rank-correlation ranges between models: strongest on LLR, weaker on Scientific Computing, and most variable on Machine Learning."
      wide={false}
    >
      <figure className="mx-auto mt-6 max-w-3xl rounded border border-rule bg-white p-5 shadow-[0_1px_2px_rgb(23_33_43/4%)] sm:p-6">
        <div className="space-y-4">
          {tracks.map((t) => (
            <CorrelationBar key={t.id} t={t} />
          ))}
        </div>
        <div className="font-mono-num mt-4 flex justify-between gap-3 border-t border-rule pt-3 text-xs text-stone-600" aria-hidden="true">
          <span>0.00 · different ordering</span>
          <span>1.00 · same ordering</span>
        </div>
      </figure>
    </Section>
  );
}
