// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { ArrowUpRight, BookOpen, Github } from "lucide-react";
import type { PaperMeta } from "../types/leaderboard";

const ANCHORS: [string, string][] = [
  ["#protocol", "Protocol"],
  ["#scores", "Agent scores"],
  ["#ablations", "Interventions"],
  ["#aa-study", "Variability"],
  ["#difficulty", "Transfer"],
];

export function Navbar({ paper }: { paper: PaperMeta }) {
  return (
    <header className="sticky top-0 z-40 border-b border-rule bg-white/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-y-1 px-4 py-2.5 sm:px-8">
        <a href="#" aria-label="HPCAgent-Bench home" className="flex min-h-8 items-center gap-2.5 whitespace-nowrap">
          <span className="font-mono-num text-sm font-bold tracking-tight text-ink sm:text-base">HPCAgent-Bench</span>
          <span className="font-mono-num hidden border-l border-slate-300 pl-2.5 text-[11px] text-slate-500 lg:inline">
            SPCL · ETH ZURICH
          </span>
        </a>
        <nav aria-label="Primary" className="flex flex-wrap items-center gap-3 text-xs font-medium text-slate-600 sm:gap-5">
          {ANCHORS.map(([href, label]) => (
            <a key={href} href={href} className="hidden min-h-8 items-center transition hover:text-ink md:inline-flex">
              {label}
            </a>
          ))}
          <a
            href={paper.arxiv_url}
            target="_blank"
            rel="noreferrer"
            className="font-mono-num hidden min-h-8 items-center font-semibold text-cobalt transition hover:underline sm:inline-flex"
          >
            arXiv:{paper.arxiv_id}
          </a>
          <a
            href={paper.docs_url}
            className="font-mono-num inline-flex min-h-8 items-center gap-1 border border-ink bg-ink px-2.5 py-1 text-[11px] font-semibold text-white transition hover:border-cobalt hover:bg-cobalt"
          >
            <BookOpen className="h-3.5 w-3.5" />
            Docs
            <ArrowUpRight className="h-3 w-3" />
          </a>
          <a
            href={paper.repo_url}
            target="_blank"
            rel="noreferrer"
            aria-label="GitHub"
            className="inline-flex min-h-8 min-w-6 items-center justify-center gap-1 text-slate-700 transition hover:text-ink"
          >
            <Github className="h-4 w-4" />
            <span className="hidden sm:inline">GitHub</span>
          </a>
        </nav>
      </div>
      <nav
        aria-label="Section jumps"
        className="data-scroll flex items-center gap-4 overflow-x-auto border-t border-slate-100 bg-surface px-4 py-1.5 font-mono-num text-xs text-slate-600 md:hidden"
      >
        {ANCHORS.map(([href, label]) => (
          <a key={href} href={href} className="inline-flex min-h-7 shrink-0 items-center font-medium hover:text-ink">
            {href === "#scores" ? "Scores" : label}
          </a>
        ))}
      </nav>
    </header>
  );
}
