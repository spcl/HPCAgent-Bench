// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { ArrowUpRight, BookOpen, FileText, Github, Package } from "lucide-react";
import type { PaperMeta } from "../types/leaderboard";

const ANCHORS: [string, string][] = [
  ["#scores", "Scores"],
  ["#protocol", "Protocol"],
  ["#ablations", "Interventions"],
  ["#aa-study", "Variability"],
  ["#difficulty", "Agreement"],
  ["#quickstart", "Quickstart"],
];

export function Navbar({ paper }: { paper: PaperMeta }) {
  return (
    <header className="sticky top-0 z-40 border-b border-rule bg-white/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-y-1 px-4 py-2.5 sm:px-8">
        <div className="flex min-h-8 items-center gap-2.5 whitespace-nowrap">
          <a href="./" className="flex min-h-8 items-center text-sm font-bold tracking-tight text-ink sm:text-base">
            HPCAgent-Bench
          </a>
          <a
            href="https://spcl.inf.ethz.ch/"
            target="_blank"
            rel="noreferrer"
            aria-label="SPCL website (opens in a new tab)"
            className="font-mono-num hidden min-h-8 items-center border-l border-stone-300 pl-2.5 text-[11px] text-stone-500 hover:text-accent hover:underline lg:inline-flex"
          >
            SPCL
          </a>
        </div>
        <nav aria-label="Primary" className="flex flex-wrap items-center gap-3 text-xs font-medium text-stone-600 sm:gap-4">
          {ANCHORS.map(([href, label]) => (
            <a key={href} href={href} className="hidden min-h-8 items-center transition hover:text-ink md:inline-flex">
              {label}
            </a>
          ))}
          <div className="flex items-center gap-3 md:border-l md:border-stone-200 md:pl-4">
            <a
              href={paper.arxiv_url}
              target="_blank"
              rel="noreferrer"
              aria-label={`arXiv:${paper.arxiv_id}`}
              className="font-mono-num inline-flex min-h-8 items-center gap-1 font-semibold text-accent transition hover:underline"
            >
              <FileText className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">arXiv:{paper.arxiv_id}</span>
            </a>
            <a
              href={paper.pypi_url}
              target="_blank"
              rel="noreferrer"
              aria-label="PyPI"
              className="inline-flex min-h-8 min-w-6 items-center justify-center gap-1 text-stone-700 transition hover:text-ink"
            >
              <Package className="h-4 w-4" aria-hidden="true" />
              <span className="hidden sm:inline">PyPI</span>
            </a>
            <a
              href={paper.repo_url}
              target="_blank"
              rel="noreferrer"
              aria-label="GitHub"
              className="inline-flex min-h-8 min-w-6 items-center justify-center gap-1 text-stone-700 transition hover:text-ink"
            >
              <Github className="h-4 w-4" aria-hidden="true" />
              <span className="hidden sm:inline">GitHub</span>
            </a>
            <a
              href={paper.docs_url}
              className="font-mono-num inline-flex min-h-8 items-center gap-1 rounded border border-accent bg-accent px-2.5 py-1 text-[11px] font-semibold text-white transition hover:border-accent-dark hover:bg-accent-dark"
            >
              <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
              Docs
              <ArrowUpRight className="h-3 w-3" aria-hidden="true" />
            </a>
          </div>
        </nav>
      </div>
      <nav
        aria-label="Section jumps"
        className="data-scroll mobile-section-nav flex items-center gap-4 overflow-x-auto border-t border-stone-100 bg-surface px-4 font-mono-num text-xs text-stone-600 md:hidden"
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
