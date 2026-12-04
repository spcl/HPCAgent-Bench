// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { ArrowUpRight, BookOpen, Github } from "lucide-react";
import type { PaperMeta } from "../types/leaderboard";

const ANCHORS: [string, string][] = [
  ["#scores", "Scores"],
  ["#protocol", "Efficacy Protocol"],
  ["#ablations", "Ablations"],
  ["#aa-study", "A/A Study"],
  ["#report", "Reporting"],
];

export function Navbar({ paper }: { paper: PaperMeta }) {
  return (
    <header className="sticky top-0 z-40 border-b border-rule bg-white/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-2.5 sm:px-8">
        <a href="#" className="flex items-center gap-2.5">
          <svg viewBox="0 0 24 24" className="h-6 w-6 shrink-0" aria-hidden="true">
            <rect width="24" height="24" fill="#0a0e17" />
            <path d="M5 6h3v5h4V6h3v12h-3v-4.5H8V18H5V6Z" fill="#ffffff" />
            <rect x="17" y="6" width="2.5" height="12" fill="#38bdf8" />
          </svg>
          <span className="font-mono-num text-sm font-bold tracking-tight text-ink sm:text-base">
            HPCAgent-Bench
          </span>
          <span className="font-mono-num hidden border-l border-slate-300 pl-2.5 text-[11px] text-slate-500 lg:inline">
            SPCL · ETH ZURICH
          </span>
        </a>
        <nav aria-label="Primary" className="flex items-center gap-4 text-xs font-medium text-slate-600 sm:gap-5">
          {ANCHORS.map(([href, label]) => (
            <a key={href} href={href} className="hidden transition hover:text-ink md:inline">
              {label}
            </a>
          ))}
          <a
            href={paper.arxiv_url}
            target="_blank"
            rel="noreferrer"
            className="font-mono-num font-semibold text-cobalt transition hover:underline"
          >
            arXiv:{paper.arxiv_id}
          </a>
          <a
            href={paper.docs_url}
            className="font-mono-num inline-flex items-center gap-1 border border-ink bg-ink px-2.5 py-1 text-[11px] font-semibold text-white transition hover:border-cobalt hover:bg-cobalt"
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
            className="inline-flex items-center gap-1 text-slate-700 transition hover:text-ink"
          >
            <Github className="h-4 w-4" />
            <span className="hidden sm:inline">GitHub</span>
          </a>
        </nav>
      </div>
      {/* Mobile jump links */}
      <nav
        aria-label="Section jumps"
        className="data-scroll flex items-center gap-4 overflow-x-auto border-t border-slate-100 bg-surface px-5 py-1.5 font-mono-num text-[11px] text-slate-600 md:hidden"
      >
        {ANCHORS.map(([href, label]) => (
          <a key={href} href={href} className="shrink-0 font-medium hover:text-ink">
            {label}
          </a>
        ))}
      </nav>
    </header>
  );
}
