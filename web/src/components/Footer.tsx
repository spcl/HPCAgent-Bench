// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import type { PaperMeta } from "../types/leaderboard";

export function Footer({ paper }: { paper: PaperMeta }) {
  return (
    <footer className="border-t border-rule bg-surface py-7">
      <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-3 px-5 text-sm text-stone-500 sm:flex-row sm:px-8">
        <div>
          <a href="./" className="inline-flex min-h-7 items-center font-bold text-ink hover:text-accent">HPCAgent-Bench</a> · Scalable Parallel Computing Lab
          (SPCL), ETH Zurich · {paper.license} · Contact:{" "}
          <a
            href="https://www.budanaz.com/"
            target="_blank"
            rel="noreferrer"
            className="inline-flex min-h-7 items-center underline decoration-stone-300 underline-offset-4 hover:text-ink"
          >
            Yakup Koray Budanaz
          </a>
        </div>
        <div className="flex flex-wrap items-center justify-center gap-5 font-mono-num">
          <a href={paper.docs_url} className="inline-flex min-h-7 items-center hover:text-ink">
            Documentation
          </a>
          <a href={paper.arxiv_url} target="_blank" rel="noreferrer" className="inline-flex min-h-7 items-center hover:text-ink">
            arXiv:{paper.arxiv_id}
          </a>
          <a href={paper.pypi_url} target="_blank" rel="noreferrer" className="inline-flex min-h-7 items-center hover:text-ink">
            PyPI
          </a>
          <a href={paper.repo_url} target="_blank" rel="noreferrer" className="inline-flex min-h-7 items-center hover:text-ink">
            GitHub
          </a>
        </div>
      </div>
    </footer>
  );
}
