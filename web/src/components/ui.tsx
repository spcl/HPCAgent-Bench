// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Shared layout primitives: Section frame, CopyBlock, ArrowLink.
import { ArrowUpRight, Check, Copy } from "lucide-react";
import { type ReactNode, useState } from "react";

export function Section({
  id,
  eyebrow,
  title,
  lead,
  aside,
  band = false,
  wide = true,
  children,
}: {
  id?: string;
  eyebrow?: string;
  title: string;
  lead?: ReactNode;
  aside?: ReactNode;
  /** Alternating warm-cream band against paper sections. */
  band?: boolean;
  /** Full analytical width (max-w-7xl) by default for tables and SVG plots. */
  wide?: boolean;
  children: ReactNode;
}) {
  return (
    <section id={id} className={`section-frame${band ? " band" : ""}`}>
      <div className={`site-shell${wide ? "" : " narrow"}`}>
        <div className="section-header">
          <div>
            {eyebrow && <span className="eyebrow">{eyebrow}</span>}
            <h2 className="section-title">{title}</h2>
            {lead && <p className="section-lead">{lead}</p>}
          </div>
          {aside && <div className="min-w-0 max-w-full shrink-0">{aside}</div>}
        </div>
        {children}
      </div>
    </section>
  );
}

export function ArrowLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a
      href={href}
      className="inline-flex min-h-7 items-center gap-1 text-sm font-semibold text-accent hover:underline"
    >
      {children}
      <ArrowUpRight className="h-3.5 w-3.5" />
    </a>
  );
}

export function CopyBlock({ title, text, language }: { title: string; text: string; language: "bash" | "bibtex" | "yaml" }) {
  const [status, setStatus] = useState<"idle" | "copied" | "failed">("idle");
  const statusLabel = status === "copied" ? "Copied" : status === "failed" ? "Copy failed · Retry" : "Copy";
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setStatus("copied");
      setTimeout(() => setStatus("idle"), 1800);
    } catch {
      setStatus("failed");
    }
  };
  return (
    <div className={`copy-block copy-block-${language} min-w-0 overflow-hidden rounded border border-rule bg-white`}>
      <div className="copy-block-header flex items-center justify-between gap-2 border-b border-rule bg-surface px-4 py-2">
        <div className="flex min-w-0 items-center gap-2.5">
          <h3 className="font-mono-num text-xs font-semibold tracking-wider text-ink uppercase">{title}</h3>
          <span className="copy-language">{language === "bash" ? "Bash" : language === "yaml" ? "YAML" : "BibTeX"}</span>
        </div>
        <button
          type="button"
          onClick={copy}
          aria-label={`${statusLabel} · ${title} ${language} code`}
          className="font-mono-num inline-flex min-h-7 shrink-0 items-center gap-1.5 rounded border border-stone-300 bg-white px-2.5 py-1 text-xs font-medium text-stone-700 transition hover:border-accent hover:text-accent"
        >
          {status === "copied" ? <Check className="h-3.5 w-3.5 text-accent" /> : <Copy className="h-3.5 w-3.5" />}
          <span aria-live="polite">{statusLabel}</span>
        </button>
      </div>
      <pre
        tabIndex={0}
        role="region"
        aria-label={`${title} ${language} code`}
        className="copy-code font-mono-num overflow-x-auto p-4 text-[0.82rem] leading-relaxed text-ink"
      >
        {text}
      </pre>
    </div>
  );
}
