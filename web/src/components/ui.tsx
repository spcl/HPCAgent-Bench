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
  /** Alternating warm-stone band against white sections. */
  band?: boolean;
  /** Full analytical width (max-w-7xl) by default for tables and SVG plots. */
  wide?: boolean;
  children: ReactNode;
}) {
  return (
    <section id={id} className={`section-frame${band ? " band" : ""}`}>
      <div className="site-shell" style={wide ? undefined : { maxWidth: "64rem" }}>
        <div className="section-header">
          <div>
            {eyebrow && <span className="eyebrow">{eyebrow}</span>}
            <h2 className="section-title">{title}</h2>
            {lead && <p className="section-lead">{lead}</p>}
          </div>
          {aside && <div className="shrink-0">{aside}</div>}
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

export function CopyBlock({ title, text }: { title: string; text: string }) {
  const [status, setStatus] = useState<"idle" | "copied" | "failed">("idle");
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
    <div className="min-w-0 border border-rule bg-white">
      <div className="flex items-center justify-between gap-2 border-b border-rule bg-surface px-4 py-2">
        <h3 className="font-mono-num text-xs font-semibold tracking-wider text-ink uppercase">{title}</h3>
        <button
          type="button"
          onClick={copy}
          className="font-mono-num inline-flex min-h-8 items-center gap-1.5 border border-stone-300 bg-white px-2.5 py-1 text-xs font-medium text-stone-700 transition hover:border-ink hover:text-ink"
        >
          {status === "copied" ? <Check className="h-3.5 w-3.5 text-accent" /> : <Copy className="h-3.5 w-3.5" />}
          <span aria-live="polite">{status === "copied" ? "Copied" : status === "failed" ? "Copy failed · Retry" : "Copy"}</span>
        </button>
      </div>
      <pre
        tabIndex={0}
        role="region"
        aria-label={`${title} code`}
        className="font-mono-num overflow-x-auto bg-surface p-4 text-sm leading-relaxed text-ink"
      >
        {text}
      </pre>
    </div>
  );
}
