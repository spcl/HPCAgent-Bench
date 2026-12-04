// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Shared layout primitives: Section frame, ScrollReveal, CopyBlock, ArrowLink.
import { ArrowUpRight, Check, Copy } from "lucide-react";
import { type ReactNode, useEffect, useRef, useState } from "react";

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
  /** Alternating cool-slate band against white sections. */
  band?: boolean;
  /** Full analytical width (max-w-7xl) by default for tables and SVG plots. */
  wide?: boolean;
  children: ReactNode;
}) {
  return (
    <section id={id} className={band ? "border-y border-rule bg-surface" : "bg-white"}>
      <div className={`mx-auto ${wide ? "max-w-7xl" : "max-w-5xl"} px-5 py-12 sm:px-8 sm:py-14`}>
        <div className="flex flex-col justify-between gap-3 border-b border-rule pb-4 sm:flex-row sm:items-end">
          <div>
            {eyebrow && (
              <p className="font-mono-num text-[11px] font-semibold tracking-[0.14em] text-cobalt uppercase">
                {eyebrow}
              </p>
            )}
            <h2 className="mt-1 text-2xl font-bold tracking-tight text-ink sm:text-3xl">{title}</h2>
            {lead && <p className="mt-1.5 max-w-3xl text-sm leading-relaxed text-slate-600 sm:text-base">{lead}</p>}
          </div>
          {aside && <div className="shrink-0">{aside}</div>}
        </div>
        {children}
      </div>
    </section>
  );
}

/** Blend-in scroll reveal powered by IntersectionObserver. */
export function ScrollReveal({
  children,
  className = "",
  delayMs = 0,
}: {
  children: ReactNode;
  className?: string;
  delayMs?: number;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el || typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setVisible(true);
          observer.disconnect();
        }
      },
      { rootMargin: "0px 0px -6% 0px", threshold: 0.06 }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return (
    <div
      ref={ref}
      style={delayMs ? { transitionDelay: `${delayMs}ms` } : undefined}
      className={`reveal-step ${visible ? "is-visible" : ""} ${className}`}
    >
      {children}
    </div>
  );
}

export function ArrowLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a
      href={href}
      className="font-mono-num inline-flex items-center gap-1 text-xs font-semibold text-cobalt hover:underline"
    >
      {children}
      <ArrowUpRight className="h-3.5 w-3.5" />
    </a>
  );
}

export function CopyBlock({ title, text }: { title: string; text: string }) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    void navigator.clipboard.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    });
  };
  return (
    <div className="border border-rule bg-white">
      <div className="flex items-center justify-between gap-2 border-b border-rule bg-surface px-4 py-2">
        <h3 className="font-mono-num text-[11px] font-semibold tracking-wider text-slate-800 uppercase">{title}</h3>
        <button
          type="button"
          onClick={copy}
          className="font-mono-num inline-flex items-center gap-1.5 border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 transition hover:border-ink hover:text-ink"
        >
          {copied ? <Check className="h-3.5 w-3.5 text-emerald-700" /> : <Copy className="h-3.5 w-3.5" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="font-mono-num overflow-x-auto bg-[#0b1120] p-4 text-[11.5px] leading-relaxed text-slate-100">
        {text}
      </pre>
    </div>
  );
}
