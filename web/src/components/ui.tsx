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

type CodeLanguage = "bash" | "bibtex" | "yaml";

function renderYamlValue(value: string): ReactNode {
  const parts: ReactNode[] = [];
  let rest = value;
  let key = 0;

  // Split trailing inline comment outside quotes.
  let comment = "";
  const commentMatch = rest.match(/^([^#'"]*(?:'[^']*'|"[^"]*")*[^#'"]*)(\s+#.*)$/);
  if (commentMatch) {
    rest = commentMatch[1];
    comment = commentMatch[2];
  }

  const trimmed = rest.trim();
  const leading = rest.slice(0, rest.length - rest.trimStart().length);
  if (leading) parts.push(leading);

  if (trimmed === "{}" || trimmed === "[]") {
    parts.push(<span key={key++} className="tok-punct">{trimmed}</span>);
  } else if (/^\[.*\]$/.test(trimmed)) {
    parts.push(<span key={key++} className="tok-punct">[</span>);
    const inner = trimmed.slice(1, -1).split(",");
    inner.forEach((item, index) => {
      if (index > 0) parts.push(<span key={key++} className="tok-punct">, </span>);
      parts.push(<span key={key++} className="tok-string">{item.trim()}</span>);
    });
    parts.push(<span key={key++} className="tok-punct">]</span>);
  } else if (/^(?:true|false|null|\d+(?:\.\d+)?)$/.test(trimmed)) {
    parts.push(<span key={key++} className="tok-number">{trimmed}</span>);
  } else if (trimmed) {
    parts.push(<span key={key++} className="tok-string">{trimmed}</span>);
  }

  if (comment) {
    parts.push(<span key={key++} className="tok-comment">{comment}</span>);
  }
  return parts;
}

function renderYamlLine(line: string): ReactNode {
  if (/^\s*#/.test(line)) return <span className="tok-comment">{line}</span>;
  const match = line.match(/^(\s*)([A-Za-z0-9_.-]+)(:)(.*)$/);
  if (!match) return line;
  const [, indent, name, colon, rest] = match;
  return (
    <>
      {indent}
      <span className="tok-key">{name}</span>
      <span className="tok-punct">{colon}</span>
      {renderYamlValue(rest)}
    </>
  );
}

function renderBashLine(line: string): ReactNode {
  if (/^\s*#/.test(line)) return <span className="tok-comment">{line}</span>;
  let code = line;
  let comment = "";
  const commentMatch = line.match(/^([^#'"]*(?:'[^']*'|"[^"]*")*[^#'"]*)(\s+#.*)$/);
  if (commentMatch) {
    code = commentMatch[1];
    comment = commentMatch[2];
  }

  const tokens: ReactNode[] = [];
  let key = 0;
  let seenCommand = false;
  const pattern = /'[^']*'|"[^"]*"|<[^>\s]+>|[A-Z_][A-Z0-9_]*=[^\s]+|--?[A-Za-z0-9_-]+|\S+|\s+/g;
  for (const match of code.matchAll(pattern)) {
    const tok = match[0];
    if (/^\s+$/.test(tok)) {
      tokens.push(tok);
    } else if (/^['"]/.test(tok)) {
      tokens.push(<span key={key++} className="tok-string">{tok}</span>);
    } else if (/^<[^>\s]+>$/.test(tok)) {
      tokens.push(<span key={key++} className="tok-number">{tok}</span>);
    } else if (/^[A-Z_][A-Z0-9_]*=/.test(tok)) {
      const eq = tok.indexOf("=");
      tokens.push(
        <span key={key++}>
          <span className="tok-key">{tok.slice(0, eq)}</span>
          <span className="tok-punct">=</span>
          <span className="tok-string">{tok.slice(eq + 1)}</span>
        </span>,
      );
    } else if (!seenCommand) {
      seenCommand = true;
      tokens.push(<span key={key++} className="tok-cmd">{tok}</span>);
    } else if (/^--?[A-Za-z0-9_-]+$/.test(tok)) {
      tokens.push(<span key={key++} className="tok-flag">{tok}</span>);
    } else {
      tokens.push(tok);
    }
  }
  if (comment) tokens.push(<span key={key++} className="tok-comment">{comment}</span>);
  return tokens;
}

function renderBibtexLine(line: string): ReactNode {
  const entry = line.match(/^(@[a-zA-Z]+)(\{)([^,]+)(,)$/);
  if (entry) {
    return (
      <>
        <span className="tok-cmd">{entry[1]}</span>
        <span className="tok-punct">{entry[2]}</span>
        <span className="tok-number">{entry[3]}</span>
        <span className="tok-punct">{entry[4]}</span>
      </>
    );
  }
  const field = line.match(/^(\s*)([a-zA-Z]+)(=)(\{)(.*)(\})(,?)$/);
  if (field) {
    return (
      <>
        {field[1]}
        <span className="tok-key">{field[2]}</span>
        <span className="tok-punct">{field[3]}{field[4]}</span>
        <span className="tok-string">{field[5]}</span>
        <span className="tok-punct">{field[6]}{field[7]}</span>
      </>
    );
  }
  if (/^\s*\}\s*$/.test(line)) return <span className="tok-punct">{line}</span>;
  return line;
}

function highlightCode(text: string, language: CodeLanguage): ReactNode {
  const lines = text.split("\n");
  return lines.map((line, index) => (
    <span key={index}>
      {language === "yaml"
        ? renderYamlLine(line)
        : language === "bash"
          ? renderBashLine(line)
          : renderBibtexLine(line)}
      {index < lines.length - 1 ? "\n" : ""}
    </span>
  ));
}

export function CopyBlock({ title, text, language }: { title: string; text: string; language: CodeLanguage }) {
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
        <code>{highlightCode(text, language)}</code>
      </pre>
    </div>
  );
}
