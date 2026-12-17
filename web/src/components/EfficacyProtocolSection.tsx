// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { Coins, FlaskConical, ListChecks, Repeat2 } from "lucide-react";
import { ArrowLink, Section } from "./ui";

const STEPS = [
  {
    icon: Repeat2,
    title: "Run enough samples",
    detail: "Power the study for the effect you claim.",
  },
  {
    icon: FlaskConical,
    title: "Run paired tests",
    detail: "McNemar for solve rate; sign-flip randomization for speed and cost.",
  },
  {
    icon: ListChecks,
    title: "Predeclare every comparison",
    detail: "BH at 5% FDR for difference; TOST for equivalence; separate families.",
  },
  {
    icon: Coins,
    title: "Report token consumption",
    detail: "Publish fresh, cached, and output tokens with explicit weights.",
  },
];

const METHODS = [
  {
    name: "Exact McNemar",
    use: "Solved / unsolved",
    summary: "Disagreements on matched kernels form an exact binomial test while concordant kernels stay in the denominator.",
    href: "https://pmc.ncbi.nlm.nih.gov/articles/PMC3716987/",
    source: "Method paper",
  },
  {
    name: "Sign-flip randomization",
    use: "Paired speed & cost ratios",
    summary: "Flips per-kernel log-ratio signs to test the geometric mean and inverts the test for its confidence interval.",
    href: "https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/",
    source: "Method paper",
  },
  {
    name: "Bootstrap + BH / TOST",
    use: "Intervals & claims",
    summary: "BCa / percentile intervals for summaries; BH at 5% FDR and TOST separate different, equivalent, and inconclusive outcomes.",
    href: "https://projecteuclid.org/journals/statistical-science/volume-11/issue-3/Bootstrap-confidence-intervals/10.1214/ss/1032280214.full",
    source: "Method paper",
  },
];

export function EfficacyProtocolSection({ docsUrl }: { docsUrl: string }) {
  return (
    <Section
      id="protocol"
      eyebrow="The protocol"
      title="Run experiments that can detect a difference"
      lead="Change one condition, keep kernels and limits matched, and test paired within-kernel outcomes before claiming an improvement."
      aside={
        <div className="flex flex-wrap items-center gap-4">
          <ArrowLink href={`${docsUrl}extending/protocol.html`}>Full protocol</ArrowLink>
          <ArrowLink href={`${docsUrl}measurement_statistics.html#the-reporting-protocol`}>Statistical details</ArrowLink>
        </div>
      }
    >
      <ol className="protocol-steps">
        {STEPS.map(({ icon: Icon, title, detail }, index) => (
          <li key={title}>
            <Icon className="step-icon" strokeWidth={1.6} aria-hidden="true" />
            <span className="step-number">0{index + 1}</span>
            <h3>{title}</h3>
            <p>{detail}</p>
          </li>
        ))}
      </ol>

      <div className="test-guide-grid mt-6">
        {METHODS.map((m) => (
          <article key={m.name} className="test-guide-card">
            <span className="method-use">{m.use}</span>
            <h4>{m.name}</h4>
            <p>{m.summary}</p>
            <a href={m.href} target="_blank" rel="noreferrer" className="method-source">
              {m.source} <span aria-hidden="true">↗</span>
            </a>
          </article>
        ))}
      </div>
    </Section>
  );
}
