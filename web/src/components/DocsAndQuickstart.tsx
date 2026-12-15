// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { ArrowUpRight } from "lucide-react";
import type { PaperMeta } from "../types/leaderboard";
import { ArrowLink, CopyBlock, Section } from "./ui";

const QUICKSTART = String.raw`uv venv
uv pip install 'hpcagent-bench[cpu]'  # or [nvgpu], [amdgpu]
source .venv/bin/activate

# run one CPU baseline; no GPU or API key needed
hpcagent-bench run-framework -f numba -b gemm -p S -r 3`;

// The default cluster launch is one explicit YAML file (--experiment is required).
const EXPERIMENT_FILE = String.raw`# experiments/<name>.yaml — the whole run in one file:
# the experiments.yaml base, the kernels (a tag or a file), the models,
# and the resources / scheduler / settings blocks. Shipped examples live in
# experiments/examples/ (GH200 A/A, MI300 LLR40/SciComp40, hosted Kimi).
experiment: kmp-aa-gh200
base: gh200pilot2
kernels:
  file: kmp-only.txt
models: [qwen38]
languages: [c]
packets: [none]
harnesses: [claude]
temperatures: [default]
repeat: 10
record_study: kmp-aa-gh200
resources:
  hardware: gh200
scheduler:
  system: daint.alps
settings: {}`;

const LAUNCH_FROM_EXPERIMENT = String.raw`# Dry-run first and review the staged plan; then add --submit.
# --experiment is required; the only other flags are --system, --account,
# --partition, --nice and --submit. There is no env-knob route: the YAML owns the run.
hpcagent_bench/cluster/submit.sh \
    --experiment experiments/<name>.yaml --account <project>
hpcagent_bench/cluster/submit.sh \
    --experiment experiments/<name>.yaml --account <project> --submit`;

const GH200_AA_QUICKSTART = String.raw`# Requires a clean installed checkout + submodules, GH200 images,
# cached Qwen/Qwen3.8-27B-FP8, a private HPCAGENT_BENCH_JUDGE_KEY,
# and site storage configuration for SCRATCH and FAST_SCRATCH.
cd /absolute/path/to/HPCAgent-Bench
ACCOUNT="your-slurm-project"

. hpcagent_bench/cluster/env.sh
ulimit -s "$(ulimit -H -s)"

# An A/A run from its YAML: one kmp kernel, ten episodes at the default
# temperature. Dry-run first; add --submit after reviewing the plan.
hpcagent_bench/cluster/submit.sh \
    --experiment experiments/examples/gh200-aa-one-kernel.yaml \
    --system daint.alps --account "$ACCOUNT"`;

const GUIDES: [string, string, string][] = [
  ["The protocol", "extending/protocol.html", "Hidden inputs, tolerances, and paired statistical tests."],
  ["Plugins", "extending/plugin-samples.html", "Gymnasium, Optimas, and DaCe tools."],
  ["SC on Triton across clusters", "sample_sc_triton.html", "CPU baselines on one cluster, Triton on another."],
  ["Adding a benchmark", "extending/benchmark.html", "One NumPy specification for C, Fortran, and GPU."],
];

export function DocsAndQuickstart({ paper }: { paper: PaperMeta }) {
  return (
    <Section
      id="quickstart"
      band
      eyebrow="Documentation & Citation"
      title="Documentation and quickstart"
      lead="A cluster run starts from one explicit YAML experiment file — experiments/<name>.yaml names the base, kernels, models and resources, and submit.sh launches from it. The old env-knob route (BASE=… MODELS=… submit.sh) is gone."
      aside={<ArrowLink href={paper.docs_url}>All documentation</ArrowLink>}
    >
      <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {GUIDES.map(([title, href, desc]) => (
          <a
            key={href}
            href={`${paper.docs_url}${href}`}
            className="group border border-rule bg-white p-5 transition hover:border-ink"
          >
            <div className="flex items-center justify-between gap-3">
              <h3 className="text-base font-bold text-ink">{title}</h3>
              <ArrowUpRight className="h-5 w-5 shrink-0 text-stone-400 transition group-hover:text-accent" />
            </div>
            <p className="mt-2 text-sm leading-relaxed text-stone-600">{desc}</p>
          </a>
        ))}
      </div>
      <div className="mt-6 grid gap-6">
        <CopyBlock title="Experiment file · experiments/<name>.yaml" text={EXPERIMENT_FILE} language="yaml" />
        <CopyBlock title="Launch from the experiment file" text={LAUNCH_FROM_EXPERIMENT} language="bash" />
        <CopyBlock title="Daint.Alps · GH200 A/A" text={GH200_AA_QUICKSTART} language="bash" />
        <CopyBlock title="Quickstart · one CPU baseline" text={QUICKSTART} language="bash" />
        <CopyBlock title="BibTeX" text={paper.bibtex} language="bibtex" />
      </div>
    </Section>
  );
}
