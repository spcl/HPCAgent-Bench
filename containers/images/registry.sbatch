#!/usr/bin/env bash
# Run registry.sh on a compute node where podman and mksquashfs have tmpfs and CPU.
# Usage: hpcagent-bench job submit containers/images/registry.sbatch pull judge-agent-amd
#        sbatch containers/images/registry.sbatch push --check --all
#        REGISTRY_USER=... REGISTRY_TOKEN=... sbatch containers/images/registry.sbatch push --all
#        sbatch containers/images/registry.sbatch scan --all
#SBATCH --job-name=registry
#SBATCH --nodes=1
#SBATCH --hint=nomultithread
#SBATCH --ntasks=1
# Whole node: mksquashfs and layer compression need CPU.
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --no-requeue
set -Eeuo pipefail
ulimit -c 0
# The user-local tools (install_trivy.sh, uv) even when the job was submitted with a reduced environment.
export PATH="${HOME}/.local/bin:${PATH}"
REPO="${REPO:-${SLURM_SUBMIT_DIR:?submit from the checkout root or set REPO}}"
exec bash "${REPO}/containers/images/registry.sh" "$@"
