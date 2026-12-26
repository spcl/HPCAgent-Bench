#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#SBATCH --job-name=published-mpi
#SBATCH --nodes=2
#SBATCH --hint=nomultithread
#SBATCH --ntasks-per-node=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --no-requeue
# Two-node MPI check on a published image: pull the role's tag, compare its served digest with .pushed, squash
# beside (not over) the live image, and run mpi_two_node_check.sbatch under the role's EDF.
# Usage: ROLE=judge sbatch -A <account> -p mi300 containers/images/published_mpi_check.sbatch
#        ROLE=judge-cuda sbatch -A <account> -p normal containers/images/published_mpi_check.sbatch
# Appends one result line per run to $CE_IMAGES/published-check/mpi-two-node.log and keeps the run's output beside it.
# Set REPO in fused jobs.
set -uo pipefail
ulimit -c 0
export PATH="${HOME}/.local/bin:${PATH}"
REPO="${REPO:-${SLURM_SUBMIT_DIR:?submit from the checkout root or set REPO}}"
here="${REPO}/containers/images"
# shellcheck source=build_common.sh
source "${here}/build_common.sh"
: "${ROLE:?set ROLE to the images.env role under test (judge, judge-cuda, judge-cpu)}"
: "${CE_IMAGES:?set SCRATCH or CE_IMAGES}"
tag="$(ce_image "${ROLE}" tag)" && [[ -n "${tag}" ]] || { echo "${ROLE}: no published tag" >&2; exit 2; }
sqsh="$(ce_image "${ROLE}" sqsh)" || exit 2
edf_name="$(ce_image "${ROLE}" edf)" || exit 2
# shellcheck source=../../helpers/scripts/site_env.sh
[[ -n "${EDF_PATH:-}" ]] || . "${REPO}/helpers/scripts/site_env.sh"
edf_src="${EDF_PATH%%:*}/${edf_name}.toml"
[[ -f "${edf_src}" ]] || { echo "no EDF ${edf_src}: run install_edfs.sh" >&2; exit 2; }

dir="${CE_IMAGES}/published-check"
mkdir -p "${dir}"
out="${dir}/${tag}.sqsh"
# On the first node of this allocation (or of a fused line's slice, whose launcher runs this script on its own node):
# the pull moves tens of GB through podman and /dev/shm.
mapfile -t nodes < <(scontrol show hostnames "${SLURM_JOB_NODELIST:?not inside an allocation}")
OUT="${out}" srun -N1 -n1 -w "${nodes[0]}" -c "${SLURM_CPUS_ON_NODE:-8}" bash "${here}/registry.sh" pull "${ROLE}" \
    || { echo "PUBLISHED-MPI FAIL: pull of ${tag}" >&2; exit 1; }
served="$(<"${out}.digest")"
marker="${CE_IMAGES}/${sqsh%.sqsh}.pushed"
recorded="$(cut -d' ' -f2 "${marker}" 2>/dev/null || true)"
if [[ -z "${recorded}" ]]; then
    match="no-marker"
elif [[ "${recorded}" == "${served}" ]]; then
    match="marker-match"
else
    match="marker-differs(${recorded})"
fi
echo "${tag}: registry serves ${served}; ${match}"

# The production EDF with only its image swapped for the pull: the mounts and environment are the ones users get.
work="$(mktemp -d "${SCRATCH:-/tmp}/published-mpi.XXXXXX")"
trap 'rm -rf "${work:?}"' EXIT
sed -E "s|^image = .*|image = \"${out}\"|" "${edf_src}" > "${work}/${edf_name}-published.toml"
grep -q "^image = \"${out}\"" "${work}/${edf_name}-published.toml" || { echo "EDF ${edf_src} has no image line" >&2; exit 2; }
EDF="${work}/${edf_name}-published.toml" bash "${here}/mpi_two_node_check.sbatch" 2>&1 \
    | tee "${dir}/${tag}-${SLURM_JOB_ID}.out"
rc=$?
verdict=PASS
(( rc == 0 )) || verdict="FAIL(rc=${rc})"
printf '%s job=%s %s@%s %s mpi-two-node=%s nodes=%s\n' "$(date -Is)" "${SLURM_JOB_ID:-}" "${tag}" "${served}" \
    "${match}" "${verdict}" "${SLURM_JOB_NODELIST:-}" | tee -a "${dir}/mpi-two-node.log"
exit "${rc}"
