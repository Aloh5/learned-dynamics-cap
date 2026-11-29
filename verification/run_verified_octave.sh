#!/usr/bin/env bash
# Run project proof scripts in Octave with an initialized, licensed INTLAB v13.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
export CAP_KS_DIR="$repo/CAP/Kuramoto_PO"
mg="$repo/CAP/Mackey-Glass_PO"
: "${INTLAB_PATH:?Set INTLAB_PATH to your initialized local INTLAB v13 directory}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-}" in
  environment) driver="$repo/verification/interval_environment.m"; entry="$driver" ;;
  ks) driver="$CAP_KS_DIR/proof_KS_general.m"; entry="$driver" ;;
  ks-distance) driver="$CAP_KS_DIR/proof_KS_distance_general.m"; entry="$driver" ;;
  mg) driver="$mg/proof_MG_fixed_parameter.m"; entry="$driver" ;;
  mg-refined) driver="$mg/proof_MG_fixed_parameter.m"; entry="$mg/proof_MG_newton_refined.m" ;;
  mg-distance) driver="$repo/verification/mg_proxy_distances.m"; entry="$driver" ;;
  mg-cubic-identify) driver="$mg/proof_MG_identify_cubic.m"; entry="$driver" ;;
  mg-cubic-transfer) driver="$repo/verification/mg_cubic_phase_transfer.m"; entry="$driver" ;;
  *) echo 'Expected environment, ks, ks-distance, mg, mg-refined, mg-distance, mg-cubic-identify, or mg-cubic-transfer' >&2; exit 2 ;;
esac
export CAP_DRIVER="$driver" CAP_ENTRY="$entry"
exec "${OCTAVE_BINARY:-octave-cli}" --quiet --no-init-file --eval "
  addpath(getenv('INTLAB_PATH')); startintlab;
  assert(~intvalinit('RoundingFailure') && ~intvalinit('CheckRounding'));
  assert(strcmp(intvalinit('version',0),'13') && getround==0);
  addpath(getenv('CAP_KS_DIR'));
  script_text=fileread(getenv('CAP_DRIVER'));
  first_function=regexp(script_text,'^function','lineanchors','once');
  if ~isempty(first_function), eval(script_text(first_function:end)); end
  run(getenv('CAP_ENTRY'));
  assert(~intvalinit('RoundingFailure') && getround==0);
"
