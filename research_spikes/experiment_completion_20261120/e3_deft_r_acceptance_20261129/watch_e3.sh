#!/bin/bash
# Read-only tracking and retrieval for the submitted E3 job.
set -uo pipefail
cd "$(dirname "$0")"
job=305518
bundle=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_deft_r_formal
ssh_opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15)
while :; do
  row=$(ssh "${ssh_opts[@]}" minerva "sacct -nX -j $job -o State,ExitCode,Start,End -P" 2>&1)
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$row"
  state=${row%%|*}
  case "$state" in
    COMPLETED|FAILED|TIMEOUT|OUT_OF_MEMORY|CANCELLED*|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE)
      output=results_$job
      mkdir -p "$output"
      if rsync -a --partial -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15' \
          "minerva:$bundle/results_$job/" "$output/" &&
         rsync -a -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15' \
          "minerva:$bundle/slurm-$job.stdout.log" "minerva:$bundle/slurm-$job.stderr.log" "$output/"; then
        printf '%s\n' "$row" > scheduler_terminal.txt
        exit 0
      fi
      ;;
  esac
  sleep 300
done
