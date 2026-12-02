# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# DEFT-side configurations of the DEFT-R smoke (2026-11-28), sourced by run_smoke.sh. Paper harness mapping
# (cudax/examples/stf/linear_algebra/cholesky_power.sh in the original DEFT tree, Minerva /data/users/chjing/cccl):
#   energy_aware (w_E, w_T): (0,1) Min Time, (1,0) Min Energy, (1,1) Min EDP, (1,2) Min ED2P, (2,1) Min E2DP
#   heft_oracle_global = HEFT-G, heft_oracle_pertask = HEFT-PT, metric energy (the paper's Min-Energy controls)
# @IN@ is replaced by the bundle's inputs/ directory, @D@ by the item directory (schedule / decision logs). Native DEFT policies: R_*; separate controls: heft, G_*, PT_*.
declare_configs() {
  local ea="CUDASTF_SCHEDULE=energy_aware CUDASTF_TASK_DAG=@IN@/cholesky_32768_2048.dot CUDASTF_ENERGY_STATISTICS=@IN@/L40S_2048_profile.csv CUDASTF_IDLE_POWER_PROFILE=@IN@/L40S_gpu_idle_power_profile.csv CUDASTF_ENERGY_SCHEDULE=@D@/schedule.csv CUDASTF_DEFT_R_DECISION_LOG=@D@/decisions.csv"
  CFG_heft="CUDASTF_SCHEDULE=heft CUDASTF_TASK_STATISTICS=@IN@/cholesky_heft_calibration_l40s.csv"
  CFG_R_time="${ea} CUDASTF_ENERGY_WEIGHT=0 CUDASTF_TIME_WEIGHT=1"
  CFG_R_energy="${ea} CUDASTF_ENERGY_WEIGHT=1 CUDASTF_TIME_WEIGHT=0"
  CFG_R_edp="${ea} CUDASTF_ENERGY_WEIGHT=1 CUDASTF_TIME_WEIGHT=1"
  CFG_R_ed2p="${ea} CUDASTF_ENERGY_WEIGHT=1 CUDASTF_TIME_WEIGHT=2"
  CFG_R_e2dp="${ea} CUDASTF_ENERGY_WEIGHT=2 CUDASTF_TIME_WEIGHT=1"
  CFG_G_energy="CUDASTF_SCHEDULE=heft_oracle_global CUDASTF_TASK_STATISTICS=@IN@/cholesky_heft_calibration_l40s.csv CUDASTF_ENERGY_STATISTICS=@IN@/L40S_2048_profile.csv CUDASTF_ORACLE_METRIC=energy CUDASTF_HEFT_ORACLE_GLOBAL_SCHEDULE=@D@/schedule.csv"
  CFG_PT_energy="CUDASTF_SCHEDULE=heft_oracle_pertask CUDASTF_TASK_STATISTICS=@IN@/cholesky_heft_calibration_l40s.csv CUDASTF_ENERGY_STATISTICS=@IN@/L40S_2048_profile.csv CUDASTF_ORACLE_METRIC=energy CUDASTF_HEFT_ORACLE_PERTASK_SCHEDULE=@D@/schedule.csv"
  # formal bundle only (2026-11-28, after smoke 304887): HEFT calibration under CHECK_RESULT=1 whose statistics and DAG are
  # used ONLY by the correctness pass (the paper statistics lack the POTRS-phase tasks; CHECK_RESULT=1 shifts task ids)
  CFG_heft_calib="CUDASTF_SCHEDULE=heft CUDASTF_CALIBRATION_FILE=@D@/stats.csv CUDASTF_DOT_FILE=@D@/dag.dot"
  VERIFY_ITEMS="heft R_time R_energy R_edp R_ed2p R_e2dp G_energy PT_energy"
  TIMED_ITEMS="heft R_energy R_edp G_energy PT_energy"
}
