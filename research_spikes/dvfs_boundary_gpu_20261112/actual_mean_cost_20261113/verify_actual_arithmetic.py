from pathlib import Path
from fractions import Fraction
import ast
import csv
import hashlib
import importlib.util
import json
import math
import statistics


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
AUX = BASE / 'actual_analysis_deployment_20261113/returned/auxiliary_observations.json'
RAW = BASE / 'capture_continuation_deployment_20261113/watch_2248621/fetch_000023/results_2248621/dynamic_trace_k8/run/application/switches.csv'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def read_auxiliary(module, document):
    inputs = module.Inputs.__new__(module.Inputs)
    inputs.shape = dict(module.SHAPE)
    return inputs.read_auxiliary(document)


def main():
    document = json.loads(AUX.read_text())
    updated = load('mean_request_model', HERE / 'model.py')
    original = load('median_request_model', BASE / 'actual_submission_fix_20261113/model.py')
    pull, requests, lag, reuse = read_auxiliary(updated, document)
    old_pull, old_requests, old_lag, _ = read_auxiliary(original, document)
    assert pull == old_pull and lag == old_lag
    assert (HERE / 'model.py').read_text().split('class Model:', 1)[1] == (BASE / 'actual_submission_fix_20261113/model.py').read_text().split('class Model:', 1)[1]
    rows = [row for row in csv.DictReader(RAW.open()) if row['warmup'] == '0']
    checks = []
    for gpu in range(4):
        own = [row for row in rows if int(row['gpu']) == gpu]
        by_direction = {
            direction: [row for row in own if (int(row['to_mhz']) > int(row['from_mhz'])) == (direction == 'up')]
            for direction in ('up', 'down')
        }
        assert len(by_direction['up']) == 32 and len(by_direction['down']) == 30
        rational_means = {
            direction: sum((Fraction(row['cost_ms']) for row in values), Fraction()) / len(values)
            for direction, values in by_direction.items()
        }
        for direction, values in by_direction.items():
            measured_mean = statistics.mean(float(row['cost_ms']) for row in values)
            assert math.isclose(requests[gpu, direction], measured_mean, rel_tol=0, abs_tol=1e-12)
            assert reuse['request_measured_counts'][f'{gpu}:{direction}'] == len(values)
        totals = [sum((Fraction(row['cost_ms']) for row in own if int(row['iteration']) == iteration), Fraction()) for iteration in (1, 2)]
        weighted = 16 * rational_means['up'] + 15 * rational_means['down']
        aggregate = sum(totals) / 2
        assert weighted == aggregate
        checks.append(dict(gpu=gpu, counts={direction: len(values) for direction, values in by_direction.items()},
                           request_mean_ms={direction: requests[gpu, direction] for direction in ('up', 'down')},
                           previous_request_median_ms={direction: old_requests[gpu, direction] for direction in ('up', 'down')},
                           observed_per_replay_total_ms=[float(value) for value in totals],
                           weighted_16up_15down_mean_ms=float(weighted), observed_mean_per_replay_total_ms=float(aggregate),
                           exact_rational_equality=True))
    for name in ('model.py', 'prepare.py'):
        ast.parse((HERE / name).read_text(), filename=name)
    result = dict(status='ACTUAL_COMPONENT_ARITHMETIC_VERIFIED', formal_result=False, gpu_executed=False,
                  inputs={str(AUX): sha(AUX), str(RAW): sha(RAW)},
                  patched_sources={name: sha(HERE / name) for name in ('model.py', 'prepare.py')},
                  numerical_scope='one targeted arithmetic check; raw248 measured calls, all4GPUs; exact rational equality plus loaded-model numeric agreement',
                  unchanged='pull medians, lag diagnostics, Model scoring and every selection/control rule', checks=checks)
    (HERE / 'CPU_ACTUAL_ARITHMETIC.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(status=result['status'], gpu_checks=len(checks), measured_calls=len(rows), exact_aggregate_equality=True), indent=2))


if __name__ == '__main__':
    main()
