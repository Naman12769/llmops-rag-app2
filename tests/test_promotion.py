import pytest
from pathlib import Path
import json
import mlflow
import dagshub
from utils.mlflow_utils import get_metrics_from_stage, get_run_by_stage,get_run_info,CHAMPION,CHALLENGER,initialize_dagshub
from typing import Literal

ROOT_DIR = Path(__file__).parent.parent
threshold_values_path = ROOT_DIR / "thresholds.json"
# historical_value_path=ROOT_DIR/"historical_runs.json"
NOISE_MULTIPLIER = 2
# TARGET_STAGE="staging"
MIN_METRICS_TO_PASS = 4

# def get_latest_runid(json_path:Path|str)->str:
#      if isinstance(json_path,str):
#           json_path=Path(json_path)

#      if json_path.exists():
#           with open(json_path,'r') as file:
#                historical_runs=json.load(file)
#                latest_run_id=historical_runs[-1]['run_id']

#                return latest_run_id     


def load_thresholds(thresholds_type: Literal["noise_thresholds"], thresholds_path: Path | str) -> dict:
    if isinstance(thresholds_path, str):
            thresholds_path= Path(thresholds_path)

    if thresholds_path.exists():
        with open(thresholds_path, "r") as file:
            thresholds = json.load(file)[thresholds_type]
            return thresholds


# initialize dagshub and mlflow
# dagshub.init(repo_owner='Naman12769', repo_name='llmops-rag-app', mlflow=True)
# mlflow.set_tracking_uri("https://dagshub.com/Naman12769/llmops-rag-app.mlflow")
initialize_dagshub()

# fetch the experiment id
experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id
if not experiment_id:
    raise Exception("experiment id is not exist")

# latest_run_id=get_latest_runid(historical_value_path)

latest_metrics = get_run_by_stage(CHALLENGER,experiment_id).data.metrics
print(latest_metrics)

noise_thresholds = load_thresholds(thresholds_type="noise_thresholds", thresholds_path=threshold_values_path)
print(noise_thresholds)

champion_metrics = get_metrics_from_stage(stage_name=CHAMPION, experiment_id=experiment_id)
print(champion_metrics)


champion_metrics_names = list(champion_metrics.keys())
latest_metrics_names = list(latest_metrics.keys())
print(champion_metrics_names)
print(latest_metrics_names)


def test_similar_metric_names():
    assert champion_metrics_names == latest_metrics_names, "comparison metrics different, use same metrics for comparison only"
    if not champion_metrics_names == latest_metrics_names:
        pytest.exit(reason="Comparison metrics are different")


# @pytest.mark.parametrize(argnames="metric",argvalues=latest_metrics_names)

def test_promotion_majority_vote():
    verdicts = []
    better_or_equal_count = 0
    tolerance_breaches = []

    for metric in latest_metrics_names:
        stage_value = champion_metrics[metric]
        latest_value = latest_metrics[metric]
        tolerance = NOISE_MULTIPLIER * noise_thresholds[metric]
        delta = latest_value - stage_value

        is_better_or_equal = delta >= 0
        is_within_tolerance = delta >= -tolerance

        if is_better_or_equal:
            better_or_equal_count += 1
        if not is_within_tolerance:
            tolerance_breaches.append(metric)

        status = "BETTER" if is_better_or_equal else "NOISE" if is_within_tolerance else "FAIL"
        verdicts.append(
            f"  [{status}] {metric!r}: latest={latest_value:.4f} champion={stage_value:.4f} "
            f"delta={delta:+.4f} tolerance=+/-{tolerance:.4f}"
        )

    total = len(latest_metrics_names)
    detail = "\n".join(verdicts)

    assert not tolerance_breaches, (
        f"Promotion gate failed: metric(s) {tolerance_breaches} regressed beyond their noise "
        f"tolerance.\nPer-metric detail:\n{detail}"
    )
    assert better_or_equal_count >= MIN_METRICS_TO_PASS, (
        f"Promotion gate failed: {better_or_equal_count}/{total} metrics better-than-or-equal-to "
        f"champion (need >= {MIN_METRICS_TO_PASS}/{total}); remaining metrics must still fall "
        f"within noise tolerance.\nPer-metric detail:\n{detail}"
    )