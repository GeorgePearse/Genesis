# /// script
# requires-python = ">=3.12"
# dependencies = ["modal>=1.2", "clickhouse-connect==0.10.0"]
# ///
"""Evaluator for the Deka QASO RF-DETR task: one 600-step fine-tune on Modal, scored by ClickHouse val mAP.

Spawns the deployed `rfdetr-training` finetune (environment main) exactly as Atlas's dynamic trials do, waits for it,
then reads `coco/bbox_mAP` from `machine_learning.training_metrics`. Needs Modal credentials and
`RFDETR_EVAL_CLICKHOUSE_URL` (a user that can read training_metrics). Runs itself under `uv run --script` when its
dependencies are missing from the interpreter Genesis chose.
"""

import argparse
import ast
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = "gs://binit-machine-learning/annotations/deka-rfdetr-large-box-2026-09-26-qaso-only/train.json"
VAL = "gs://binit-machine-learning/annotations/deka-rfdetr-large-box-2026-09-26-qaso-only/val.json"
START = "gs://binit-models/work_dirs/atlas-ctl-deka-qaso-copypaste-xray-202611242010/checkpoint_step_0016000.pth"
START_STEP, STEPS, VAL_EVERY, LR_DROP_STEP, NUM_EPOCHS = 16000, 600, 200, 17600, 717
USER_ID = os.environ.get("RFDETR_EVAL_USER_ID", "9411b992-0679-4b36-b149-810736deeb2d")
PREFIX = os.environ.get("RFDETR_EVAL_RUN_PREFIX", "genesis-neon-deka-qaso")
METRIC = "coco/bbox_mAP"
FORBIDDEN = ("resume", "pretrain", "checkpoint", "annotation", "num_classes", "class", "max_steps", "visia_",
             "output_dir", "dataset", "epochs", "image_root")


def write_results(results_dir, score, correct, error=None, public=None, feedback=""):
    metrics = {"combined_score": score, "public": public or {}, "private": {}, "text_feedback": feedback}
    Path(results_dir, "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    Path(results_dir, "correct.json").write_text(json.dumps({"correct": correct, "error": error}, indent=2))


def read_overrides(program_path):
    tree = ast.parse(Path(program_path).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "OVERRIDES" for t in node.targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict):
                raise ValueError("OVERRIDES must be a dict")
            bad = [k for k in value if any(f in k for f in FORBIDDEN)]
            if bad:
                raise ValueError(f"OVERRIDES may not set {bad}")
            json.dumps(value)
            return value
    raise ValueError("the program defines no OVERRIDES = {...}")


def finetune_function(config):
    batch = int(config.get("batch_size") or 4)
    sides = [config.get(k) for k in ("resolution", "resolution_width", "resolution_height")]
    fits = config.get("model_variant", "RFDETRLarge") == "RFDETRLarge" and batch <= 4
    fits = fits and max(int(s) for s in sides if s) <= 1792
    return "finetune" if fits else "finetune_high_memory"


def val_curve(run_name):
    from urllib.parse import urlparse

    import clickhouse_connect

    url = urlparse(os.environ["RFDETR_EVAL_CLICKHOUSE_URL"])
    client = clickhouse_connect.get_client(host=url.hostname, port=url.port or 8443, username=url.username,
                                           password=url.password, secure=True)
    rows = client.query(
        "SELECT step_number, argMax(metric_value, updated_timestamp) FROM machine_learning.training_metrics "
        "WHERE run_name = %(r)s AND metric_name = %(m)s GROUP BY step_number ORDER BY step_number",
        parameters={"r": run_name, "m": METRIC},
    ).result_rows
    return [(int(step), float(value)) for step, value in rows]


def main(program_path, results_dir):
    os.makedirs(results_dir, exist_ok=True)
    try:
        overrides = read_overrides(program_path)
    except (ValueError, SyntaxError) as err:
        return write_results(results_dir, 0.0, False, f"invalid program: {err}", feedback=str(err))
    recipe = json.loads((HERE / "recipe.json").read_text())
    config = {**recipe, **overrides}
    run_name = f"{PREFIX}-{datetime.now(UTC):%Y%m%d%H%M%S}-{os.getpid() % 10000:04d}"
    function = finetune_function(config)
    config["visia_description"] = json.dumps({"genesis_trial": {
        "task": "rfdetr_deka_qaso", "model": "deka_qaso", "overrides": overrides, "start": START,
        "start_step": START_STEP, "mutator": "gemini-4-neon", "results_dir": str(results_dir)}})
    kwargs = {
        "annotation_path": TRAIN, "val_annotation_path": VAL, "user_id": USER_ID, "run_name": run_name,
        "num_epochs": NUM_EPOCHS, "max_steps": START_STEP + STEPS, "val_step_freq": VAL_EVERY,
        "lr_drop_step": LR_DROP_STEP, "rfdetr_config_overrides": config,
        "run_metadata": {"experiment": "genesis-neon", "model": "deka_qaso", "start": START},
        "resume_checkpoint": START, "adopt_checkpoint": True,
    }
    Path(results_dir, "launch.json").write_text(json.dumps({"function": function, **kwargs}, indent=2))
    import modal

    started = time.time()
    call = modal.Function.from_name("rfdetr-training", function, environment_name="main").spawn(**kwargs)
    Path(results_dir, "modal_call.txt").write_text(call.object_id)
    error = None
    try:
        call.get(timeout=4800)
    except TimeoutError:
        call.cancel()
        error = "the fine-tune ran past 80 minutes and was cancelled"
    except Exception as exc:  # noqa: BLE001 - the remote error text is the feedback
        error = f"the fine-tune failed: {type(exc).__name__}: {str(exc)[-2000:]}"
    minutes = (time.time() - started) / 60
    curve = []
    for _ in range(10):
        curve = val_curve(run_name)
        if any(step > START_STEP for step, _ in curve) or error:
            break
        time.sleep(30)
    after = [(step, value) for step, value in curve if step > START_STEP]
    public = {"run_name": run_name, "function": function, "minutes": round(minutes, 1),
              "curve": {str(step): round(value, 5) for step, value in curve}}
    if not after:
        return write_results(results_dir, 0.0, False, error or "no validation after the start step", public,
                             error or f"no {METRIC} after step {START_STEP} for {run_name}")
    step, best = max(after, key=lambda point: point[1])
    public |= {"best_step": step, "val_mAP": best}
    write_results(results_dir, best, True, error, public,
                  f"{run_name}: best val mAP {best:.4f} at step {step}; curve "
                  + ", ".join(f"{s}: {v:.4f}" for s, v in curve) + (f"; note: {error}" if error else ""))


if __name__ == "__main__":
    try:
        import clickhouse_connect  # noqa: F401
        import modal  # noqa: F401
    except ImportError:
        os.execvp("uv", ["uv", "run", "-q", "--no-project", "--script", __file__, *sys.argv[1:]])
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    arguments = parser.parse_args()
    main(arguments.program_path, arguments.results_dir)
