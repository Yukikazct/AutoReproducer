"""Bind the SGC Table 2 results to two independently executed processes."""
import hashlib
import re
import shutil
import statistics

from src.method_adapters import RUNTIMES, digest, read_json, write_json
from src.safety.paths import workspace_path
from src.sgc_profile import DATASETS, DATA_FILES, REPOSITORY, REVISION, sgc_profile


def _input_digest(workspace, names):
    combined = hashlib.sha256()
    for name in sorted(names):
        combined.update(bytes.fromhex(digest(workspace_path(workspace, name, must_exist=True))))
    return combined.hexdigest()


def _check_score(row, dataset, seed, checkpoint):
    for key in ("labels_sha256", "predictions_sha256", "checkpoint_sha256"):
        if not isinstance(row.get(key), str) or not re.fullmatch("[0-9a-f]{64}", row[key]):
            raise ValueError(f"SGC 缺少有效的 {key}：{dataset} seed={seed}")
    if (row.get("dataset") != dataset or type(row.get("seed")) is not int or row["seed"] != seed
            or row["checkpoint_sha256"] != checkpoint
            or type(row.get("total")) is not int or row["total"] != 1000
            or type(row.get("correct")) is not int or not 0 <= row["correct"] <= row["total"]
            or type(row.get("accuracy")) not in (int, float) or row["accuracy"] != row["correct"] / row["total"]):
        raise ValueError(f"SGC 模型或测试计数不匹配：{dataset} seed={seed}")


def _summaries(profile, training, evaluation, hashes):
    """Require a one-to-one pairing, including every prediction, before averaging."""
    params = profile["parameters"]
    seen = set()
    labels = {}
    rows = []
    for group, schedule in (("trials", params["epochs"]), ("controls", params["control_epochs"])):
        expected = [(dataset, seed) for dataset in schedule for seed in params["seeds"]]
        for (dataset, seed), observed, measured in zip(expected, training[group], evaluation[group], strict=True):
            epochs = schedule[dataset]
            prefix = dataset if group == "trials" else f"{dataset}_{epochs}"
            checkpoint = hashes.get(f"artifacts/{prefix}_{seed}.npz")
            if not checkpoint or checkpoint in seen:
                raise ValueError(f"SGC 模型缺失或重复：{prefix} seed={seed}")
            seen.add(checkpoint)
            _check_score(observed, dataset, seed, checkpoint)
            _check_score(measured, dataset, seed, checkpoint)
            argv = ["python", "citation.py", "--dataset", dataset, "--tuned", "--no-cuda", "--seed", str(seed)]
            if epochs != 100:
                argv.extend(["--epochs", str(epochs)])
            if (observed.get("argv") != argv or type(observed.get("updates")) is not int
                    or observed["updates"] != epochs or observed.get("weight_decay") != params["weight_decay"][dataset]
                    or observed.get("device") != "cpu" or observed.get("feature_dtype") != "torch.float32"
                    or observed.get("normalization") != "AugNormAdj" or observed.get("degree") != params["degree"]):
                raise ValueError(f"SGC 训练协议不匹配：{prefix} seed={seed}")
            expected_labels = labels.setdefault(dataset, measured["labels_sha256"])
            if (observed["correct"] != measured["correct"] or observed["predictions_sha256"] != measured["predictions_sha256"]
                    or observed["labels_sha256"] != expected_labels or measured["labels_sha256"] != expected_labels):
                raise ValueError(f"SGC 独立预测与原始测试记录不符：{prefix} seed={seed}")

        for dataset, epochs in schedule.items():
            label = DATASETS[dataset]
            scores = [100 * run["correct"] / run["total"] for run in evaluation[group] if run["dataset"] == dataset]
            mean = round(statistics.fmean(scores), 10)
            reference = profile["paper"]["metrics"][f"{label} accuracy"]
            difference = round(mean - reference, 10)
            rows.append({
                "dataset": label, "name": f"{label} accuracy", "unit": "percent", "direction": "maximize",
                "difference_unit": "percentage_points", "split": "test", "reference_runs": 10,
                "actual_runs": len(scores),
                "epochs": epochs, "runs": len(scores), "scores": scores, "sample_std": statistics.stdev(scores),
                "actual": mean, "reference": reference, "difference": difference,
                "reported_variation": profile["paper"]["reported_variation"][label],
                "citations": [profile["paper"]["reference_source"]],
                "pass": abs(difference) / reference <= profile["validation"]["relative_tolerance"],
            })
    return rows[:len(DATASETS)], rows[len(DATASETS):]


def verified_series(data, source):
    """Recheck both saved receipts and the enumerated checkpoints before scoring history."""
    from src.repository_reproduction import spec_digest
    profile = sgc_profile()
    try:
        execution = data["execution"]
        protocol = execution["protocol_verification"]
        training = protocol["training"]
        evaluation = execution["independent_metrics"]
        spec = spec_digest(profile)
        if (data["experiment_spec"] != profile or data["spec_sha256"] != spec
                or any(record["spec_sha256"] != spec for record in (protocol, training, evaluation))
                or protocol["pass"] is not True or evaluation["pass"] is not True):
            return None
        train, verify = execution["steps"]
        if (train["id"], verify["id"]) != ("sgc_train", "sgc_verify") or not all(
                step["success"] and step["executed"] and step["exit_code"] == 0 for step in (train, verify)):
            return None
        hashes = {item["path"]: item["sha256"] for group in train["artifacts"] for item in group["files"]}
        rows, _ = _summaries(profile, training, evaluation, hashes)
        if source not in rows or source["actual"] != evaluation["metrics"][source["name"]]:
            return None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    scores = source["scores"]
    return {"count": len(scores), "unit": "percent", "dataset": source["dataset"], "range": [min(scores), max(scores)],
            "sample_std": statistics.stdev(scores), "training_device": profile["parameters"]["device"],
            "split_description": profile["dataset"]["split"], "seeds": profile["parameters"]["seeds"],
            "below_reference_count": sum(value < source["reference"] for value in scores),
            "evidence": "execution.independent_metrics.trials"}


class SGCAdapter:
    def required_files(self, profile):
        return profile["required_files"]

    def prepare_dataset(self, root, profile, workspace, *, offline=False):
        # The original program deserializes its bundled tuning and graph files.
        # Pin these *before* author code sees them, including on offline runs.
        if (profile != sgc_profile() or _input_digest(workspace, profile["required_files"]) != profile["inputs_sha256"]
                or _input_digest(workspace, DATA_FILES) != profile["dataset"]["sha256"]):
            raise ValueError("SGC 作者代码、数据或调参文件与固定版本不符")
        return {**profile["dataset"], "verified": True, "files": len(DATA_FILES)}

    def materialize(self, workspace, profile, spec_hash):
        names = ["sgc_train.py", "sgc_verify.py"]
        for name in names:
            shutil.copyfile(RUNTIMES / name, workspace / name)
        write_json(workspace / "experiment.json", {"spec_sha256": spec_hash, "parameters": profile["parameters"]})
        manifest = {"files": {name: digest(workspace / name) for name in [*names, "experiment.json"]},
                    "source": profile["paper"]["reference_source"], "note": profile["validation"]["note"]}
        write_json(workspace / "adapter_manifest.json", manifest)
        return manifest

    def public_sources(self, workspace, profile):
        return [{"source_id": "author_readme", "url": f"{REPOSITORY}/blob/{REVISION}/README.md",
                 "locator": "Usage", "content": (workspace / "README.md").read_text(encoding="utf-8")}]

    def steps(self, profile, *, train=True):
        env = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1"}
        return [
            {"id": "sgc_train", "kind": "train", "argv": ["python", "-u", "sgc_train.py"], "env": env,
             "artifacts": ["artifacts/training.json", "artifacts/*.npz"]},
            {"id": "sgc_verify", "kind": "eval", "argv": ["python", "-u", "sgc_verify.py"], "env": env,
             "depends_on": ["sgc_train"], "requires": ["artifacts/training.json"],
             "artifacts": ["artifacts/evaluation.json"]},
        ]

    def validate_results(self, profile, execution, workspace, snapshot, manifest, spec_hash):
        from src.repository_reproduction import execution_succeeded, spec_digest
        if (not execution_succeeded(execution) or execution.get("cleanup_unconfirmed")
                or spec_hash != spec_digest(sgc_profile()) or profile != sgc_profile()
                or snapshot.get("resolved_sha") != REVISION or snapshot.get("url") != REPOSITORY):
            raise ValueError("SGC 未完成固定版本的执行或进程清理")
        for name, sha in {**snapshot["files"], **manifest["files"]}.items():
            if digest(workspace_path(workspace, name, must_exist=True)) != sha:
                raise ValueError(f"SGC 运行期间文件改变：{name}")
        hashes = {}
        for step, planned in zip(execution["steps"], self.steps(profile), strict=True):
            if (not step["executed"] or step["id"] != planned["id"] or step["argv"][1:] != planned["argv"][1:]
                    or not step["success"] or step["exit_code"] != 0):
                raise ValueError("SGC 实际命令与计划不符")
            for group, pattern in zip(step["artifacts"], planned["artifacts"], strict=True):
                if group["path"] != pattern or not group.get("files"):
                    raise ValueError(f"SGC 缺少命令产物：{pattern}")
                for artifact in group["files"]:
                    name = artifact["path"]
                    path = workspace_path(workspace, name, must_exist=True)
                    if name in hashes or not path.relative_to(workspace).match(pattern) or digest(path) != artifact["sha256"]:
                        raise ValueError(f"SGC 产物校验失败：{name}")
                    hashes[name] = artifact["sha256"]
        if not {"artifacts/training.json", "artifacts/evaluation.json"} <= hashes.keys():
            raise ValueError("SGC 缺少训练或独立预测证据")
        training = read_json(workspace / "artifacts/training.json")
        evaluation = read_json(workspace / "artifacts/evaluation.json")
        if any(record["spec_sha256"] != spec_hash for record in (training, evaluation)):
            raise ValueError("SGC 运行记录与当前协议不符")
        comparisons, controls = _summaries(profile, training, evaluation, hashes)
        updates = sum(row["updates"] for group in ("trials", "controls") for row in training[group])
        actual = {row["name"]: row["actual"] for row in comparisons}
        units = dict.fromkeys(actual, "percent")
        execution["protocol_verification"] = {
            "pass": True, "spec_sha256": spec_hash, "optimizer_steps": updates, "epochs_completed": updates,
            "trials": len(training["trials"]), "controls": len(training["controls"]),
            "training": training,
        }
        execution["independent_metrics"] = {
            **evaluation,
            "pass": True, "metrics": actual, "evaluation": "从原始数据独立重建传播矩阵和测试标签，逐模型核对全部测试预测。",
            "training_sha256": hashes["artifacts/training.json"], "evaluation_sha256": hashes["artifacts/evaluation.json"],
        }
        passed = all(row["pass"] for row in comparisons)
        reason = ("SGC 表 2 三项测试准确率均值" + ("均达到" if passed else "未全部达到")
                  + "项目 5% 相对误差要求。30 次主实验与 10 次轮数对照均已独立核验。")
        return {
            "status": "reproduced" if passed else "reference_not_met", "is_reproduced": passed,
            "scope": "selected_paper_experiment", "result_level": "reproduced" if passed else "experiment_completed",
            "reason": reason, "protocol_pass": True, "independent_metrics_pass": True, "paper_metrics_verified": True,
            "training_observed": True, "comparisons": comparisons, "controls": controls,
            "metrics_comparison": {"paper": profile["paper"]["metrics"], "actual": actual,
                                   "paper_units": units, "actual_units": units},
            "metric_records": [{"id": f"independent:{i}", "name": row["name"], "dataset": row["dataset"],
                                "split": "test", "stage": "final", "value": row["actual"], "unit": "percent",
                                "source": "artifacts/evaluation.json", "spec_sha256": spec_hash}
                               for i, row in enumerate(comparisons)],
        }
