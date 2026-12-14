"""Wu et al., ICML 2019, Table 2. The paper does not specify the ten seeds."""
from src.dependency_versions import compatibility_pins


SGC_PROFILE_ID = "sgc_citation_reference"
SGC_LABEL = "SGC · 表 2 · 三个引文网络各 10 次，另含 Citeseer 轮数对照"
SGC_PDF_SHA256 = "1151ecd729ecbc9fe51e09d0a5ece2ae2f326bb03cd64f6a2158ec43c083af2e"
REPOSITORY = "https://github.com/Tiiiger/SGC"
REVISION = "2c7a2727e82e462d8ef9d6e57f0b08888e16488f"
DATASETS = {"cora": "Cora", "citeseer": "Citeseer", "pubmed": "Pubmed"}
DATA_FILES = [f"data/ind.{name}.{suffix}" for name in DATASETS
              for suffix in ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index")]


def sgc_profile():
    pins = compatibility_pins("cpu")
    requirements = ["--extra-index-url https://download.pytorch.org/whl/cpu"]
    requirements.extend(f"{key}=={pins[key]}" for key in ("torch", "numpy", "scipy", "networkx", "scikit-learn"))
    metrics = {"Cora accuracy": 81.0, "Citeseer accuracy": 71.9, "Pubmed accuracy": 78.9}
    return {
        "version": 1, "id": SGC_PROFILE_ID, "adapter_id": "sgc", "label": SGC_LABEL,
        "paper": {
            "title": "Simplifying Graph Convolutional Networks", "method": "SGC",
            "url": "https://arxiv.org/abs/1902.07153", "pdf_sha256": SGC_PDF_SHA256,
            "reference_source": "https://arxiv.org/pdf/1902.07153#page=6",
            "experiment_locator": "§5.1, Table 2, SGC, test accuracy (%) averaged over 10 runs",
            "dataset": ", ".join(DATASETS.values()), "required_metrics": list(metrics), "metrics": metrics,
            "reported_variation": {"Cora": 0.0, "Citeseer": 0.1, "Pubmed": 0.0},
        },
        "repository": {"url": REPOSITORY, "revision": REVISION},
        "required_files": ["README.md", "citation.py", "args.py", "models.py", "utils.py",
                           "metrics.py", "normalization.py", *DATA_FILES,
                           *(f"SGC-tuning/{name}.txt" for name in DATASETS)],
        # SHA-256 of the binary file digests ordered by POSIX path (git archive, LF).
        "inputs_sha256": "86fcb9922ec127b988b988b08b7181ac2373b27c309831b7fb59503717a9f6ea",
        "dataset": {"name": "Planetoid citation networks", "kind": "real",
                    "url": f"{REPOSITORY}/tree/{REVISION}/data",
                    "sha256": "10321cdae3f04388ab1da1212b3234f6aa2b0b595e3c5f5784775c336f9e5721",
                    "split": "公开固定划分，训练 140 / 120 / 60 个节点，各验证 500、测试 1000 个节点"},
        "parameters": {
            "device": "cpu", "degree": 2, "learning_rate": 0.2,
            "epochs": {"cora": 100, "citeseer": 150, "pubmed": 100}, "control_epochs": {"citeseer": 100},
            "seeds": list(range(42, 52)),
            "weight_decay": {"cora": 1.3026973714043257e-05, "citeseer": 2.3545587233182368e-05,
                             "pubmed": 7.403929623323868e-05},
        },
        "environment": {"requirements_txt": "\n".join(requirements) + "\n", "device": "cpu",
                        "note": "CPU 兼容环境采用 PyTorch 2.5.1、NetworkX 2.8.8，直接读取作者发布的权重衰减参数。"},
        "validation": {
            "level": "reference", "scope": "selected_paper_experiment", "relative_tolerance": 0.05,
            "independent_evaluation": True,
            "note": "表 2 的 SGC 行。种子 42–51 从作者默认值依次取值，论文未公布种子序列。"
                    "主实验沿用 README，另按正文第 5.1 节复跑 Citeseer 100 轮，不混入主结果。",
        },
        "optimization_modes": ["off"], "budget": {"total_s": 300},
    }
