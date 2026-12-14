# 在 CPU 上复现 SGC 的三项引文网络实验

2026-12-14，Windows 机器上的网页和命令行分别从头执行了一次 `sgc_citation_reference`。两次运行生成的 40 份模型、训练记录和独立复算记录逐字节一致。三项主实验的平均准确率均通过项目的 5% 相对误差规则。最大绝对差为 0.06 个百分点，最大相对误差约为 0.076%。

本页对应 Wu 等人在 ICML 2019 发表的 [Simplifying Graph Convolutional Networks](https://proceedings.mlr.press/v97/wu19e.html)，范围为[本仓库所附 PDF](../examples/papers/pdf/sgc_1902.07153_holdout_01.pdf) 第 6 页表 2 中 SGC 的整行结果。作者列出了 [DGL、PyTorch Geometric 等独立实现](https://github.com/Tiiiger/SGC/tree/2c7a2727e82e462d8ef9d6e57f0b08888e16488f#other-reference-implementations)。本次采用原作者实现。该 PDF 曾用于调试，在登记表中保留回归样本身份。未验证表中的其他方法、Reddit、下游任务、消融和论文的 GPU 计时。

## 复跑方法

按[项目安装说明](../../README.md)准备 Git 和 Python 3.12 环境，在含 `app.py` 的应用目录运行以下命令。首次获取代码、原始数据和依赖需要联网。训练和独立复算不需要 API。

```powershell
.\.venv\Scripts\python.exe scripts/reproduce_repository.py --profile sgc_citation_reference
```

网页中关闭 Mock，选择“官方仓库预设”中的 SGC，或上传上面的 PDF 并勾选“复现 SGC 表 2（三个数据集，各 10 次）”。点击“开始复现”。只在上传文件的 SHA-256 与预设一致时提供此选项，后台会重新校验文件。默认不勾选，保留通用 PDF 工作流。

如需从浏览器自动验收，先启动网页，再在相同数据目录配置下执行以下命令。验收脚本需要 Playwright 的 Python 包和已安装的 Edge。它会实际提交训练任务、下载 Markdown 和 ZIP、核验内容与哈希，再重新连接原任务检查结果。默认端口为 8501。

```powershell
.\.venv\Scripts\python.exe scripts/verify_sgc_browser.py --port 8501 --browser-channel msedge --tag sgc_audit
```

## 结果与论文差异

| 数据集 | 每次轮数 | 论文表 2 | 本次 10 次均值 | 本次减论文（百分点） | 样本标准差（百分点） |
|---|---:|---:|---:|---:|---:|
| Cora | 100 | 81.0 ± 0.0% | 81.05% | +0.05 | 0.0527 |
| Citeseer | 150 | 71.9 ± 0.1% | 71.85% | −0.05 | 0.0527 |
| Pubmed | 100 | 78.9 ± 0.0% | 78.96% | +0.06 | 0.0516 |
| Citeseer 对照 | 100 | 同一参考 | 71.20% | −0.70 | 0.0000 |

- **轮数**　[作者 README 的复跑命令](https://github.com/Tiiiger/SGC/tree/2c7a2727e82e462d8ef9d6e57f0b08888e16488f#usage)对 Citeseer 指定 150 轮，论文第 5.1 节写 100 轮。主实验按 README 执行。对照组在相同种子、数据划分和权重衰减下改用 100 轮，均值低 0.65 个百分点。它单独报告，不参与三项主结果验收。
- **随机性**　论文未公开 10 个种子。预设从作者参数默认值 42 开始，连续取到 51，未按测试结果筛选。表 2 没有定义 ± 的统计口径，本次仅对均值判定误差，另用 n−1 作分母计算样本标准差。
- **训练参数**　CPU 单线程配置，Adam 学习率 0.2，AugNormAdj 传播两次。通过 `--tuned` 读取作者随仓库发布的三个权重衰减文件，未重新运行 Hyperopt 搜索。
- **数据**　使用公开固定划分，Cora、Citeseer、Pubmed 分别用 140、120、60 个训练节点，各有 500 个验证节点和 1,000 个测试节点。各次准确率都来自对应测试集，重复运行不增加互不相同的样本数。

## 如何确认确实完成了训练

1. 固定[作者提交](https://github.com/Tiiiger/SGC/tree/2c7a2727e82e462d8ef9d6e57f0b08888e16488f)，在加载作者数据前检查 34 个输入文件，包括 24 个原始图数据文件。每次任务创建独立的源码目录。
2. [训练脚本](../src/experiments/sgc_train.py)调用未经修改的 `citation.py`。训练结束后通过 Adam 更新计数、实际参数、测试节点及原始评估函数的返回值检查每次运行。每轮只执行一次参数更新，三组主实验共 3,500 次，另有 1,000 次对照更新。
3. [独立核验脚本](../src/experiments/sgc_verify.py)在单独进程使用 NumPy 和 SciPy 从原始数据重建图、特征和标签。按文件顺序填回节点编号，将 Citeseer 的 15 个缺失节点排除在测试集外。用双精度传播结果和保存的 float32 权重重新预测，逐模型比对测试标签、完整预测序列和权重的 SHA-256。40,000 个预测全部匹配。
4. [适配器](../src/sgc_adapter.py)核对两步命令的退出状态、产物、种子、轮数与训练及复算记录。复跑时可在输出的 `run_dir` 中查阅 `experiment_spec.json`、`validation.json`、`repo/artifacts/training.json`、`repo/artifacts/evaluation.json` 和模型。下载报告 ZIP 中的详情与执行附件均保留训练和复算输出。

作者代码会在零特征行取倒数时产生除零警告，随即将无穷值设为零。已检查传播后的特征、模型参数和测试输出均为有限数。NetworkX、PyTorch 和 SciPy 对旧接口的兼容性提示也保留在诊断日志中。

## 本机验收

实测环境为 Core i9-14900HX，32 GB 内存，Windows、Python 3.12.10、PyTorch 2.5.1+cpu、NumPy 1.26.4、SciPy 1.14.1、NetworkX 2.8.8 和 scikit-learn 1.5.2。两次运行均自行准备隔离依赖，并在结束后释放训练环境。耗时受依赖下载及本机负载影响。

| 入口 | 系统记录的实验耗时，含准备 | 其中训练与复算 | 模型数 | 结果 |
|---|---:|---:|---:|---|
| 网页上传 PDF 并勾选预设 | 203.94 秒 | 23.17 秒 | 40 | 三项通过 |
| 命令行预设 | 103.66 秒 | 23.36 秒 | 40 | 三项通过 |

[机器可读的核验记录](evidence/sgc_citation_20261214.json)包含产品版本、输入与输出摘要、逐次测试结果、下载核验及清理状态。原始模型和数据只在本机保留。

## 通用 PDF 流程回归

另一次真实网页上传未勾选预设，指定表 2、SGC、Cora，使用 DeepSeek 进行论文解读、命令规划和作者结果比对。系统共调用模型 7 次，执行作者命令 `python citation.py --dataset cora --tuned`，观察到 100 次 Adam 更新。单次测试准确率为 81.0%，与表 2 均值相差 0 个百分点。页面将其标为“仅供参考”，并把没有对应论文参考的验证集准确率 79.4% 单独保留。

初次回归遇到推理输出耗尽预算、证据编号抄错和双栏 PDF 表头混排。修复后系统只在符合条件时重试，并校验同页引文、表格来源、行和表头。最终回归中，首次对比请求因输出长度限制中断，第二次请求通过证据校验。预设与通用路径均通过报告下载、ZIP 内容核对、页面重连和执行环境释放检查。

相关回归测试在应用环境中通过 2,690 项。跳过的 10 个测试和 1 个 SciPy 测试模块随后在隔离的原生依赖环境补跑，共通过 18 项。合计 2,708 项通过。PyPDF2 给出弃用提示。
