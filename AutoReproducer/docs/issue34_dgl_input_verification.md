# DGL 作者数据来源核验

2026 年 12 月 12 日复核了 DGL 1.1.2 的 Cora、Citeseer 和 Pubmed 原生加载器。固定 GCN 数据和公开划分即使完全一致，作者机器上的已处理缓存仍可能含有不同的特征、标签或边。现在报告分别显示 raw 文件、公开掩码、原生节点数据和逐边拓扑的比较结果。[核验收据](evidence/issue34_dgl_processed_inputs_20261212.json)

## 原生输入与固定基准

观察器在作者调用的构造器中记录数据集类、作用域、冻结源码、构造相对于首次优化器更新的顺序，以及 8 个 raw 文件和 2 个 processed 文件的大小与 SHA-256。作者进程收尾和父进程验证阶段重新读取文件并核对摘要。观察器直接读取原生图，不触发取样时的作者变换。[构造器观测](../src/experiments/observe_datasets.py) · [父进程复核](../src/runtime_dataset_evidence.py)

独立参考来自固定版本的 8 个 Planetoid 文件。推导脚本先逐一校验 Git 文件摘要，再按原始节点顺序重排测试数据、扩展 Citeseer 的孤立节点、归一化特征并还原标签。每条有向边按起点、终点排序，以小端 64 位整数对计算 SHA-256，重复边和自环均参与散列。原生图与参考采用相同的字节表示。[参考推导脚本](../scripts/derive_dgl_benchmark.py) · [上游数据](https://github.com/tkipf/gcn/tree/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn/data) · [DGL 1.1.2 处理步骤](https://github.com/dmlc/dgl/blob/1.1.2/python/dgl/data/citation_graph.py)

| 原生数据 | 节点 | 有向边 | 特征维数 | 类别 | 实测结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| Cora | 2,708 | 10,556 | 1,433 | 7 | raw、掩码、特征、标签和拓扑一致 |
| Citeseer | 3,327 | 9,228 | 3,703 | 6 | raw、掩码、特征、标签和拓扑一致 |
| Pubmed | 19,717 | 88,651 | 500 | 3 | raw、掩码、特征、标签和拓扑一致 |

Cora 的原始特征为二值矩阵。DGL 通过每行非零元素个数的倒数归一化。NumPy 1.26.4 的标量路径与 AVX-512 向量路径在 492 行上相差一个 float32 舍入单位。推导脚本从同一组固定原始文件计算两份完整矩阵的 SHA-256，核验时要求实测摘要与其中一份完全相同。

Cora 同时与单独下载的官方 DGL ZIP 逐成员比较。Citeseer 和 Pubmed 的原生构造使用上述已校验的固定 Git 文件。默认参考采用双向边和原节点顺序。报告会说明作者启用的节点重排、单向边或取样变换。旧收据缺少边端点时，单凭边数无法核验拓扑，报告保留未知。

## 独立验收与归档回放

**TGS 的历史独立验收发生在 12 月 2 日。** 当时的前后资格检查均通过，研究人员从另一篇原始 PDF 选定作者命令，产品观察器记录了五个种子、28,140 次更新、真实 DGL 输入以及训练后文件复核。论文第 5 页将 Cora 和 Citeseer 的划分指向 GCN，第 6 页报告的 Cora 规模与观察一致。注册表随后将 TGS 归为回归样本。该次使用了手工选定的作者命令。[TGS 原始收据](evidence/tgs_dgl_input_acceptance_20261202.json) · [论文登记历史](paper_acceptance_registry.json)

12 月 12 日重新获取相同 PDF 和固定提交的作者加载器，核对 PDF SHA-256 与原 Windows 检出的源码 SHA-256，在 CPU 上执行原加载函数。作者函数返回的特征、标签及三个掩码与 12 月 2 日的运行逐字节一致，本次实际返回图的 10,556 条边也与固定参考一致。12 月 2 日的收据仅记录边数。此次回放验证加载路径，没有新训练或新增论文指标。[作者源码](https://github.com/LirongWu/TGS/blob/2c449e7b4855be64f1e5ce8d2f4e47a48c2b1cc7/code/dataset.py) · [回放收据](evidence/issue34_dgl_processed_inputs_20261212.json)

**CCA-SSG 使用 10 月 16 日回归运行的原始文件。** 该运行完成 2,050 次更新。本次按归档大小和 SHA-256 重验 10 个文件，并从匹配该次摘要的原始 DGL 二进制读取节点数据及完整边端点。raw、公开掩码、节点数据与拓扑全部匹配固定参考。原 10 月 12 日网页任务仍保留当时的数据来源状态。[10 月 12 日记录](ccassg_author_execution_20261012.json) · [10 月 16 日运行](evidence/ccassg_dgl_dataset_regression_20261016.json) · [本次回放](evidence/issue34_dgl_processed_inputs_20261212.json)

## 运行验证

在 Windows x64 的 CPython 3.11.9、DGL 1.1.2、PyTorch 2.5.1 CPU 环境中，原生预检通过，两个专项文件共 78 项通过、零跳过。负例重写了实际 DGL 缓存中的一个特征、一个标签和一条边的终点。节点数、边数、raw 与掩码仍匹配，节点数据和拓扑两个分项均报告差异。[专项测试](../tests/test_dgl_runtime_dataset_evidence.py) · [来源比较测试](../tests/test_runtime_dataset_reference.py)

在项目目录和相同版本的 NumPy、SciPy 环境中运行下列命令可以从固定上游 Git 文件重新推导某个数据集的参考摘要。

```sh
python scripts/derive_dgl_benchmark.py --dataset cora
```

`--raw-dir` 可指向已有的上游 `gcn/data` 目录。DGL 原生测试环境及测试依赖准备方式见[原生 CPU 工作流](../../.github/workflows/native-runtime.yml)。
