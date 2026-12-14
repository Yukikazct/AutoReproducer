# 2026-10-31 本机 PDF 复现结果总账

生成时间：2026-10-31 13:00:18 +0800；快照：最终。

本轮截止 13:00，长任务收尾检查点 12:50。以本机实际执行为准，不处理 CI。

已保存 10 份终态回执；作者执行成功 7 次，归并为 4 篇论文、6 个论文/数据集结果。当前进行中 0 项；严格验证通过 0 项。

同一论文的重复回归不重复计篇数。作者示例完成、AI 普通复现判断、论文可比较程度与严格独立验证分开记录。

## 各论文和数据集的最新结果

| 论文 / 数据集 | 最新成功运行 | 普通判断 | 论文比较 | 严格验证 | 清理 | 最新尝试 |
| --- | --- | --- | --- | --- | --- | --- |
| SGC / cora | [09:14:03](</D:/code/AutoReproducer/AutoReproducer/data/reports/Simplifying_Graph_Convolutiona_20261031_091413.md>) | ai_partially_reproduced | partial | not_requested | released | 09:14:03 作者执行完成 (COMPLETED) |
| GPR-GNN / cora | [09:24:02](</D:/code/AutoReproducer/AutoReproducer/data/reports/Adaptive_Universal_Generalized_20261031_092411.md>) | ai_reproduced | partial | not_requested | released | 09:24:02 作者执行完成 (COMPLETED) |
| SUOD / cardio | [11:14:44](</D:/code/AutoReproducer/AutoReproducer/data/reports/SUOD_Accelerating_Large-Scale_20261031_111456.md>) | author_code_completed | unavailable | not_requested | released | 11:14:44 作者执行完成 (COMPLETED) |
| GLNN / cora | [12:03:44](</D:/code/AutoReproducer/AutoReproducer/data/reports/Graph-less_Neural_Networks_Te_20261031_120354.md>) | ai_reproduced | partial | not_requested | released | 12:03:44 作者执行完成 (COMPLETED) |
| GLNN / citeseer | [12:14:52](</D:/code/AutoReproducer/AutoReproducer/data/reports/Graph-less_Neural_Networks_Te_20261031_121504.md>) | ai_reproduced | partial | not_requested | released | 12:14:52 作者执行完成 (COMPLETED) |
| GLNN / pubmed | [12:25:56](</D:/code/AutoReproducer/AutoReproducer/data/reports/Graph-less_Neural_Networks_Te_20261031_122607.md>) | ai_partially_reproduced | partial | not_requested | released | 12:25:56 作者执行完成 (COMPLETED) |

## SGC / cora

最新成功回执：[receipt.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/morning_sgc_isolated_1793409243008119900/receipt.json>)；报告：[运行报告](</D:/code/AutoReproducer/AutoReproducer/data/reports/Simplifying_Graph_Convolutiona_20261031_091413.md>)。

作者版本 `2c7a2727e82e462d8ef9d6e57f0b08888e16488f`；终态 `COMPLETED`，普通状态 `ai_partially_reproduced`，比较 `partial`，`paper_metrics_verified=false`，严格验证 `not_requested`；环境 `released`。

应用源码在运行中变化：`False`；作者修复副本：`False`；源码修复状态：`not_needed`。

原始作者命令 `train_sgc_cora`，cwd `.`：

```json
["python", "citation.py", "--dataset", "cora", "--tuned", "--no-cuda"]
```

| 步骤 | 指标 | 值 | 标准差 | 单位 | 划分 | 汇总 | 次数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train_sgc_cora | accuracy | 0.794 | 未确认 |  | validation | 未确认 | 未确认 |
| train_sgc_cora | accuracy | 0.81 | 未确认 |  | test | 未确认 | 未确认 |

本机审核回执：[morning_sgc_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/morning_sgc_audit_20261031.json>)。

## GPR-GNN / cora

最新成功回执：[receipt.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/gpr_all_quote_faults_1793409842529343300/receipt.json>)；报告：[运行报告](</D:/code/AutoReproducer/AutoReproducer/data/reports/Adaptive_Universal_Generalized_20261031_092411.md>)。

作者版本 `4e0a7ee5435058b70eaec3c23c55fb96dc37f2d5`；终态 `COMPLETED`，普通状态 `ai_reproduced`，比较 `partial`，`paper_metrics_verified=false`，严格验证 `not_requested`；环境 `released`。

应用源码在运行中变化：`False`；作者修复副本：`False`；源码修复状态：`not_needed`。

原始作者命令 `gprgnn_cora_sparse`，cwd `src`：

```json
["python", "train_model.py", "--RPMAX", "100", "--net", "GPRGNN", "--train_rate", "0.025", "--val_rate", "0.025", "--dataset", "cora", "--lr", "0.01", "--alpha", "0.1"]
```

| 步骤 | 指标 | 值 | 标准差 | 单位 | 划分 | 汇总 | 次数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gprgnn_cora_sparse | accuracy | 79.4315 | 1.6312 |  | test | mean | 100 |
| gprgnn_cora_sparse | accuracy | 80.7206 | 未确认 |  | validation | mean | 100 |

本机审核回执：[gpr_all_quote_faults_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/gpr_all_quote_faults_audit_20261031.json>)。

## SUOD / cardio

最新成功回执：[receipt.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/suod_literal_observations_1793416484927650200/receipt.json>)；报告：[运行报告](</D:/code/AutoReproducer/AutoReproducer/data/reports/SUOD_Accelerating_Large-Scale_20261031_111456.md>)。

作者版本 `306c07e2a300089de44b1dfbc474e2abeb8e0212`；终态 `COMPLETED`，普通状态 `author_code_completed`，比较 `unavailable`，`paper_metrics_verified=false`，严格验证 `not_requested`；环境 `released`。

应用源码在运行中变化：`False`；作者修复副本：`False`；源码修复状态：`not_needed`。

本项完成的是选定作者 demo；本次示例不覆盖整篇论文全部基准实验。

原始作者命令 `train_suod_full`，cwd `examples`：

```json
["python", "demo_full.py"]
```

没有语义已确认、可比较的 `metric_records`；不据作者直接打印的数字升级判断。

作者字面观测值另存，未确认语义/单位，不参与论文指标配对：

| 原始行标签 | 原始输出标签 | 数值原文 | 来源 |
| --- | --- | --- | --- |
|  | Fit time | 33.43092727661133 | train_suod_full:stdout:5 |
|  | Approximation time | 69.00792860984802 | train_suod_full:stdout:7 |
|  | Predict time | 57.821640729904175 | train_suod_full:stdout:10 |
|  | Decision Function time | 60.31161093711853 | train_suod_full:stdout:13 |
|  | Orig Fit time | 32.94024634361267 | train_suod_full:stdout:16 |
|  | Orig Predict time | 19.146719217300415 | train_suod_full:stdout:18 |
|  | Orig decision_function time | 19.695602655410767 | train_suod_full:stdout:20 |
| orig | ROC | 0.9126 | train_suod_full:stdout:22 |
| orig | precision @ rank n | 0.4595 | train_suod_full:stdout:22 |
| new | ROC | 0.9272 | train_suod_full:stdout:23 |
| new | precision @ rank n | 0.527 | train_suod_full:stdout:23 |
| orig moa | ROC | 0.9146 | train_suod_full:stdout:24 |
| orig moa | precision @ rank n | 0.4595 | train_suod_full:stdout:24 |
| new moa | ROC | 0.9324 | train_suod_full:stdout:25 |
| new moa | precision @ rank n | 0.5405 | train_suod_full:stdout:25 |

本机审核回执：[suod_literal_observations_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/suod_literal_observations_audit_20261031.json>)；[suod_literal_observations_values_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/suod_literal_observations_values_audit_20261031.json>)。

## GLNN / cora

最新成功回执：[receipt.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/glnn_direct_api_repair_1793419424149505100/receipt.json>)；报告：[运行报告](</D:/code/AutoReproducer/AutoReproducer/data/reports/Graph-less_Neural_Networks_Te_20261031_120354.md>)。

作者版本 `80d0f8ea66ad49b27336f9c02691ca16a6dc1dd2`；终态 `COMPLETED`，普通状态 `ai_reproduced`，比较 `partial`，`paper_metrics_verified=false`，严格验证 `not_requested`；环境 `released`。

应用源码在运行中变化：`False`；作者修复副本：`True`；源码修复状态：`succeeded`。

原始作者命令 `teacher`，cwd `.`：

```json
["python", "train_teacher.py", "--exp_setting", "tran", "--teacher", "SAGE", "--dataset", "cora", "--num_exp", "10", "--max_epoch", "200", "--patience", "50", "--save_results"]
```

原始作者命令 `student`，cwd `.`：

```json
["python", "train_student.py", "--exp_setting", "tran", "--teacher", "SAGE", "--dataset", "cora", "--num_exp", "10", "--max_epoch", "200", "--patience", "50", "--save_results"]
```

| 步骤 | 指标 | 值 | 标准差 | 单位 | 划分 | 汇总 | 次数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| teacher | accuracy | 0.8066 | 0.0128 | fraction | test | mean | 10 |
| student | accuracy | 0.8009 | 0.0145 | fraction | test | mean | 10 |

本机审核回执：[glnn_direct_api_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_direct_api_audit_20261031.json>)；[glnn_direct_api_independent_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_direct_api_independent_audit_20261031.json>)；[glnn_direct_api_offline_metrics_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_direct_api_offline_metrics_20261031.json>)；[glnn_direct_api_prediction_evidence_20261031_manifest.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_direct_api_prediction_evidence_20261031_manifest.json>)。

## GLNN / citeseer

最新成功回执：[receipt.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/glnn_citeseer_local_1793420092727531700/receipt.json>)；报告：[运行报告](</D:/code/AutoReproducer/AutoReproducer/data/reports/Graph-less_Neural_Networks_Te_20261031_121504.md>)。

作者版本 `80d0f8ea66ad49b27336f9c02691ca16a6dc1dd2`；终态 `COMPLETED`，普通状态 `ai_reproduced`，比较 `partial`，`paper_metrics_verified=false`，严格验证 `not_requested`；环境 `released`。

应用源码在运行中变化：`False`；作者修复副本：`True`；源码修复状态：`succeeded`。

原始作者命令 `teacher_citeseer_tran`，cwd `.`：

```json
["python", "train_teacher.py", "--exp_setting", "tran", "--teacher", "SAGE", "--dataset", "citeseer", "--num_exp", "10", "--max_epoch", "200", "--patience", "50", "--save_results"]
```

原始作者命令 `student_citeseer_tran`，cwd `.`：

```json
["python", "train_student.py", "--exp_setting", "tran", "--teacher", "SAGE", "--dataset", "citeseer", "--num_exp", "10", "--max_epoch", "200", "--patience", "50", "--save_results"]
```

| 步骤 | 指标 | 值 | 标准差 | 单位 | 划分 | 汇总 | 次数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| teacher_citeseer_tran | accuracy | 0.7045 | 0.0152 | fraction | test | mean | 10 |
| student_citeseer_tran | accuracy | 0.7076 | 0.0123 | fraction | test | mean | 10 |

本机审核回执：[glnn_citeseer_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_citeseer_audit_20261031.json>)；[glnn_citeseer_independent_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_citeseer_independent_audit_20261031.json>)；[glnn_citeseer_offline_metrics_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_citeseer_offline_metrics_20261031.json>)；[glnn_citeseer_prediction_evidence_20261031_manifest.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_citeseer_prediction_evidence_20261031_manifest.json>)。

## GLNN / pubmed

最新成功回执：[receipt.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/glnn_pubmed_local_1793420756248705200/receipt.json>)；报告：[运行报告](</D:/code/AutoReproducer/AutoReproducer/data/reports/Graph-less_Neural_Networks_Te_20261031_122607.md>)。

作者版本 `80d0f8ea66ad49b27336f9c02691ca16a6dc1dd2`；终态 `COMPLETED`，普通状态 `ai_partially_reproduced`，比较 `partial`，`paper_metrics_verified=false`，严格验证 `not_requested`；环境 `released`。

应用源码在运行中变化：`False`；作者修复副本：`True`；源码修复状态：`succeeded`。

报告文字的独立复核约束：

- teacher 与 student 均实际执行 10 个不同随机种子。原 AI 文字把一次流水线调用表述成“单次执行结果与论文十次随机种子均值比较”，不得将其转述成单 seed 实验。
- 数值差异归因于硬件或随机性的说法仍是未经独立证实的 AI 解释，不作为实验因果结论。
原始 assessment 和报告保持原样；普通状态仍为 `ai_partially_reproduced`。这些措辞约束不表示训练失败，也不消除论文列定位、单位和划分证据的未决项。

原始作者命令 `teacher`，cwd `.`：

```json
["python", "train_teacher.py", "--exp_setting", "tran", "--teacher", "SAGE", "--dataset", "pubmed", "--num_exp", "10", "--max_epoch", "200", "--patience", "50", "--save_results"]
```

原始作者命令 `student`，cwd `.`：

```json
["python", "train_student.py", "--exp_setting", "tran", "--teacher", "SAGE", "--dataset", "pubmed", "--num_exp", "10", "--max_epoch", "200", "--patience", "50", "--save_results"]
```

| 步骤 | 指标 | 值 | 标准差 | 单位 | 划分 | 汇总 | 次数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| teacher | accuracy | 0.7578 | 0.0238 | fraction | test | mean | 10 |
| student | accuracy | 0.7666 | 0.0245 | fraction | test | mean | 10 |

本机审核回执：[glnn_pubmed_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_pubmed_audit_20261031.json>)；[glnn_pubmed_independent_audit_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_pubmed_independent_audit_20261031.json>)；[glnn_pubmed_offline_metrics_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_pubmed_offline_metrics_20261031.json>)；[glnn_pubmed_prediction_evidence_20261031_manifest.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/glnn_pubmed_prediction_evidence_20261031_manifest.json>)。

## 全部尝试及保留的失败、取消

| 启动时间 | 论文 / 数据集 | 状态 | 终态 | 环境 | 回执或进度 |
| --- | --- | --- | --- | --- | --- |
| 09:11:01 | SGC / 未确认 | 外部中断，无回执 | BUILD_ENV | unknown | [进度记录](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/morning_sgc_citation_1793409061079344800/progress.jsonl>) |
| 09:14:03 | SGC / cora | 作者执行完成 | COMPLETED | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/morning_sgc_isolated_1793409243008119900/receipt.json>) |
| 09:16:59 | GPR-GNN / cora | 已取消 | ERROR | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/morning_gpr_feedback_1793409419953044400/receipt.json>) |
| 09:24:02 | GPR-GNN / cora | 作者执行完成 | COMPLETED | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/gpr_all_quote_faults_1793409842529343300/receipt.json>) |
| 10:07:52 | SUOD / cardio | 失败或未完成 | ERROR | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/suod_cardio_author_demo_1793412472776355800/receipt.json>) |
| 10:41:41 | SUOD / cardio | 作者执行完成 | COMPLETED | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/suod_windows_record_path_1793414501774592000/receipt.json>) |
| 11:14:44 | SUOD / cardio | 作者执行完成 | COMPLETED | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/suod_literal_observations_1793416484927650200/receipt.json>) |
| 11:35:53 | GLNN / cora | 失败或未完成 | ERROR | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/glnn_multistep_local_1793417753414632600/receipt.json>) |
| 12:03:44 | GLNN / cora | 作者执行完成 | COMPLETED | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/glnn_direct_api_repair_1793419424149505100/receipt.json>) |
| 12:14:52 | GLNN / citeseer | 作者执行完成 | COMPLETED | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/glnn_citeseer_local_1793420092727531700/receipt.json>) |
| 12:25:56 | GLNN / pubmed | 作者执行完成 | COMPLETED | released | [终态回执](</D:/code/AutoReproducer/AutoReproducer/.tmp/pdf_progress_20261031/glnn_pubmed_local_1793420756248705200/receipt.json>) |

- `morning_sgc_citation_1793409061079344800`：早晨在作者执行前被外部中断；无终态回执；清理仍未知，原依赖根没有复用。

- `morning_gpr_feedback_1793409419953044400`：interrupted; 代理已停止本任务

- `suod_cardio_author_demo_1793412472776355800`：作者训练或独立评估未完整结束：依赖安装失败（已尝试 1 轮），无法在本地环境执行:

- `glnn_multistep_local_1793417753414632600`：AttributeError: module 'dgl.dataloading' has no attribute 'NodeDataLoader'. Did you mean: 'DataLoader'?
  - 源码修复第 1 轮 `rejected`：兼容补丁改变了变量、字面量、运算、控制流、依赖或训练/划分/评测结构：train_and_eval.py
  - 源码修复第 2 轮 `rejected`：exact edit occurrence count mismatch in train_and_eval.py, edit 1: requested 1, actual 2; before='dataloader = dgl.dataloading.NodeDataLoader('. Each edit replaces ALL matches; do not duplicate or overlap a replaced fragment. Remaining counts at this failure state (later edits may change after earlier replacements): edit 1: requested 1, actual 2; edit 2: requested 1, actual 3; edit 3: requested 1, actual 1; edit 4: requested 1, actual 1; edit 5: requested 1, actual 3

## 证据边界

- `ai_reproduced` 仅是本次实际执行实验的普通 AI 判断；不等于整篇论文或严格独立验证通过。
- 单次 SGC 结果与论文多次均值的口径不同；GPR-GNN 的运行间标准差与论文置信区间分别保留。
- SUOD 同一 cardio 作者 demo 的多次成功只记一项；字面 ROC 标签、精度限定词和时间标签保留原文，不猜含义、单位或加速结论。
- GLNN 兼容修复副本与原始源码分开记录。已有离线回执所覆盖的复算使用源码和 seed 重建划分，未保存运行时 mask，不升级生产严格验证状态。
- GLNN 原生产修复 ZIP 不含预测 NPZ；另建的本地补充预测包包含预测、日志、epoch 曲线及清单，不含完整模型环境。
- GLNN/Pubmed 两阶段各 10 个种子已经核对；保留 ai_partially_reproduced。原 AI 对单次调用与单种子口径的混用，以及硬件/随机性因果解释，由独立审核约束补充说明，原报告不改。
- 无终态回执的外部中断、尚在进行或只完成材料准备的候选均不计为作者执行成功。

机器可读总账：[local_repro_summary_20261031.json](</D:/code/AutoReproducer/AutoReproducer/.tmp/local_repro_summary_20261031.json>)。输出已用当前授权测试密钥在内存做精确匹配检查，未写入凭据。
