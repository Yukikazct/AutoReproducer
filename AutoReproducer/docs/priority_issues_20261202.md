# P0 至 P2 修复与验证

本次按公开 issue 的标题及维护者评论确定范围。#74 的优先级来自维护者的 P0 评论。#27、#30、#41、#78 为 P1，#34 为 P2。

## 12 月 4 日验收进展

**AdaGCN / Citeseer。** 冻结版本 `486721b` 的真实网页拒绝了 APPNP 的严格协议。附录 A.6 的早停耐心值为 100、最多 10,000 轮，README 使用 300 和 500。静态预检遗漏了这项差异。随后作者命令完成 100 次训练和 50,000 次 CUDA 更新，stdout 的 100 个测试准确率给出均值 75.465573%。作者报告 75.47% ± 0.37 个百分点，论文第 7 页表 2 为 75.41% ± 0.35 个百分点，两侧误差均为 95% bootstrap 置信区间半宽。此次独立模型重载数为零。实时页与历史页的 Markdown 和 ZIP 的七个成员逐字节一致，18 项清理检查通过。[网页及离线回放](evidence/adagcn_appnp_citeseer_browser_20261204.json)

原网页配对的列和指标均为 `unknown`。`20cbf91` 用同一 PDF 的物理列位置核对原文拆词、数值边界和题注。在原提案上回放后，四列中的 Citeseer 与 accuracy 均可确认，参考差值为 +0.06 个百分点。AdaGCN 已录为回归样本。#30 与 #41 的新 PDF 严格验收继续跟踪。

**#27 普通网页。** 在冻结产品上首次上传 AKGNN PDF，网页定位作者仓库并执行 `python train_cora.py`。Cora 单次训练自然结束，267 次 CUDA 更新后作者打印测试准确率 84.8%。网页自动配对论文第 6 页表 1 的 84.4% ± 0.3 个百分点，实测值比论文均值高 0.4 个百分点。原报告对列头给出 `unknown`。后续用同一页和原始比较提案回放，核实了 Cora 列及单元格，指标名称仍未获得唯一引文。作者只运行一次，比较维持 `reference_only`。AI 判断为 `reproduced`，独立核验未启用，最终结论仍为 `verification_pending`。已核对刷新的历史、Markdown、ZIP 中的 6 个成员和环境释放。#27 要求在独立验收后发布关联成功运行的科研认识与工程经验子议题，12 月 4 日核查时 GitHub 子议题列表为空，仓库内已有草案。[AKGNN 网页及回放](evidence/akgnn_browser_20261204.json) · [#27 原文](https://github.com/Yukikazct/AutoReproducer/issues/27) · [子议题草案](issue27_lessons_subissue_draft.md)

**GPR-LS 作者运行。** 第一轮网页在十个 Cora 划分训练后遇到 NumPy 汇总错误。修复后的真实网页重跑原命令，十个划分全部自然结束，共 2,075 次优化器更新，作者打印测试均值 88.6207%，bootstrap 95% 置信区间半宽为 1.0673 个百分点。刷新历史后仍为同一任务。下载的 Markdown、ZIP 清单内六项和环境释放均已核对。该轮请求了增强核验，协议模型返回无效 JSON，最终完成的是普通作者后备路径，等级为 `author_code_completed`。另一次固定来源回放由 `train_mask` 的十列确认原生重复次数，并拒绝把每列 542 个验证节点当作 609 个测试节点。[GPR-LS 两轮网页记录](evidence/sgnn_ls_browser_regression_20261204.json) · [次数与样本核对](evidence/sgnn_ls_run_bound_replay_20261204.json)

**#30、#41 严格网页。** ChebNetII 的历史回归已重载十个模型并独立复算，两个 issue 的冻结后新 PDF 验收仍缺少完整通过记录。PC-Conv 首次网页在下载 Cora 时连接重置。后续用原始加载器验证了限次重试和八份原始文件哈希。CASTOR / Cornell 已进入真实网页实测，首轮读取 56 页 PDF 时，第 5/9 批模型响应截断，尚未进入训练。表 1 的参考均值为 81.67%，bootstrap 95% 置信区间半宽为 4 个百分点。验收仍须按原协议运行十个划分，在原始验证选择点保存并独立重载模型，在每个划分的全部 36 个测试节点上复算，再核对论文数值、历史和导出报告。[#30 验收条款](https://github.com/Yukikazct/AutoReproducer/issues/30) · [#41 验收条款](https://github.com/Yukikazct/AutoReproducer/issues/41) · [PC-Conv 网页](evidence/pc_conv_browser_20261204.json) · [加载器回归](evidence/pc_conv_planetoid_transport_20261204.json) · [CASTOR 原始协议](evidence/castor_static_20261204.json)

**#78 普通 PDF 资源评估。** AKGNN 的两轮评估都从原始 PDF 进入发现仓库服务，未调用 LLM 或网页。两轮各自核对 35 份仓库文件，在独立副本中测得 8 次 CUDA 优化器更新。冻结提交 `4650ecc` 在 RTX 4060 Laptop GPU 上以 4,096 MiB、120 秒预算运行探针，耗时 11.031 秒。首步后 7 次更新平均 27.41 次/秒。PyTorch 保留显存峰值为 118.00 MiB、已分配显存峰值为 92.10 MiB，训练进程内存峰值为 1,095.91 MiB。含安装和清理的服务耗时 283.94 秒。两次均确认释放环境，完整作者实验未启动。GPR-LS 的另一次静态服务评估根据冻结张量，将预计重复次数从 CLI 默认的 5 次修正为 10 次。[两轮 AKGNN 资源收据](evidence/generic_pdf_resource_probe_20261204.json) · [GPR-LS 静态评估](evidence/sgnn_ls_resource_repetitions_20261204.json)

#78 原文还要求估算最低资源、单轮及总耗时，按本机算力限制参数搜索，并量化设置缺口和复现置信度。普通仓库探针目前支持一条 Python 脚本或模块训练命令。AKGNN 的完整更新次数及重复次数未知，本次无法给出总耗时、最低显存或完整运行可行性。可配置评分保留未知项和证据覆盖率。要把种子、预处理或设备差异量化为论文偏差的成因，仍需对应的对照实验。已有预算搜索实测覆盖 Neural ODE 等固定预设，通用发现仓库入口尚不支持自动调优。[#78 原文](https://github.com/Yukikazct/AutoReproducer/issues/78) · [留出确认收据](evidence/neural_ode_budget_acceptance_20261202.json) · [通用资源探针](../src/repository_resource_probe.py)

显式选择表号的请求现可用原页引文核对方法和数据集单元格。严格协议的各次模型请求分别保留传输信息、响应摘要和解析或证据校验失败阶段，可区分请求失败、截断和无效提案。这些功能已进入 `4650ecc`。其对新 PDF 完整严格验收的影响仍待实测。[表格引文校验](../src/requested_table.py) · [协议尝试记录](../src/agents/experiment_protocol.py)

ReNode 的原始作者运行完成 15 次训练。修复双行 F1 汇总解析后，归档回放将加权 F1 78.0% 与论文的 77.0%、宏 F1 76.4% 与论文的 76.0% 分别配对。CSNA 的网页回归完成 10 个划分、830 次更新，原始结果文件哈希保持一致；作者命令没有打印可比较的汇总值。[ReNode 对照](evidence/renode_browser_20261204.json) · [CSNA 网页回归](evidence/csna_browser_20261204.json)

CASTOR 首轮触发了全文阅读和失败报告修复，已登记为回归样本。原网页只留有进度和错误记录。修复后的离线回放在同一原文区间注入截断，十段连续覆盖全部 217,629 个字符；持续失败时会保留先前已读范围和原始诊断。在原 PDF 上回放已归档的 Reader 错误，网页后端正确归档了失败报告、历史和 ZIP，四个清单成员校验通过，独立指标仍为空。[CASTOR 原试次与两项回归](evidence/castor_reader_cutoff_20261204.json)

AKGNN 也在正式网页执行了“仅评估资源”，显存上限为 1,536 MiB。八次 CUDA 更新用时 10.782 秒，跳过首次更新后平均每秒 27.61 次，PyTorch 保留和分配显存峰值分别为 118.00 和 92.10 MiB，进程内存峰值为 1,081.42 MiB。网页和历史下载的 Markdown 及两个 ZIP 的七个成员逐字节一致。任务结束后实际运行和工作进程均为零，旧历史页仍显示三个进行中操作。修复后回放同一份日志，前六条事件显示安装仍有一项待结束，全部十二条事件显示零项。历史页、资源探针及导出相关的六个测试文件共 300 项通过。[网页资源评估与导出](evidence/akgnn_browser_resource_20261204.json)

## 12 月 4 日 AdaSpec GPU 重放

从历史网页任务取出固定的 Cornell 作者命令，在 RTX 4060 Laptop GPU 和 PyTorch 2.5.1+cu121 上重放。重放前后核对了 42 个原始文件。首次启动在 `small/training.py:35` 的反向传播重现了 cuBLAS 确定性错误。程序为报错步骤设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 后重跑相同命令，原生十次实验全部结束，共观察到 2,028 次优化器更新。作者打印的测试准确率均值为 24.8555%，bootstrap 95% 置信区间半宽为 7.9249 个百分点。结果等级为 `author_code_completed`。此次使用历史实验计划，尚未验证 AdaSpec 的新 PDF 严格规划及独立模型重载。[原命令、源码摘要和日志哈希](evidence/adaspec_cuda_author_replay_20261204.json)

## 12 月 3 日交接

LW-GCN 的 Texas 网页任务按作者命令完成十个划分和 8,000 次优化器更新。原报告选中了末次准确率 89.19%。修复后按源码和逐次 stdout 核算得到均值 86.22%、标准差 4.59 个百分点，论文表 2 为 85.9% ± 5.6 个百分点，均值相差 +0.32 个百分点。此次归档回放的结果等级为 `reference_only`。[LW-GCN 网页与回放](evidence/lwgcn_browser_20261202.json)

AdaSpec 的严格规划未能生成有效 JSON。作者运行随后在第一个划分的反向传播遇到 CUDA 确定性计算所需的 cuBLAS 配置错误，任务以失败结束，依赖环境已释放。此后修复了规划器的源码预读预算；在 AdaSpec 上的完整重跑仍待验证。[AdaSpec 网页记录](evidence/adaspec_browser_20261202.json)

截至 12 月 3 日交接，#27 尚待新 PDF 从网页上传到作者输出与原论文自动配对，#30、#41 尚待新 PDF 通过独立模型重载和数值复算。当时 CSNA 已登记，尚未启动。

本次推送前，作者指标提取与比较的 674 个用例全部通过，其中 1 个用例在专用 CPU PyTorch 环境单独通过。规划与路由测试 352 项通过、42 项因原生测试环境要求跳过。候选登记测试 20 项通过。上次推送的提交 `7479733` 的远端全量 Python 回归通过；本地全量重跑仅第一组正常结束，后两组未取得完整结果。其 PR 恢复工作流的 macOS 作业因 GitHub runner 容量不足取消，执行步骤为零。[全量 Python CI](https://github.com/Yukikazct/AutoReproducer/actions/runs/46903372310) · [macOS 作业](https://github.com/Yukikazct/AutoReproducer/actions/runs/46903372175/job/143538760544)

## 分项记录

| Issue | 本次修复 | 可核对的运行结果 |
| --- | --- | --- |
| #74 | 从固定作者源码解析 README 引用的 Python 启动器，保留工作目录、完整参数和设备开关语义。 | CGNN 的 PDF 和固定源码规划用一次模型请求还原 Cora 命令。全部参数与作者启动器一致，包括 400 个 epoch、积分时间 12.1 和随机种子 1。PC-Conv 的冻结源码还验证了将 README 中仅含参数的一行绑定到唯一训练入口。只有描述、缺少可确定入口或参数的 README 仍可能在规划阶段停止。[#74 原文](https://github.com/Yukikazct/AutoReproducer/issues/74) |
| #27 | 上传后等待 PDF 提取完成。表格校验绑定原始行、列、分组和指标上下文。作者汇总值保留 stdout 引文。 | GMI 完成 21,950 次优化器更新。修复后的回放将测试准确率 82.742% 对应到表 2 的 82.7%。GCNmf 在 CiteSeer 完成 20 次测试，均值 69.545% 对应论文表 3 的 70.44%。论文用了五份缺失掩码，作者命令使用一份。 |
| #30 | ChebNetII 使用作者仓库自带的 Cora 原始输入。在支持的训练循环上，从源码推导终止条件，核验每次模型选择。 | 严格网页历史回归和较新版本的固定计划重放都完成十次训练、5,316 次更新。独立进程重载十个模型，每次评估全部 1,000 个测试节点，平均 82.44%，论文表 6 为 82.42%。较新版本使用原计划，未再次委托模型发现和生成计划。 |
| #34 | 为 DGL 原生引用数据集绑定实际读取的文件、已处理数据和公共掩码，按固定的外部来源核对。 | TGS 在 Cora 按原命令训练五个种子、完成 28,140 次更新。八个原始文件与独立下载的官方压缩包一致，140/500/1,000 个节点的掩码逐节点一致。TGS 使用独立新 PDF、手工选定原命令和产品观察器。同一对照器也核实了早先 CCA-SSG 后端实跑的原始文件和掩码。证据覆盖上述两次 DGL 输入核验。[#34 原文](https://github.com/Yukikazct/AutoReproducer/issues/34) |
| #41 | 在发现仓库及固定预设路径实测依赖健康，把原始依赖诊断关联到对应软件包。隔离检查用作者源码的 Python 导入名验证实际模块，发行名推断仅接受安装元数据提供的大小写。支持的 PDF 实验可选择模型重载、指标重算及协议核验。 | ChebNetII 有单独重载、数值比较、网页、历史、Markdown 和 ZIP 的一致性证据。HomoGCL 的 `faiss==1.7.2` 未安装成功。HNN 初次网页运行定位到 `ImageIO` 发行名与 `imageio` 导入名造成的健康检查错误。 |
| #78 | 固定预设支持资源评估、预算调优和可配置评分。普通 PDF 的仅含一条训练命令的计划新增隔离资源探针，有训练总步数依据时可用前缀测量校正耗时。在两个固定种子的留出确认完整后，报告会指出验证集候选在哪些种子上未达到增益门槛。 | Neural ODE 的 CPU 探针对完整运行预测 59.745–175.494 秒。实际 2,000 步用时 148.516 秒，峰值 RAM 272,900,096 字节，也在预测区间内。DLinear 在 ETTh1 上的 MSE 为 0.384144，论文为 0.375。 |

Neural ODE 的另一轮 CLI 实跑在 900 秒调优预算内用了 582.531 秒，完成两个候选及双种子留出确认。验证集 MAE 最低的候选把学习率改为 `0.0003`。种子 2021 的留出 MAE 从 `0.414881` 降至 `0.324626`，种子 2022 从 `0.039279` 升至 `0.115385`。最终状态为 `tested_no_gain`，修订报告用该轮真实记录重放，明确指出种子 2022 未达到门槛。[预算调优收据](evidence/neural_ode_budget_acceptance_20261202.json)

HNN 修复后在网页完成 2,001 次作者更新。归档重放提取训练损失 `0.036928` 和测试损失 `0.035915`。人工核对表 1 的 HNN 列和 `10³` 倍率后，参考值分别为 `0.037` 和 `0.036`。自动配对仍在双层列头处拒绝。SparseTSF 已按原作者读取路径恢复公开 ETTh1 文件并读出 7,825 / 2,785 / 2,785 个窗口。其 Windows 子进程在作者脚本中重复启动训练，任务在确认停滞后取消并释放环境。[HNN 回归](evidence/hnn_browser_20261202.json) · [SparseTSF 回归](evidence/sparsetsf_browser_20261202.json)

HiGCN 的真实网页运行完成 100 次 Cora 测试和 20,359 次更新，作者均值为 88.8604%。表 2 的 2-HiGCN 为 89.23%，README 示例的参数无法和该行的调优设置绑定。网页的两次比较响应都在 JSON 字符串中结束。一次同输入的独立 API 诊断确证该请求也可能耗尽 8,192 个输出 token 而没有可见正文。历史报告、下载和环境释放均核对通过。[HiGCN 原始运行及诊断](evidence/higcn_browser_20261202.json)

LON-GNN 的真实网页运行选择表 5 的 Jacobi+OrthNorm / Texas。README 将正交与可学习两种消融明确指向不同脚本。严格规划误引了可学习消融的划分，作者后备路径仍准确启动正交消融原命令。原数据按作者代码得到每轮 85 / 37 / 61 个节点，论文写的是 60% / 20% / 20%。首次前向计算遇到 PyG 2.6.1 生成的 `propagate` 缺少参数，任务保留失败状态。已核对刷新历史和下载包。[LON-GNN 网页运行](evidence/lon_gnn_browser_20261202.json)

GraphMAE 的 Cora 网页任务使用 20 个种子，完成 78,000 次优化器更新后正常结束。原网页将末轮测试值 84.00% 与表 1 的 84.2% 配对。历史页面、下载的 Markdown 和 ZIP 保留了这次选择。改进提取后，用原始 stdout 和冻结源码重放，可以分别还原最终权重的 83.97% ± 0.44 个百分点、按验证结果选权重的 83.86% ± 0.56 个百分点。逐种子的作者输出复算与两组汇总一致。在固定的 PDF 第 7 页按完整行和列复核，两项均对应表 1 的 Cora 首列 84.2% ± 0.4 个百分点。两项保留为参考比较，本次未执行独立模型重载。[GraphMAE 原网页与回放](evidence/graphmae_browser_20261202.json)

[运行与资源收据](evidence/priority_validation_20261202.json) · [ChebNetII 独立网页回归](evidence/issue30_browser_regression_20261202.json) · [ChebNetII 固定计划重跑](evidence/issue30_chebnetii_frozen_plan_execution_20261202.json) · [ChebNetII 后续发行分支试验](evidence/issue30_chebnetii_release_trials_20261202.json) · [TGS 输入来源](evidence/tgs_dgl_input_acceptance_20261202.json) · [CCA-SSG 归档复核](evidence/ccassg_archived_dgl_benchmark_20261202.json) · [GMI 指标绑定](evidence/gmi_task_metric_replay_20261202.json) · [GCNmf 表 3 比较](evidence/gcnmf_browser_replay_20261202.json) · [Feature Propagation 的标准差与标准误](evidence/feature_propagation_replay_20261202.json)

## 核验入口

| 入口 | 运行前与运行时 | 运行后的结论 |
| --- | --- | --- |
| 网页上传 PDF，运行作者代码 | 提取逐页证据并选定作者仓库、版本、命令和工作目录。缓存复用前检查依赖，记录输入来源和作者进程活动。 | 自然退出且所需步骤完成可确认作者运行完成。有论文和输出证据的指标进入比较表。设置差异、未知项或不完整引文保留在报告中。 |
| 网页上传 PDF，勾选增强独立核验 | 同一份 PDF 进入发现仓库流程，校验从原文与源码提取的协议、所选实验和模型捕获规则。 | 支持的实验独立重载模型、评估全部规定样本并复算指标，按预定容差比较。缺少协议或独立证据时保留具体原因，作者后备执行仍有自己的终态。 |
| 标题匹配及网页固定预设 | 匹配预设后使用固化的作者版本、数据和参数；依赖健康和运行资源维护在仓库或方法执行器处理。 | 依据实际选择记录准备、训练、资源评估或探针结论。单独准备、探针、评分及作者输出的数值对照各有自己的结果类型。 |
| 固定预设 CLI | `scripts/reproduce_repository.py` 将 `--profile` 和资源选项交给同一编排器，独立 CLI 测试覆盖参数转交与运行路径。 | 使用对应预设的运行、报告和释放逻辑。网页 PDF 的增强独立核验使用 PDF 发现入口。 |

资源共享层复用和磁盘清理与依赖健康检查相连。每个任务保留退出与环境释放收据，清理未确认时禁止重用该依赖根。数值等级保存在结构化结果，网页、刷新后的历史和导出报告从这些记录生成。不同数据集和机器的资源范围需各自测量。

| 核验项目 | 触发时机及失败行为 |
| --- | --- |
| 仓库身份和命令 | 执行前核对论文链接或身份审查依据、固定提交、入口、引用及命令。找不到可运行入口或固定源不完整时，在训练前报告阻塞。旧的整轮 LLM 代码审查和总结审查开关属于兼容参数。 |
| 依赖与设备 | 发现仓库、DLinear 与方法预设在准备实际环境时检查规定版本、安装位置及导入，并对适用的设备和原生模块做健康检查。检查失败时记录原诊断，依赖不可用会阻止训练。 |
| 实际数据 | 构造器加载时记录读到的文件、张量及可观察的划分，执行后复核文件和数据来源。原程序可正常结束而数据来源仍处于待核验状态。 |
| 论文协议与独立模型核验 | 选择增强独立核验后，协议及模型捕获规则在执行之前审核。严格规划不可用时保留原因，允许作者后备运行。独立重载、测试样本和数值规则都通过后才确认严格结果。 |
| 论文数值比较与清理 | 训练结束后绑定输出指标和论文原文或表格。协议差异或证据不足保留在结论中。生成报告后回收所属环境，历史恢复展示当时的运行与清理状态。 |

[编排与路由](../src/orchestrator.py) · [PDF 路由](../src/pdf_input.py) · [作者执行与证据归档](../src/discovered_repository_reproduction.py) · [独立核验](../src/strict_validation.py) · [依赖和缓存](../src/agents/code_executor.py) · [生命周期](../src/environment_lifecycle.py) · [固定预设 CLI](../scripts/reproduce_repository.py)

## 测试状态

在 `4650ecc` 的 Windows / CPython 3.12 上，使用原生 PyTorch CPU 测试依赖，对本次改动关联的 26 个测试文件执行合并回归，1,211 项全部通过，耗时 487.55 秒。

在 `6e1f253` 上对全文阅读、失败报告归档、PDF 入口、浏览器审计、任务恢复和环境释放等 11 个测试文件执行回归，509 项全部通过，耗时 50.17 秒。此组与前述回归有重叠。

`0da1e1b` 在 Windows / CPython 3.12 上通过了 12 个测试文件中的 423 项。用 AKGNN 原网页数据和五份冻结源码回放，确认每个实际执行的 epoch 调用一次优化器。七个预热后更新间隔给出的每轮时长估计为 0.026–0.060 秒，原生早停使完整步数和总耗时保持未知。[来源及估算](evidence/akgnn_browser_resource_20261204.json)

Windows 系统编码的旧 PR 检查中，一项依赖超时测试在子进程输出第一行之前到达 0.8 秒时限。给解释器启动引入 1.1 秒延迟即可重现相同断言。修复后的测试先等待真实子进程进入目标阶段，再检查超时、已输出日志和后代进程释放。四个相关场景在同样延迟下均已通过。[原失败检查](https://github.com/Yukikazct/AutoReproducer/actions/runs/47309984478/job/144962564974)

Windows / CPython 3.12.10 在干净 `2dc80a0` 检出运行了全部 298 个测试模块。测试分三次进程执行，共采集 7,894 个互不重复的用例，结果为 **7,694 通过、200 跳过、0 失败**。无分段采集也得到 7,894 个用例。采用分段是在前一版全量进程报告 Windows 原生访问异常后隔离进程，单独重跑的严格核验测试已通过。

`ef4f318` 的推送工作流四个平台全绿。同源码的 PR 在 Windows / Python 3.11 本地编码模式下出现一次取消计费回归断言失败；该 job 的 UTF-8 测试及同提交推送的两种编码测试均通过。失败归档未保存 worker 的诊断，具体原因仍待确认。[推送四矩阵](https://github.com/Yukikazct/AutoReproducer/actions/runs/46855894172) · [PR 失败用例](https://github.com/Yukikazct/AutoReproducer/actions/runs/46855904499/job/143372252443)

`2dc80a0` 的推送和 PR 六个 CI 工作流全部成功。在相同提交的干净检出，原生 DGL 输入与独立来源测试 76 项通过，依赖维护和缓存生命周期测试 45 项通过。随后针对 Windows 文件共享冲突的计费修复有 182 项通过、1 项跳过；作者运行汇总修复有 354 项通过、1 项跳过。这些定向测试组与全量统计存在重叠。[全量 CI](https://github.com/Yukikazct/AutoReproducer/actions/runs/46860877550) · [原生 CI](https://github.com/Yukikazct/AutoReproducer/actions/runs/46860877814) · [恢复与报告 CI](https://github.com/Yukikazct/AutoReproducer/actions/runs/46860877341)
