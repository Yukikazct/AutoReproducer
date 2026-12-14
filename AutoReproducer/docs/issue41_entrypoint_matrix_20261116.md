# #41 入口能力矩阵（2026-11-16 源码盘点）

本文件记录当前调用链和已有证据的边界，不是一份新的实验验收回执。盘点对象是产品源摘要 `889cbf5fc17141b3a4ac49fae8a394c567f36988242824fc87b5b6895ee089f4` 的 214 个文件；未运行 pytest、安装依赖、训练或调用模型 API。配套机器可读记录见 [portable JSON](evidence/issue41_entrypoint_matrix_20261116.json)。

PDF、标题匹配预设、固定预设是**路线选择**；网页和 CLI 是**调用界面**，不能将五行当成五套独立后端或五份成功证据。下文的“已接入”只说明源码接线，“测试定义”只说明存在何种检查；只有标明 source 的保存回执才是已执行证据。

## 统一矩阵

| 入口 | 审核开关及实际时机 | 安装健康、设备 | 数据、划分、参数、重复、权重 | 独立重载与论文比较 | 输出与资源维护 |
|---|---|---|---|---|---|
| PDF | 默认普通作者执行；通用 PDF 可显式 `strict_validation=true`。严格请求跳过已知标题/仓库预设路由。严格计划训练前做协议与独立语义审核；普通路线禁用旧 `use_llm_review` / result-review，但执行后仍可生成有引用的论文比较和 AI 分析。严格规划不支持时保留 `unavailable` 原因并运行普通作者命令，不能据运行完成声称严格通过。[S1–S4, S7] | generic 环境强制 `dependency_health_check=True`；安装/缓存激活前检查固定版本、导入来源和相关原生小算子。普通 `native_preflight` 是版本记录，`native_probe_pass=null, checks=disabled`；strict 另做冻结 CPU/CUDA 上真实前后向、优化器及 NumPy 检查。前者关闭不代表安装健康关闭。[S5, S8–S10] | 普通路线保留作者命令与来源记录，可观测作者运行时 raw 输入；processed 图、论文完整划分/重复/权重不能由输入 hash 自动证明。严格路线先绑定 PDF、不可变仓库、完整协议和数据证据，运行中捕获更新数/完整 test/原生重复/作者选权重，再事后对账；能力仅限支持的 capture 合同。[S4, S6, S11–S13] | 普通比较依作者输出，不是独立模型预测，`paper_metrics_verified=False`。strict 另进程重载原作者模型和每次导出的权重/输入，核对预测、NumPy/Torch 指标、作者日志及冻结论文数值/容差；协议通过和数值达标分别报告。[S7, S12–S14] | 报告、执行详情、result/历史/MD/ZIP 共享持久化结果。通用生命周期在开始前释放旧自有环境、报告保存后释放本次环境，再回写清理/最终结论。清理不受 review/strict 开关控制。[S17–S20] |
| 标题匹配预设 | 只对三个规范化后的**完整标题精确匹配**，转成固定 profile；不是相似标题或搜索结果背书。旧 review 标志不能恢复审核。通用 strict 与显式 profile 不兼容；仅标题的 strict 请求不会偷偷选择预设。[S1–S3, T1–T3] | 继承固定预设的安装健康；CPU/CUDA 由 profile 固定，未在本盘点实跑设备。[S15–S16] | 继承对应 profile 的冻结源码/数据和参数；声明不等于本次运行已独立验证。[S15–S16, S21] | 当前继承固定预设的执行完成判定，未调度独立评估或完整论文数值审核。[S15–S16, S21] | 与固定预设共用报告与自动释放。通过网页调用才有网页下载和历史；直接 Python 调用保存后端文件。[S17–S20] |
| 固定预设 | repository service 移除独立 check 步骤，method service 只保留 train；作者训练不设 elapsed-time deadline；`use_llm_review` 等旧标志无效。`prepare_only` 不安装/训练；方法预设另支持 `prepare_environment`，该结果明确尚未训练且未单独核验所选设备。[S15–S16, T2] | 两类 service 均覆盖 profile 设置，强制健康 `True`。准备失败阻止作者步骤；方法路线训练前另调用准备 runner。安装 probe 主要验证 CPU 原生小算子，不能替代 CUDA 实验训练检查。[S8–S9, S15–S16, T4] | 固定 revision、数据 hash/解析或解析式轨迹、profile 参数可以审计。DLinear 的原 train-and-eval 命令仍包含作者早停/选权重行为；方法路线只调度 `kind=train`，没有后续独立协议验证。[S15–S16, S21] | 当前终态用 `completed_execution`，结论为 `author_code_completed`、`is_reproduced=null`、`paper_metrics_verified=False`。DLinear `validate_repository` 及方法 adapter 的 evaluator/validator 虽保留，当前 service 不调用，不能把配置文案/旧实跑当成本轮独立验证。[S15–S16, S21] | 保存 spec、repo、dataset、plan、environment、execution、report/result 等；健康/审核开关不能绕过生命周期释放。准备模式也不构成训练成功。[S15–S20] |
| 网页 | generic 真实 PDF 且无 profile/corpus 时才显示增强独立核验；默认 false，与源码自动修复互斥。标题/已知 PDF/profile/Mock 等路线不能借用残留 strict 选项。后台透传模式；generic PDF/ReZero 使用自有 worker，其他路线仍需按实际 backend 路由判断。[S22–S23, T3] | 健康由后端路线设置，没有网页健康关闭选项。worker 恢复/运行解释器与训练设备是两层；worker 启动成功不是 CUDA 训练通过。[S8–S10, S15–S16, S22–S23] | 网页方法/数据集输入是选择作者原实验，不授权更改论文协议；数据和参数能力继承后端路线。[S22, S4, S15–S16] | 界面本身不增加独立科学证据。strict 要同时满足 backend `verified`、独立结果与报告一致性；ordinary 网页成功仍可能只得到 `reference_only` 比较。[S14, S18–S20, E2] | live/history 使用保存结果及同一报告 revision；MD/ZIP 带证据与 manifest。owner/supervisor 清理回执匹配后才公开完成；取消/失败保存失败边界。已有源码/测试接线不等于当前版本已完成真实下载重连。[S18–S20, S23, T6, E2–E4] |
| CLI | 预设 CLI `scripts/reproduce_repository.py --profile …` 仅走固定 profile，无 `--pdf` 或 `--strict-validation`；隐藏 review flags 无效。辅助 `scripts/real_e2e.py [PDF]` 传普通 PDF 请求。`verify_browser_pdf_holdout.py --strict-validation` 是驱动真实网页的验收工具，不能计作另一条直接 strict CLI 后端。[S24–S26] | 继承所调后端安装健康/设备能力；预设脚本按 runtime_requirement 准备 owned worker，作者运行 timeout 为 None。退出 0 只表示后端完成且 result_level 非 failed，不代表论文指标验证。[S24] | profile CLI 继承固定参数和数据；PDF 辅助脚本继承普通 PDF 分支，没有独立模式参数。Python API 可传通用 strict 请求，但它是编程接口。[S1, S24–S26] | profile CLI 当前无独立 checkpoint 复算。网页验收脚本可要求 strict 独立证据、报告比较或 fresh eligibility，这些要求分别检查，不能相互替代。[S24–S26] | CLI 保存后端报告/result；不直接生成一次网页下载/重连证明。直接 Python/CLI 也被 `release_run_environment` 装饰器覆盖；owned worker 等退出确认后释放。[S17, S24] |

## 检查发生在哪一阶段

| 检查 | 实际阶段与覆盖范围 | 不能据此推出 |
|---|---|---|
| 安装健康 | `RepositoryRunner.run` 在任何作者步骤之前检查/准备依赖；ready 缓存也重新 probe，安装后健康通过才发布 ready。`-I` probe 使用所选训练解释器，marker 由该解释器求值，拒绝全局包遮蔽缺包，记录版本/导入/native 失败及修复。[S8–S9, T4] | 不能从 pip exit 0 推出环境健康；不能从 CPU 小算子推出 CUDA 训练可用。 |
| 普通 preflight | 安装健康之后，记录 torch/numpy 版本与请求设备；明确 `native_probe_pass=None`、`checks=disabled`。[S5, S10, T5] | 不能标成实际冻结设备的 strict 原生运算通过，也不能说整个安装健康已关闭。 |
| strict 确定性与语义审查 | 训练前核对协议、PDF/revision/引用/plan hash；七个语义门覆盖同一实验、完整协议、选权重、完整数据/test、capture 使用 test、指标定义/参考、依赖兼容。仅依赖兼容 warning 可推迟至实际运行，其他缺失阻止严格资格。[S4, S6, S14] | 预审通过不是数据实际使用/原生运行/最终数值通过。 |
| strict 运行与事后核对 | 冻结输入在准备/执行边界复核；捕获训练自然结束或固定步数、所有声明重复、test 样本和权重，另进程 fresh inference 后核对 hash、预测、独立指标及作者输出，再比较冻结参考值。[S11–S14] | capture 仅支持 `torch_classification` / `torch_classification_series`；不能宣称任意研究任务都有通用 checkpoint/evaluation 支持。 |
| 资源维护 | dependency_scope 的开始/结束维护不以 health/review 为条件；检查安装峰值预留，自有 pip 临时文件按退出清理；完整任务持有根锁至报告与释放结束，清理失败为 ERROR 并阻止下次创建环境。[S17, S19, T6] | 保留活动/进程清理未确认资源不是“全部删除”；缺报告的取消任务也不能冒充完整交付通过。 |

`docs/dependency_management.md:25` 仍写“当前仓库预设 health=False”，与当前 service 在 [S15–S16] 中强制 `True` 不符；本盘点采用当前可达源码和测试定义，未改该旧文档或产品。

## 各固定预设的声明范围和当前接线

以下是 profile 中冻结的实验配置，不是本次实跑结果。所有行的当前 service 都只确认作者执行完成，未调度 adapter 独立评价；`seed`/重复/选权重若仅来自 profile 文字，不标成当前事后 verified。[S15–S16, S21]

| profile | 数据/划分与参数声明 | 设备及独立验收边界 |
|---|---|---|
| `dlinear_etth1_reference` / `dlinear_etth1_smoke` | 作者仓库固定 commit；ETTh1 固定 SHA/大小/17,420 行；原时间划分、scaler 只拟合训练。reference 336→96、最多 10 epoch、patience 3、batch 32、itr 1、seed 2021；smoke 96→96、1 epoch。[S21a] | CPU。原命令含 train-and-eval，但 service 未调用协议验证及独立标签/预测复算；smoke 不得作为论文数值复现。[S15, S21a] |
| `neural_ode_spiral` | 作者 torchdiffeq 固定 commit；解析式 cubic spiral，1,000 点全轨迹拟合；2,000 steps、seed 2021、原 batch/solver/容差；不是整篇论文 benchmark。[S21b] | CPU。adapter 中保留独立 SciPy 参考轨迹评估，当前 service 过滤 eval；不标为当前独立通过。[S16, S21b] |
| `siren_camera_quick` | 固定 notebook 和 camera 图 SHA；全图拟合，不是留出 test；500 steps、256 边长、seed 2021。25 dB 是工程阈值，不是论文公布门槛。[S21b] | CUDA 12.1 profile；安装健康没有单独证明此设备，当前 service 未运行独立 evaluator。[S16, S21b] |
| `rezero_cifar10_reference` | 固定作者模型/调度器/commit，CIFAR-10 完整 50k train /10k test、归档 SHA/MD5；seed 6892、45 epoch/4,410 步、FP32 batch 512，声明按作者 test 准确率选权重。范围仅该 CIFAR-10 实验。[S21c] | CUDA 12.1 profile；独立重载/evaluate 与 ≥94% 逻辑保留在 adapter，但当前 method service 只取 train，不构成现有完整独立入口。[S16, S21c] |

平台版本选择测试覆盖 Windows/Linux CPU、CUDA 及 macOS CPU 的**规则**；macOS CUDA 提前拒绝，不能把 monkeypatch 规则覆盖写成各平台原生安装成功。[T7] 当前盘点未取得 source889 下所有 profile 的 CPU/CUDA 实跑回执，状态保留 unknown。

## 已保存执行证据与当前待验收项

| 记录 | 可以证明 | 明确不能证明 |
|---|---|---|
| [E1] `protocol_install_final_20261116.json`，source889 /214 | 12 个测试文件整合 **358 passed、21 skipped、0 failures/errors**；协议 14 probes、安装日志 16 probes 分别保存。 | 21 跳过因专用 native CPU Torch/NumPy cache 缺失，不能当原生通过。清单不含 health_repair、auto_maintenance、environment_lifecycle 等测试，不能把其静态测试定义记作本轮已执行。不是作者训练/新论文验收。 |
| [E2] `d2pt_browser_20261115.json`，source3fcda0… | 历史 fresh ordinary 网页，5×2,000 epoch/10,000 updates；下载、重连、一致性与 18 项清理通过。CUDA ordinary preflight 明确 disabled。 | `scientific_reproduction_passed=false`；正式比较 partial/reference_only，未独立重载；论文 66.0±1.2%/5 runs 对采用实际 0.5851/1 run，不能手改为未被解析器采用的原日志 aggregate。不是 source889 验收。 |
| [E3] `chebnetii_strict_20261115.json`，source949d5f… | 历史后端 strict：10 次、5,316 更新、每次 1,000 test；训练 PID 与评价 PID 不同；独立 82.44% 对论文 82.42%，预先声明 5% 相对容差；19 项交付 audit。 | 回执明确不是浏览器验收、不是 fresh 新论文，也不是 source889 实跑；5% 是项目阈值，不能当论文置信区间验证。 |
| [E4] `chebnetii_latest_strict_20261116.json`，sourcefbf9de… /213 | strict 结构失败后 unavailable，回退 ordinary，8/10 原输出后取消；活动资源已释放，标准清理保留 14/18。 | 没有最终 capture/独立预测/论文比较/报告下载重连；不能借 E3 标成功，也不能将资源释放改写成18/18完整交付。 |
| [E5] `issue41_health_markers_20261016.json` | 历史应用 Python 3.12.10 与训练 3.11.9 的真实 marker probe，一项应失败且失败、一项应健康且健康。 | 旧模块 source，不能代表 source889 下所有 native CPU/CUDA 路线。 |
| [E6] `issue_validation_20261115.md:168` 的 source889 /214 新 ChebNetII 网页严格回归记录 | 已提交 `chebnetii_protocol_install_strict_web_20261116`；本盘点仅引用既有文档中的 **started/pending**。 | 尚不提供本轮最终训练、独立重载、数值、下载/重连/清理成功结论；ChebNetII 仍是 regression，不再是 fresh holdout。 |

没有把历史 source 的结果提升为当前 source889 实跑，也没有把普通运行完成、论文比较完成、独立检查完成和数值达标合并为一个通过标记。#41 的新 PDF 网页最终验收仍需该次运行自身证据；本文不据矩阵关闭 issue。

## 源码引用

- **S1** `src/orchestrator.py:130–192`：先 normalize、PDF/title 路由、再 normalize，profile 分支；`:108` 生命周期装饰器。
- **S2** `src/title_routing.py:10–61`：三项完整标题映射与显式输入保持原路线；`src/pdf_input.py:341–408`：PDF 可见完整标题/作者链接匹配、strict 不注入 profile。
- **S3** `src/strict_validation.py:16–35`：strict 必须 bool，拒绝 mock/code/corpus/profile，旧 review 标志固定 false。
- **S4** `src/discovered_repository_reproduction.py:613–655`：strict 协议/plan/确定性审查、unavailable 保存与普通回退，冻结输入变化不得降级。
- **S5** `src/discovered_repository_reproduction.py:316–336`：generic 安装健康 True，ordinary preflight 仅记录版本；`:933–954` 选择普通 capture / strict capture 及 preflight。
- **S6** `src/discovered_repository_plan.py:1701–1719`：七个独立语义门；`src/strict_validation.py:65–154`：重放来源与审核、唯一可延期的 runtime dependency warning。
- **S7** `src/discovered_repository_reproduction.py:1396–1405`：普通结果标记未严格审核/论文指标未独立验证；`:1450–1514`：作者指标收集、有引用比较、AI 事后分析。
- **S8** `src/repository_runner.py:530–597`：作者步骤前准备/ready 健康、失败停止；`src/agents/code_executor.py:2117–2203`：所选解释器隔离 probe 和回执；`:2442–2478` ready 先检查；`:2611–2655` 新安装健康与 ready 发布。
- **S9** `src/dependency_cache.py:104–194`：训练解释器 marker、metadata/version、导入来源、相关 CPU native 算子（Torch/NumPy/SciPy/torchvision/PyG/DGL 等按依赖触发），不是 CUDA probe。
- **S10** `src/discovered_repository_reproduction.py:1256–1283`：实际 preflight、strict 冻结设备门；`src/experiments/strict_preflight.py:1–31`：请求设备上优化器/前后向与 NumPy。
- **S11** `src/discovered_repository_reproduction.py:1286–1358`：原 loader 实际文件 hash 与完成记录、普通 runtime-data 未知边界；`:1360–1388`：执行前后复核冻结输入。
- **S12** `src/discovered_repository_runtime.py:157–217`：仅支持两种完整 test PyTorch 分类 capture；`:294–348`：物化并附加 independent_evaluation；`:447–535`：进程、步数、test、artifact/预测/指标/作者日志/冻结容差。
- **S13** `src/discovered_repository_runtime.py:538–600`：每次原生重复、原早停/固定步数、选权重与均值；`src/experiments/discovered_series_capture.py:132–145`：原选择权重回执，`:324–374`：重新加载、预测和单独 PID。
- **S14** `src/strict_validation.py:160–220`：完整独立证据、论文比较规则与另进程 PID 门；`src/discovered_repository_reproduction.py:1383–1393`：严格事后验收实际调用。
- **S15** `src/repository_reproduction.py:511–518`：方法分流/prepare 限制；`:583–590`：删 check、取消作者 deadline；`:642–650`：健康强制 True；`:674–692`：当前 metric 收集与 completed_execution；`:712–717`：报告/result。`:462–503` 的完整 validator 不在当前 run 调用链。
- **S16** `src/method_reproduction.py:59–75`：入口与准备参数；`:188–217`：仅保留 train、健康强制 True、准备 runner；`:237–270`：训练/准备终态、completed_execution 和作者指标；`:313–332`：报告/result。`:256–258` 明示 prepare_environment 未单独核验设备。
- **S17** `src/environment_lifecycle.py:383–453`：根锁、开始前和最终释放、失败/未确认保留边界、直接 Python/CLI 装饰器；`:267–310`：清理失败标 ERROR、final report 与保存失败可见；`:312–365`：report/result/archive 回写。
- **S18** `frontend/backend_pipeline.py:139–179`：run/report/附件同步；`:487–565`：网页报告、旁挂 result archive；`:572–592`：生命周期后记录 finish。
- **S19** `src/agents/code_executor.py:714–740`：scope 开始/结束维护不依赖 health；`:2331–2359`：维护回执；`frontend/history_manager.py:649–671`：维护状态/事件读取。
- **S20** `frontend/report_renderer.py:62–67,83–156`：页面、MD、ZIP 共用报告 revision/证据 manifest；`frontend/history_manager.py:165–195`：读取最终 archive/revision；`src/report_view_model.py:374–429`：分别显示 completion/reference/independent；`src/execution_completion.py:5–27`：执行完成不代表论文/协议/数值审核。
- **S21** 各预设来源、划分、参数、范围和保留的独立评估器，分别见 S21a/S21b/S21c；当前可达调用链须同时读 S15/S16，不能单独以 profile 文案认定功能已执行。
- **S21a** `src/repository_profiles.py:22–84`：DLinear 固定版本/数据/参数/范围；`src/repository_reproduction.py:399–459`：保留的独立复算实现。
- **S21b** `src/method_profiles.py:14–67`：Neural ODE/SIREN 固定配置与范围；`src/method_adapters.py:93–133,156–195,200–250`：保留的 check/train/eval 与 validator，须结合 S16 的 train-only 过滤判断可达性。
- **S21c** `src/rezero_profiles.py:9–65`：ReZero 固定来源/完整数据/设备/协议声明；`src/rezero_adapter.py:301–328,350–449`：保留的 evaluator/独立 validator，当前 service 未调度。
- **S22** `app.py:482–539`：严格开关显示条件、默认、修复互斥和后端能力说明；`:652–661`：请求透传。
- **S23** `frontend/repository_entrypoint.py:71–118`：fresh worker 路由；`frontend/backend_pipeline.py:245–262,295–328`：strict 透传与旧 review 关闭；`:641–757`：owner/supervisor 清理和 owned worker 结果；`:940–965`：终态控制。
- **S24** `scripts/reproduce_repository.py:25–37,54–55,62–109,122–135`：CLI 参数、旧 review 关闭、owned worker/释放、profile 调用与退出码。
- **S25** `scripts/real_e2e.py:1–18,35–45`：PDF 辅助脚本，只传 pdf_path；`../README.md:224–236,368–381`：公开预设命令和 Python API 示例。
- **S26** `scripts/verify_browser_pdf_holdout.py:934–978,1014–1057,1071–1097`：真实浏览器上传/严格结果/下载验收；fresh eligibility 与 independent numerical validation 分别检查。

## 测试定义与保存回执索引

这些是只读定位的测试定义，本盘点没有重新执行。当前已执行范围严格以 E1 的 test_files 为准。

- **T1** `tests/test_strict_validation.py:45` `test_mode_is_explicit_boolean_idempotent_and_default_stays_author_execution`；`:65` `test_unsupported_strict_entry_cannot_silently_select_another_workflow`。
- **T2** `tests/test_preset_without_reviews.py:17` `test_review_flags_cannot_invoke_preset_reviewers`，`:60` 所有 runner env 健康为 True（Mock runner，非 native 实跑）。
- **T3** `tests/test_strict_validation_entrypoint.py:29,49,61,74,159,182`：strict 透传、标题不注入 profile、显式 profile 保留拒绝、worker 透传、generic PDF 开关、其他模式忽略残留选择。
- **T4** `tests/test_dependency_health_repair.py:82,112,150,168,183,215,249,267,277,339,432,459,485`；尤其 `test_preset_entrypoints_probe_ready_cache_before_any_author_step` 使用公开 service、真实 Runner、隔离 `native-demo` fixture import；pip 被替换，不能代表 Torch/DGL/CUDA 安装兼容。
- **T5** `tests/test_discovered_repository_series.py:387` 普通 CUDA 执行、`:410` native=None；`tests/test_discovered_repository_service.py:48–53` 专用 CPU cache fixture；`tests/test_strict_validation_service.py:176,202` 的真实 native service 测试依赖该 fixture。`tests/discovered_fixtures.py:15` 拒绝应用 data 根/设备或版本不匹配缓存；缺 cache 的 skip 不算通过。
- **T6** `tests/test_dependency_auto_maintenance.py:49,66,129,186`：health 关闭仍维护/预留/临时清理；`tests/test_environment_lifecycle.py:34,66,80,107,207,275`：报告后释放、失败/取消、根锁、失败阻塞、网页及下载保存清理结论；`tests/test_preset_runtime_delegation.py:133,161,265`：owner/supervisor 清理后才 done；`tests/test_training_environment_lifecycle.py:39`：真实离线 venv 后释放。除 E1 清单外，本盘点不提供这些测试在 source889 上的新执行回执。
- **T7** `tests/test_platform_dependency_pins.py:48,102,145,161,244`：平台/设备 wheel family 与 Python 选择规则；不是对应平台实际安装。
- **E1–E5** 分别为上表同名的 `docs/evidence/*.json`，portable JSON 保存它们当前 SHA256，防止把别代回执混用。
- **E6** `docs/issue_validation_20261115.md:168`，仅取新运行 started/pending 的记录；运行的最终状态由负责该运行的主任务另行审计，本文件不监控或改动它。

## 本次文件完整性边界

写文档前逐项重算冻结文件：214/214 产品 hash 匹配，freeze 文件 SHA256 为 `8b153a7c621da493a8125ee73c85b3287596d41e931aa1c107645346e899ecdb`。registry 原文件字节 SHA256 为 `1c60a8776e29e17fc42d30fba4f28e5c9d3f3f77fc4c06587c60185a7610b899`；按 `src/holdout_registry.py:16–18,39–41` 的 `digest(load_registry(root))` 同算法计算为 `5594940f65be856f3e9b88fa2878f87024392771a18dfa44e38d3c2185ba3c90`，与 freeze 匹配。两种摘要不能直接比较；初始 ignored before 审计误将 raw SHA 与 canonical digest 对比，其 `registry_matches=false` 是算法误用，最终 audit 明确纠正并保留原记录。本盘点没有编辑 registry，不由摘要匹配推断实验或 fresh 资格通过。

ignored 审计只新增 `.tmp/acceptance_20261116/issue41_entrypoint_matrix_*_20261116.json`，记录前后产品/registry/freeze 与本文、portable JSON、引用源码/测试/回执的摘要。不修改 src、requirements、tests、registry 或历史数值；不提交、不 push、不写 GitHub。
