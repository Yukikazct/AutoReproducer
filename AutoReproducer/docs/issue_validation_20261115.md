# 2026-11-15 issue 推进与真实验收

本轮按 #74（P0）、#27/#30/#41（P1）的顺序处理通用阻塞。程序运行完成、论文指标比较和模型独立重载复算分别判断。

## 已实现的修复

- #74：README/链接指南只有测试、文档构建等工具命令时，这些命令不再抢占训练入口或阻断有证据的源码推断。仓库同名模块/祖先包、导入包装器、CLI 条件训练、定义时副作用和不完整训练命令仍保守处理；保留实际训练参数及工作目录。
- #30/#41：作者原生训练循环有提前停止时，训练前拒绝与源码矛盾的 `fixed_steps` 采集契约，并反馈到已有的有限重规划流程。使用源码支持的 `author_epoch_counter` 核对实际更新次数，保留上限、全部原生重复、原命令及运行时严格检查。
- 报告：单独启用兼容源码修复时，概览显示真实补丁和重跑次数。只有最新修复成功、实际重跑完成及最终执行完成才显示修复已验证；不提升论文独立核验结论。格式版本从 6 升到 7，历史报告可另存升级，原证据保留。
- PDF：同一原始字节依次尝试 PyPDF2、pdfplumber、现代 pypdf、PDFium，仅在完整页保留且损伤严格改善时选取新的原始页文本。记录逐页解析器、文本 SHA256 和损伤；缓存身份包含新解析器及版本。依赖固定为 `pypdf==6.10.0`、`pypdfium2==5.14.0`，PDFium 原生句柄均显式关闭。
- Windows源码绑定：loader、训练入口、通配导入模块使用同一次原始字节读取计算SHA并按缓存的 `utf-8-sig` 规则精确解码，不再由 `read_text` 自动改写CRLF。运行时原始AST片段同样保留换行/BOM语义；派生测试规模的诊断只接收已核验的命令和引文，不再额外产生缺上下文的假错误。
- 用户数据集选择：模型规划失败后的README原命令和源码推断回退，必须能从原生CLI静态证明与显式数据集请求一致。冲突或无法确定时停止回退；不擅自补参数、改变默认训练设置。补充识别作者原生 `--data` 选择器，保留已有 `dataset/dataset_name` 优先级。
- 通用仓库发现：多词完整标题优先作为带引号的 `in:readme` 查询，保留GitHub默认相关性顺序与原始rank、查询和来源URL，避免按star排序的宽泛元数据检索漏掉缩写仓库名或无description的实现。结果仍为未核验候选；用户/PDF明确代码声明优先级、离线、单词/arXiv查询与失败回退保留，不加入论文专用仓库映射。

## 已完成的定向验证

| 验证 | 结果 |
| --- | --- |
| 作者命令、链接指南、源码推断与可达性 | 108 passed |
| 提前停止采集契约与独立规划 | 82 passed |
| 修复概览、报告视图、历史升级、可读性 | 66 passed |
| 最终指标自然语言解析与相关指标回归 | 257 passed |
| 最终 PDF、reader、计划证据及比较/表格相关回归 | 676 passed，1 warning，43.25 秒 |
| CRLF/BOM源码绑定、运行时切片、计划/系列/划分相关回归 | 269 passed，41 skipped，0 failed/errors |
| 显式数据集选择、README/源码推断回退、路径与截断声明边界 | 318 passed，13 skipped，0 failed/errors，36.99 秒 |
| CLI缺包恢复、静态格式化输出目录、作者执行/指标捕获整合 | 337 passed，13 skipped，0 failed/errors，31.85 秒 |
| 数据集首行分组证据、选中指标列语义及报告整合（最终代次） | 396 passed，1 skipped，0 failed/errors，143.78 秒 |
| 精确标题README仓库发现、来源/候选身份与原输入路径整合 | 143 passed，0 skipped，0 failed/errors，51.71 秒 |
| 单子进程Python launcher规划、数据路径选择与原命令回退整合 | 512 passed，12 skipped，0 failed/errors，46.94 秒 |
| 严格协议结构修复、pip脱敏日志留存、安装与严格入口整合 | 358 passed，21 skipped，0 failed/errors，80.40 秒 |
| 同889cbf代次、独立native CPU缓存补测（相同12文件） | 379 passed，0 skipped，0 failed/errors，183.67 秒 |
| 后续8186a4代次、浏览器可见marker定位回归（3文件） | 288 passed，0 skipped，0 failed/errors，11.87 秒 |
| 真实历史 DGI 报告重放 | 8 项一致性/不可变性检查通过 |

各组测试有重叠，不能相加。7281项完整回归对应指标解析修复后的 `efb197...` 代次；676项PDF回归在PDF修复后运行；269项通过和41项跳过对应当前CRLF/BOM修复后的代次。当前产品没有重跑7281项完整回归。

DGI 重放证据：`.tmp/acceptance_20261115/dgi_report_replay/audit.json`。Markdown、视图模型、界面和 ZIP 的概览一致，原 receipt/report 未修改，结论仍为指标仅供参考。

## 真实执行记录

ChebNetII 严格核验所用冻结：`data/runtime/dropmessage_final_20261115_source_freeze.json`，源码摘要 `949d5f7d8581886fdc7e7256f5168eabb5a100f8aa9c4edc083fea1a6958d72d`。冻结对应本地工作区，Git HEAD 为 `fdc36c6ccf0314cbb6d6b19c88a37840c197e84c`。

该949d代次ChebNetII/Cora后端严格核验已通过（非浏览器试验、非新论文）：实际 **82.44%**，论文 Table6/Cora 参考 **82.42%**，差 **+0.02 个百分点**。10次原生实验共5316次优化器更新，每次独立评估1000个测试节点；捕获进程76992与独立评估进程48432不同。122个作者文件、8个原始Cora文件、20个模型/输入文件的哈希均验证通过，最终任务/依赖/训练Python均已释放。项目的5%相对参考容差不等于单独验证论文置信区间。

最终回执：`.tmp/acceptance_20261115/chebnetii_final_1794738924712911000/receipt.json`。另外导出报告 ZIP 并做19项检查（全部通过）：`.tmp/acceptance_20261115/chebnetii_final_delivery/audit.json`、`report.md`、`report.zip`；原始回执与报告未修改。便于审阅的摘要及证据哈希为 `docs/evidence/chebnetii_strict_20261115.json`。

ChebNetII 第一轮已完成10次训练，但原作者 `np.mean(results, axis=0)` 在现代NumPy下无法汇总包含参数向量的异形行。系统使用已有数值兼容适配器，保留作者命令和全部实验完整重试；最终通过来自这次完整重试后的独立核验。

DropMessage 真实网页运行完成完整500轮、500次更新，原输出 `The final test acc is 0.841.`。此前解析器只支持冒号/等号，未能提取这一明确的最终结果，导致比较未完成。已补通用的锚定最终结果语句解析，保留输出原文与行号，不采纳每轮训练语句，也不猜测单位/统计方式。原输出只读回放通过；真实LLM后处理取得1条论文参考配对，但表格文本/协议证据不足，因此仍是 `reference_only` / `insufficient_evidence`，不宣称科学复现。原执行证据：`.tmp/acceptance_20261115/dropmessage_original_attempt/audit.json`；解析回放：`.tmp/acceptance_20261115/dropmessage_metric_parser_replay.json`。

修复后已将DropMessage退役为回归样本，另注册从未执行的NDLS。该轮产品源码冻结：`data/runtime/ndls_final_20261115_source_freeze.json`，摘要 `efb197fa5277149248ac1527e7ed3c6e6acc73250ddcc54e473bcc4a402d71f7`。当时新增变更仅涉及普通运行的指标语句解析；ChebNetII严格采集/评估代码未再改变。

完整回归已完成：**7281 passed，201 skipped，0 failures/errors**，耗时1610.09秒。显式运行项目全部7482个测试，源码/测试字节在运行前后完全一致。证据：`.tmp/acceptance_20261115/sequential_final/regression_receipt.json`、`regression.xml`；该回归对应上述 `efb197...` 产品代次。

NDLS完成真实网页PDF→自动定位固定作者仓库→依赖安装→完整200轮/200次更新→原输出`Mean Test Accuracy: 0.843`。环境已释放。但PDF第8页自定义字体被旧提取器读为`NDLS\u000384.6\u00060.5`，来源校验拒绝了方法行，比较未通过；不得计为独立新论文验收通过。完整保留：`.tmp/acceptance_20261115/ndls_original_attempt/audit.json`。

NDLS首轮网页尝试只因多个仓库链接没有单一预览提示而超时，`task_submitted=false`；随后使用验收工具已有的“只确认上传”选项提交真实任务。最终执行仓库仍由PDF自动发现并通过固定作者提交检查，未人工注入仓库/命令/指标。

NDLS已退役为回归样本。同一PDF字节的现代解析器质量回退已完成：第8页选择PDFium，恢复 `NDLS∗`、`±` 和图中文字，原PDF SHA未改变。方法变体检查仍拒绝 `NDLS` 对 `NDLS∗`，分组表头保持未知，不能据此宣称NDLS比较通过。回放为 `.tmp/acceptance_20261115/ndls_modern_pdf_replay.json`。

PDF最终受影响回归676项通过，覆盖17个PDF/reader/计划证据/表格比较测试文件；命令和原始工具日志来源已提取到 `docs/evidence/pdf_regression_20261115.json`。该组无独立XML，不能冒充在PDF修改后重跑了7281项完整回归。

## 最终 PDF 版本上的新论文网页验收

使用从未执行的 D2PT 原PDF：SHA256 `4c3fd594360a6eff2c2f2de78df5afd85d3bfd4fe7ef0e9beffd24ccf4026526`，第8页明确链接 `yixinliu233/D2PT`。静态登记为 `docs/evidence/d2pt_screening_20261115.json`。冻结 `data/runtime/d2pt_final_20261115_source_freeze.json`，212个产品文件，摘要 `3fcda0f44686db6cba20630ad502d5a0dd67913a0e56aeeb27abcc1e3f53fc54`。

真实Edge网页上传→自动发现官方仓库→固定提交 `fc2fe2c53fa8bce9f8d5767b2cc2989e2b7fab6f`→原始 `scripts/d2pt/cora.sh` 命令→5次原生实验×2000轮→10000次优化器更新→论文参考配对→保存/下载Markdown与ZIP→刷新恢复，全部通过工具的普通作者执行验收。源码修复启用但 `not_needed`。35个作者文件与9个数据文件（8 raw、1 processed）重新核对哈希通过，18项终态环境/保留证据检查通过；212个冻结产品文件未改变。

这是新论文的**作者执行及参考比较链路验收**。原输出为5次准确率 `0.6833, 0.6525, 0.6671, 0.6728, 0.5851`，最终原文 `[FINAL RESULT] AVG_ACC:65.21+-3.50`。当前汇总解析器未采纳此特殊汇总格式，正式比较保留第5次 `0.5851` 对论文Table2/Cora `66.00±1.20% / 5次`，标为 `partial` / `reference_only`；表格列核验未知、普通模式未做增强依赖健康检查或checkpoint独立重载，`paper_metrics_verified=false`、`is_reproduced=null`。不能把作者日志均值手工替换进冻结比较后称其为科学复现。

验收证据：`data/recovery/d1209f2932774eceb2193b8b325fbcb5/runtime/d2pt_final_web_20261115_acceptance.json`，同目录保留完整结果、网页截图、下载MD/ZIP。可提交摘要及文件哈希：`docs/evidence/d2pt_browser_20261115.json`。

随后在同一冻结源码上追加增强核验试验，发现Windows源码文本读取将原CRLF自动变为LF，虽然字节哈希一致，loader入口校验仍误报源文件变化。未形成有效严格计划，系统退回普通执行；因已有完整5次普通运行，代理通过产品取消控制停止该重复试验。最终ERROR/中断，活动worker/run/execution全部归零，环境释放且无错误/残留。该中断试验不计为完整训练或严格通过；修复该通用问题后D2PT退役为回归样本。

上述中断和CRLF原字节诊断：`docs/evidence/d2pt_strict_interrupted_20261115.json`。修复后对原保存计划进行只读校验，CRLF误报已消失；原计划随后因嵌套入口不满足“恰好一次原生loader调用”的既有限制而被拒绝。该重放未训练、未调用LLM，也不构成D2PT严格验收成功。

CRLF修复正式回归共310项，269通过、41跳过、0失败/错误，新增20个CRLF/BOM、运行时原片段、篡改与派生规模诊断用例全部执行。跳过项为未配置专用native CPU/PyG或CUDA缓存的既有用例；不作为原生兼容通过。测试期间源码不变，回执/XML/完整命令为 `.tmp/acceptance_20261115/crlf_source_binding_verified/`，`change_receipt.json` 记录6个最终文件哈希，`regression_receipt.json` SHA256 `02e35882db11038322bc6c496ada110e43231d53a516bb02953be746d0240c99`。便于审阅的摘要为 `docs/evidence/crlf_source_binding_20261115.json`。

换行修复后的产品冻结为 `data/runtime/nagphormer_final_20261115_source_freeze.json`，摘要 `4177c8495ae190d56ceb15b491f0229517d4a7c1596606fc89a96067b0b914e7`。NAGphormer静态证据为 `docs/evidence/nagphormer_screening_20261115.json`。真实网页流程中，AI从README引用的 `commands.txt` 选择Cora原命令，并根据原CLI选择本机 `--device 0`，未手工注入命令/指标。

NAGphormer两次实际任务均在作者训练开始前失败。GPU任务找不到适配Windows/Python/CUDA的DGL0.9轮子；CPU任务通过既有兼容流程安装了Python3.11.9、DGL1.1.2与Torch2.5.1+cpu，但原源码拼接得到 `datasetcora.pt`，作者ZIP实际解压为 `dataset/cora.pt`，原命令报缺文件。兼容源码修复返回 `not_applicable`，现有数据恢复也不接受 `.pt`；未改变产品或原始路径来强行通过。两次任务优化器更新均为0，论文比较未完成，各自18项清理/证据保留检查通过；另一次浏览器协作选项超时发生在提交前，没有创建任务。失败证据为 `docs/evidence/nagphormer_failed_20261115.json`，NAGphormer已退役为回归样本，不计为新论文验收成功。整个试验期间冻结源码未变。

FreTS默认ETTm1数据未捆绑，仓库中也没有当前恢复器支持的文件/目录下载引用；没有人工补入CSV。另选论文Table1的ECG实验，作者仓库已捆绑5000行、140信号的 `dataset/ECG_data.csv`。网页仅请求FreTS/ECG，由生产规划器生成原生CLI：输入12、预测12、label_len6、batch32、1次实验、最多10轮、patience3、seed2021。内部模型键 `FreLinear` 映射FreTS，保留原整数/字符串channel分支行为。静态证据为 `docs/evidence/frets_screening_20261115.json` 与 `frets_ecg_screening_20261115.json`。

首轮真实网页在 `4177...` 冻结源码上完整完成10轮、1080次优化器更新，原输出MSE=0.0066778953187167645、MAE=0.05473921447992325、RMSE=0.08171839267015457。25个作者文件与ECG CSV原字节哈希重核一致，作者源码未改。两次模型比较提案均将正确证据编号 `repo_33394809b6fe_0` 漏写为 `repo_333948b6fe_0`，生产校验拒绝，比较状态 `unavailable`，浏览器验收退出1；不提升为论文比较或科学复现通过。两次请求中正确编号和完整源文均存在；附加纠错目录因长度限制未列到该项。模型提案还误称论文7:2:1与源码0.7/0.2/0.1不同，该解释不采纳。保存报告一致、18项清理检查通过；下载MD/ZIP与重连审计尚未执行，不能冒充通过。

不修改产品/台账的同冻结源码重试使用 `deepseek-reasoner`，两次规划未返回有效JSON后，系统回退到了默认 `python run_longExp.py`（ETTm1），丢失显式ECG选择。代理在安装阶段通过产品取消控制停止该无效任务，最终ERROR/中断、训练更新0、活动worker/run/execution全部归零。环境已释放且无错误或残留；因中断没有最终报告，标准清理验证器整体为false，不能混同资源释放失败。两次试验原始结果、失败和哈希见 `docs/evidence/frets_browser_20261115.json`。

上述用户数据集回退修复已实施；FreTS转为回归样本。真实保存来源包的只读重放确认：请求ECG时拒绝默认ETTm1；明确请求ETTm1、未指定数据集时仍保留同一原命令。泛 `--data` 的路径值、裸目录帮助语义和超长截断声明均保持未知，不误认数据集标签。重放未调用API、导入作者代码或训练，不计为新的浏览器验收。

最终修复代次 `79d04154bb37504bfb8d5c86197c100bd9f8c0ecfc15a8fbf48675c3071bb18c` 在8个受影响测试文件上318通过、13跳过、0失败/错误，36.99秒；测试前后源码完全一致。13项跳过涉及专用native CPU/Torch缓存，不能称原生检查通过。独立XML、日志、命令与来源包重放的哈希见 `docs/evidence/requested_dataset_fallback_final_20261115.json`，完整回执为 `.tmp/acceptance_20261115/selection_verified_final/`。本组与7281项完整回归、676项PDF回归及269项CRLF回归对应不同代次、有重叠，不相加，不声称当前代次已重跑全部测试。

FreTS原命令参数的复核还修正了审计脚本漏读 `store_true` 隐式默认值的误报；旧审计保留，修正审计仅确认原参数有效，不改变正式比较失败。两轮任务环境均已释放，空闲8520验收服务已按核对过的所属PID关闭。后续HyperGCN实际执行见下节；本轮未提交、推送或关闭issue。

## 2026-11-16：HyperGCN与通用缺包恢复

HyperGCN从真实网页上传原PDF，生产流程自行发现官方仓库并固定 `de049387d8d8c9fe6ebab83cb4b49cacfd4ed534`。首轮在隔夜环境中断后成为orphan，未开始作者训练，也没有最终清理回执，清理仍未确认；未手工改写owner。独立根目录中的重试第一次因缺少 `configargparse` 失败，现有自动恢复补装后，第二次在原CLI解析阶段报告缺少 `PyYAML`。两次均发生在加载数据、初始化模型和训练之前，更新次数为0，不能称为论文训练或指标比较完成。

该重试保留README的DBLP/split1/mediators原生选项和默认200轮、seed5等设置；生产模型另加 `--cuda False`。原CLI使用 `type=bool`，非空字符串False仍为true，且此次未进入模型初始化，因此实际设备未知，不能称CPU运行。78个作者文件、8处源码文本/hash绑定、4个DBLP原始输入均重核通过；保存报告与结构化结果一致。重试18项清理检查全部通过，8522空闲服务核对所属PID后已关闭；这些结论不包含首轮orphan。浏览器验收在训练失败处退出，MD/ZIP下载及重连核验未发生。原始记录、审计修正与证据哈希见 `docs/evidence/hypergcn_browser_20261116.json`。

失败暴露了通用缺包恢复仅接受Python标准异常、漏识别CLI捕获ImportError后报错的情况。新增终态CLI缺包识别沿用已有导入名到发行包映射，不执行日志中的pip命令，保留标准库、本地模块、冲突声明与原命令重跑规则。新增依赖导致隔离环境重建，保留既有清理与禁用下载缓存策略，没有复用旧环境绕过校验。HyperGCN已退役为回归样本。

该修复代次 `b7e7feb4f53f75bec29e6524c44f9806fa2c0e20078a3780c94cf6384c3d9d1f` 在7个相关测试文件上 **272 passed、1 skipped、0 failed/errors**，293.85秒；跳过项为Windows不适用的POSIX venv链接检查，另有1项PyPDF2弃用warning。源码/测试前后字节一致。完整回执及XML为 `.tmp/acceptance_20261115/dependency_cli_verified_20261116/`，真实保存错误的只读重放为 `hypergcn_cli_dependency_replay_20261116.json`；重放只证明识别出 `yaml → pyyaml==6.0.2`，未调用API或启动作者训练。

重新冻结为 `data/runtime/dependency_cli_regression_20261116_source_freeze.json` 后，从8523真实网页重新提交HyperGCN。缺少configargparse和PyYAML均由通用流程补装成功，保留本次生产命令（README原选项加 `--cuda False --gpu 0`），完整200轮、200次优化器更新自然结束。原输出accuracy=`0.6853293564531622`、error=`31.46706435468378`。生产指标记录只采到accuracy；两次模型提案均将它配到论文Table4的test error `24.09±2.0% / 100splits`，校验以指标名称不一致拒绝，比较仍为unavailable，不能手工把日志error换入正式结果补作通过。

该回归终态COMPLETED仅表示原作者执行与报告生成完成；浏览器要求有效比较，因此工具退出1，MD/ZIP下载和重连核验未发生。78个作者文件、8处源码文本/hash绑定、4个DBLP输入保持不变，200次更新有observer自然返回证据，18项清理检查全部通过；实际张量设备未直接记录，计划cuda与禁用的preflight不作为GPU证明。212个冻结产品文件在终态后、后续修改前全等。8523空闲服务已核对PID后关闭。详见 `docs/evidence/hypergcn_regression_20261116.json`；旧失败回执不覆盖，该样本不替代未使用新论文验收。

后续边界复核将CLI缺包恢复收紧为与终态program一致的usage头，只接受根模块，拒绝日志摘录、嵌套模块、带选项/URL/版本的安装建议。另在BM-GCN静态筛选中发现 `'checkpoint/{}_best'.format(...)` 不能识别固定目录，现通过标准库Formatter仅解析首个未知字段前的字面前缀，不执行作者表达式；动态目录仍未知，损坏格式不使规划崩溃，既有工作区/路径守卫保留。BM-GCN从未执行，因已参与该通用修复而登记regression，不能作为后续新样本。静态记录为 `docs/evidence/bmgcn_static_regression_20261116.json`。

上述两项最终整合代次 `e55fdfba8941baf29f2c243b2d4e4245707c471a1194881b07f708d634bf1272` 在7个相关文件上337通过、13跳过、0失败/错误，31.85秒，源码/测试前后字节一致。跳过项需要专用native CPU/Torch缓存，不计为原生检查通过。完整XML/receipt与补丁候选的前后对照哈希为 `docs/evidence/cli_output_integrated_20261116.json`；272/1、318/13及历史完整回归属于较早、有重叠的代次，不相加，也未宣称当前全量重跑。

在该最终代次上登记并冻结全新的BSRBF-KAN/MNIST：原PDF第1页明确作者仓库，固定 `f25112cb5124f759983b5a216c854646850305d3`。静态证据为 `docs/evidence/bsrbfkan_screening_20261116.json`，冻结为 `data/runtime/bsrbfkan_final_20261116_source_freeze.json`。真实Edge网页生产流程选择完整README原命令，首次缺少prettytable后由通用缺包恢复补装，保留作者源码与原命令完整重试；最终单次25轮、每轮938批次，共23450次优化器更新自然结束，作者训练耗时289.67秒。13个原作者文件、11处文本/hash绑定及终态后212个冻结产品文件全部重核一致。

作者torchvision代码自行下载了全部60000训练/10000评估样本。独立只读审计重核8个MNIST压缩/IDX文件的哈希、解压一致性和样本头；当前原生观察器不支持torchvision，因此正式 `dataset_provenance_verified=false` 与 `author_managed_unverified` 保留，该产物审计不覆盖正式来源结论。第25轮原JSONL history的验证accuracy=`0.9761146496815286`、macro F1=`0.9756879889988369`，最佳checkpoint为第22轮；正式指标仍为原stdout的accuracy=`0.976115`、F1=`0.975688`，没有用高精度history替换。准确率是原代码逐批均值再平均，并非独立全样本重算。checkpoint与history哈希已留存，没有独立重载模型或预测；静态pickle opcode仅核到保存storage字符串cuda:0，未unpickle，不冒充新的运行时设备probe。history扩展名虽为.json，内容为JSONL，未被输出捕获白名单采集，原工作区仍保留。

终态COMPLETED仅表示作者执行与报告生成完成，论文比较仍为unavailable。两轮提案的引用ID均真实存在，10行数值引文和列标题引文均在对应PDF页中；首轮部分指标名未规范，第二轮改为accuracy/f1_score后仍5行全拒绝。确切原因是Table1/2按MNIST、Fashion-MNIST行分组，而校验器要求MNIST出现在指标列标题：第8页提取为 `MNISTBSRBF-KAN...`，第9页为独立MNIST分组行随后接方法行。没有手工修改提案、替换指标或绕过数值位置核验。BSRBF-KAN现退役为regression，用于通用行分组证据修复；后续回放不能改称原网页验收通过。

保存报告与结构化结果一致，18项任务环境清理检查全部通过；8524空闲服务已核对wrapper及Python/conhost子进程身份后关闭，三者均确认退出。浏览器在要求有效比较处退出1，Markdown/ZIP下载和刷新重连尚未执行，验收未通过。论文Table1为5次最佳、Table2为15轮/5次均值97.55±0.03%，均不同于README单次25轮；即使后续比较有效也必须保留reference_only，不能称独立科学复现。完整终态与拒绝原因审计为 `.tmp/acceptance_20261115/bsrbfkan_audit_20261116.json`、`bsrbfkan_comparison_rejection_audit_20261116.json`；可审阅摘要和主要证据哈希为 `docs/evidence/bsrbfkan_browser_20261116.json`。

针对上述行分组证据阻塞，产品现只接受完整Dataset/Model指标列标题与紧邻首个结果行的数据集标签：标签可独占前一行，也可与原方法名胶合；保留原始引文、同页唯一性、完整单元格数及metric/split/完整列路径的唯一位置。任何中间结果行都可能包含新的胶合数据集边界，因此不跨过；Fashion-换行MNIST、后续分组、截断标题/行或不完整单元格均保持未知。方法标签走胶合识别时仍必须有完整verified行分组证据，不能靠行中另一次出现数据集名绕过。选中列已verified时，指标名与train/validation/test划分直接来自该列的原始leaf；Acc.及其换行形式不再错借旁边F1列，未知leaf也不从其他指标列推断。

初版行分组代次 `f90e21d528ed1a18612d077ac07fd43b4e5d89ee3c37edf470adfacdea9b00ba` 虽381通过、1跳过，但独立26项probe发现3个跨组边界缺口，随后收紧。第二代次 `d6084fd4e7a1b53008aedad5992277f72362de894f2ff3b49515d8efca3733f6` 虽387通过、1跳过且26个边界probe全过，另8个语义probe仍发现4项错误：未知Acc./Score leaf会借用F1列，把参考accuracy改标F1。两代回执和原重放均保留，不能作为最终验证。

最终代次 `09ad647b965fe08aed564ab86ca3b6b4cd3100e931077e739265eb52f4109231` 在6个受影响测试文件上 **396 passed、1 skipped、0 failures/errors**，143.78秒；212个产品文件与相关测试在运行前后字节一致。独立固定脚本另有26个行分组边界和8个指标语义probe全部通过。1项既有native测试因未配置专用Torch2.5.1+cpu/NumPy1.26.4缓存跳过，不计为原生兼容通过。本组与381/1、387/1、337/13及历史7281项全量回归有重叠、属于不同代次，不相加；当前没有重新执行历史全量回归。最终XML、日志、命令和前后hash见 `.tmp/acceptance_20261115/grouped_table_semantic_final_verified_20261116/`，便携摘要为 `docs/evidence/grouped_table_final_20261116.json`。

在最终源码上只读重放BSRBF保存的原始提案：首轮错误的Val.Acc./Train.Acc.指标名仍被拒绝；第二轮5行分别核验均取得正确的原始列位置、指标名、划分和数值，按生产去重语义接受3个不同实际记录，全部reference_only，未再出现校验错误。56个原始结果/来源/作者工作区产物前后哈希一致，原观测名和值未变。重放没有调用API、导入作者代码或重训，没有手工替换数字；原网页比较仍为unavailable，MD/ZIP下载和重连仍未核验，也没有独立模型复算。重放为 `.tmp/acceptance_20261115/bsrbfkan_grouped_table_replay_20261116_v3.json`，不能计作新论文验收或科学复现。

随后登记全新的Continuous Graph Neural Networks（CGNN）/Cora候选，静态绑定官方PMLR论文页与作者仓库，固定 `a82332eb5d85e80fd233ab35e4d155f34eb1275d`。在 `09ad647b965fe08aed564ab86ca3b6b4cd3100e931077e739265eb52f4109231` 源码上冻结为 `data/runtime/cgnn_final_20261116_source_freeze.json`。8525真实网页首轮终态ERROR，失败发生在仓库发现/原生计划阶段，未开始作者执行，优化器更新和完整轮次均为0；不能称完整400轮训练。独立审计确认212个产品文件和78条台账的冻结资格在终态后仍成立，原PDF10页及PMLR Software链接绑定正确。PDF本身没有作者仓库直链，仅含Orion引用；出版页直接绑定的官方仓库在该轮根本未被尝试。

生产标题检索先后尝试无关的GNN论文列表 `jdlc105/Must-read-papers-and-continuous-tracking-on-Graph-Neural-Network-GNN-progress`、分类教程 `sayantann11/all-classification-templetes-for-ML`、泛神经网络README `Aryia-Behroziuan/neurons`。第二项下载失败，另外两项固定原始文件/工作区均保留，4个源文件及文本绑定重核一致；规划器准确拒绝了不存在的原作者训练代码，没有人工注入官方仓库、命令或数据替换这次失败。官方CGNN源码、6个Cora输入及400轮协议仅有此前静态筛选，未在该轮实际获取和使用；没有依赖安装/原生运行兼容通过结论，也没有模型/设备运行时观察、指标或论文比较。

该失败保存报告与结构化结果一致，资源释放与无残留检查通过，但原18项清理核验只有17项通过：最终结果缺少repository.path元数据，`source_workspace_retained=false`。两处被拒绝的错误仓库工作区实际存在且已独立重核，不应把17/18改称18/18通过。Markdown/ZIP浏览器下载和刷新重连没有发生。8525空闲服务已核对wrapper命令身份后关闭，wrapper7136、Python子进程43588与conhost16220均确认退出；该服务退出不覆盖原17/18清理核验。随后调查尝试 `cgnn_investigation_web_20261116` 在选择“单智能体（自检）”UI选项时超时，尚未提交，没有新增progress或任务，也不是第二次训练试验。BSRBF之后新增的CGNN仍未形成新论文端到端验收通过。

CGNN现退役为regression，用于随后实施的通用精确标题README仓库发现修复；后续执行只能作为回归，不能再计为未使用新论文。原始错误仓库、报告、失败与首次未通过审计全部保留，便携摘要为 `docs/evidence/cgnn_browser_20261116.json`，独立审计为 `.tmp/acceptance_20261116/cgnn_audit_20261116.json`、`cgnn_wrong_discovery_audit_20261116.json`。静态证据仍为 `docs/evidence/cgnn_screening_20261116.json`；其中README单次400轮与论文10次统计/50次搜索、1432/1433特征差异均不能用此次0训练试验消除。

通用README发现修复在 `bfceea61732a67ad4c04f4c253473f040a42b7734e77d4c07706ddb85cae97e6` 代次完成。GitHub检索先对规范化的完整多词标题使用带引号的 `in:readme` 查询，省略sort/order，保留实际best-match名次。观察到的结果记录 `github_search_readme` 来源、原始query、evidence_url和search_rank；缩写仓库名且description为空时也可进入原源码规划，但身份仍为 `candidate_unverified`、`is_official=null`、尚未执行，不提升为作者实现证明。用户指定与PDF明确代码声明继续优先；离线、单词/arXiv原路径不变；精确查询为空、错误或JSON/entry无效时回到原宽泛metadata与公开搜索页回退。旧metadata分支的畸形items、description和star字段也保守处理，不因新查询失败而崩溃。本轮没有加入CGNN专用映射、出版页跟随能力、手动仓库注入或改写原失败结果。

该代次9个受影响测试文件最终 **143 passed、0 skipped、0 failures/errors**，pytest日志51.71秒（XML suite计时50.638秒），1个既有PyPDF2弃用warning；212个产品文件和这9个测试文件前后字节相同。独立固定脚本另有10组probe全部通过，覆盖exact HTTP参数、rank/空description、候选身份、用户/PDF优先、离线/mock、arXiv原路径、畸形exact/metadata响应、API/JSON失败与引号/换行/长度边界；它们没有联网或运行作者代码。72项初步fixture、143项整合、10组独立probe以及396/1等旧代次都有重叠或用途不同，不能相加，也没有重新执行历史全量回归。命令、前后hash、XML和日志为 `.tmp/acceptance_20261115/readme_discovery_verified_20261116/`；便携摘要为 `docs/evidence/readme_discovery_final_20261116.json`。

两份独立公共HTTP观察对CGNN原始标题查询 `"Continuous Graph Neural Networks" in:readme` 均返回200，未使用Authorization；30条总结果中首位为 `DeepGraphLearning/ContinuousGNN`，description为null、47 stars。两次保存的响应SHA均为 `42805609972ce6ab0e39997f2c9296125d47586b697beb9f3d8ab8b8169b6784`。使用保存响应只读重放原查询后，生产发现函数选择该仓库，仍保留未确认候选身份；模型调用、作者执行及训练均为0，原09ad ERROR结果及产品/registry在重放前后均未改变。证据为 `.tmp/acceptance_20261116/readme_discovery_cgnn_network_replay_20261116.json`、`readme_discovery_real_http_20261116.json`、`readme_discovery_peer_probe_20261116.json`。这只能证明检索/回放修复，不能当作完整网页验收或科学复现。

随后在相同bfceea代次重新冻结 `data/runtime/cgnn_discovery_regression_20261116_source_freeze.json`，`independent_eligible=false`，从8526提交普通回归网页任务 `cgnn_discovery_regression_web_20261116`，产物根为 `data/recovery/c93fa831b17c4d69bbf29879c65d14ab`。此次真实发现已取得官方 `DeepGraphLearning/ContinuousGNN` 固定原提交，15个作者原文件（包含6个Cora输入）与13处文本/hash绑定全部核对通过。数据原字节基准采用原始Git commit blobs；此前Windows clone有14个autocrlf转换文件，不能以其checkout字节误判生产源码变化。规范审计未归一化或修改作者文件；源修复为not_needed。

该轮原始终态为COMPLETED、父进程success=true/code0，但**实际训练为0轮、0次优化器更新**，原结果保留且不能视为训练完成。生产计划只选择README的 `python run_cora_cgnn.py`（cwd=src），没有将launcher展开成原始train.py子命令。原launcher通过os.system调用裸python，子进程从PATH选择了Windows Store Python3.11，却继承为Python3.12准备的cpython-312依赖目录，因NumPy1.26.4的C扩展导入失败，在train.py第3行即退出。父launcher忽略os.system返回，自身自然返回0，observer只记录到父进程0次更新；子进程数字退出码没有直接采到，不能编造。原stderr中Python版本/依赖路径和训练前导入堆栈独立证明没有进入任何epoch，不能只靠父进程自然返回推断400轮完成或实际张量设备。

正式比较为unavailable，metric_records和comparisons均为空，paper_metrics_verified=false、is_reproduced=null；没有手工补指标或改终态。保存报告与结构化结果一致，18项清理全部通过，训练Python/依赖已释放，作者源码/原始失败和报告保留。8526服务核对wrapper28216与Python24100/conhost5664后已关闭，三者均确认退出。Markdown/ZIP浏览器下载和刷新重连仍未执行；该18/18只属于本次bfce回归，不覆盖上次09ad错误仓库17/18。

规范终态审计为 `.tmp/acceptance_20261116/cgnn_regression_canonical_audit_20261116.json`，父成功/子失败独立审计为 `cgnn_false_parent_success_audit_20261116.json`；便携摘要和主要证据hash为 `docs/evidence/cgnn_regression_20261116.json`。212个bfce产品文件与78条台账在终态、下一轮修改之前的冻结检查已保存在不可变审计中；后续通用launcher guard修改属于新代次，不能以当前工作区永远等于bfce作断言。该样本继续为regression，不是新论文或独立科学复现通过。


最终Python launcher与数据路径修复代次为 `fbf9de06a97c57bbe274a616c7785cdd815dbaddc4e5f776254efc7adce734de`，213个产品文件。新增 `src/author_python_launcher.py` 只对有固定源码、受限标准库与完整可证明单次调用的wrapper做有界AST分析，不导入或执行作者代码。验证器拒绝这类裸父入口，将原child的完整argv、cwd、源码位置与哈希反馈给既有模型重规划；README字面量与源码推断两级回退也保留该拒绝，不自动改用训练入口默认值。未知语义、多次child原生batch仍保留原路径，不截短作者重复；这不是通用子进程完成核验，也没有新增对后续模型child全部参数的通用等价证明。

同代次将 `--dataset` / `--dataset_name` 中的路径保留为unverified，不以basename猜数据集，也不把完整目录错判成已知标签冲突。普通模型计划可带已有warning继续，运行时数据身份仍未知；显式标签冲突仍拒绝，确定性回退仍要求与用户请求静态匹配，不接受unverified。CGNN保存计划只读重放确认：原wrapper和两级回退均拒绝；原源码完整child参数（400轮、seed1、cwd=src）仅在内存中验证接受，目录型数据选择仍unverified。20个原始来源、结果、指标及作者文件前后哈希一致，训练/API调用均为0，未注入生产命令或改写旧COMPLETED/指标/比较。重放为 `.tmp/acceptance_20261116/python_launcher_cgnn_savedplan_replay_20261116.json`。

该最终代次12个受影响文件整合 **512 passed、12 skipped、0 failures/errors**，pytest日志46.94秒，XML suite46.799秒；213个产品文件及12个测试文件前后字节完全相同，另有1项既有PyPDF2弃用warning。12项跳过全部需要专用CPU Torch缓存，不计为native兼容通过。独立v2固定脚本的52个launcher及数据路径probe全部通过，绑定最终launcher `9fe004...` 与selection `13e001...`；旧v1的25项只属于较早 `875c7c...` 代次，原文件保留，不覆盖或冒充最终验证。各组与历史回归有重叠，不相加，当前未重跑历史全量。命令、前后hash、XML、日志、v2 probe与重放见 `docs/evidence/python_launcher_final_20261116.json`；本轮文档没有改动台账、产品、测试或原始失败。

随后在同一最终代次重新冻结 `data/runtime/cgnn_launcher_regression_20261116_source_freeze.json`（213个产品文件、78条台账、digest `df16341b...`、`independent_eligible=false`）。8527真实网页回归 `cgnn_launcher_regression_web_20261116` 已终态ERROR，产物根为 `data/recovery/4bca22b409204239ae44f67b2e6c23f1`。规划器这次选择了完整原始child命令，26个argv token、cwd=src、400轮和原超参均与作者launcher一致；15个作者文件（含6个Cora文件）逐字节匹配固定Git commit blobs，未改作者源码。

实际命令在训练前缺少 `orion` 导入，既有恢复器自动添加该依赖后，第二轮安装在“Getting requirements to build wheel”阶段失败，最终exit=-4、0 epochs/0 updates，不能称400轮已完成。现有持久化日志只保留695字符的通用构建错误，没有失败包名或底层trace；无法据此认定具体传递依赖或Python3.12兼容性根因。初始torchdiffeq0.0.1已有成功安装和import健康证据。18项清理全部通过，8527服务核对所属PID后已关闭；没有论文比较、MD/ZIP下载或重连证据。首份审计误把source_repair=not_applicable排除在白名单外，原结果保留；补充审计重新独立验证源码、无修改状态和完整命令。便携证据与各原始审计hash见 `docs/evidence/cgnn_launcher_regression_20261116.json`。

同一fbf9/213代次还进行了8528 ChebNetII/Cora真实网页严格回归，请求strict_validation=true、source_repair=false，原仓库固定 `ded6c18cbe9673234071031767d17826ad632aca`。严格协议两次结构校验失败：首次证据ID漏字，第二次缺少必填alignment.status；因此严格计划unavailable，系统提示warning后按普通author_process执行，不能算严格通过。代理通过产品取消控制停止重复普通训练，原stdout已输出8/10次结果，未完成10次且没有最终capture，优化器更新总数未知。

8528最终ERROR/interrupted，active runs/workers/executions全部归零，环境released且无残留错误；标准清理14/18，4项缺失属于中断后未生成的最终报告/归档，不能称整体18/18。没有独立模型重载、论文比较、MD/ZIP下载或刷新恢复。213个产品文件和78条台账在终态前后保持冻结一致，8528空闲服务核对所属29204/29296/29784后全部停止。旧949d代次ChebNetII的82.44%严格成功仍仅属于旧运行，不能移用到本轮。第一份审计因历史台账缺repository_url误报identity，原审计和脚本快照保留；v2只修正审计匹配并单独校验实际作者仓库。证据为 `docs/evidence/chebnetii_latest_strict_20261116.json`。

上述严格协议结构与安装诊断缺口随后做了两项通用修复：alignment.status在来源分析前严格检查，正面必须明确matched，缺失/非法值不推断；重试明确要求完整重发JSON、保留已有证据字段与有界失败反馈，总schema失败上限3，text/NPZ读取各2轮预算独立。真实conflict/insufficient仍立即终止，数值/来源/权重/重复次数校验不放宽。pip原有verbose日志在临时目录清理前脱敏归档，每次安装独立文件和SHA/字节/状态引用；脱敏输出限8MiB，源读取限32MiB，超限丢不完整边界行并标记不完整，缺失或归档失败不改变安装返回、异常或清理结论。

新整合代次 `889cbf5fc17141b3a4ac49fae8a394c567f36988242824fc87b5b6895ee089f4` 共214个产品文件，12个受影响测试文件 **358 passed、21 skipped、0 failures/errors**，80.40秒，产品/测试前后字节一致。21项跳过因缺少专用native CPU Torch/NumPy缓存，不作为原生兼容通过。独立协议14项和pip归档16项probe全部通过，两组与pytest计数分开、不与历史代次相加。便携证据、完整命令、XML/日志与文件hash见 `docs/evidence/protocol_install_final_20261116.json`。台账只追加既有CGNN失败与Cheb历史/最新失败记录，78篇状态不变，旧bytes快照保留。

同一889cbf/214文件代次的新冻结为 `data/runtime/chebnetii_protocol_install_strict_20261116_source_freeze.json`，registry digest `5594940f...`。8529真实网页严格回归 `chebnetii_protocol_install_strict_web_20261116` 已终态COMPLETED，strict_status=verified；产物根为 `data/recovery/999c4c96e861470698c060d4ade7e897`，run为 `repository_4a5ab5d093f842bdab4763900d8c081f`。本轮单独证明了所选ChebNetII/Cora Table6实验的严格复现，仍是已有回归，不是新论文、整篇论文或置信区间验收。正式审计18项检查及15项必需证据全部通过；便携证据为 `docs/evidence/chebnetii_protocol_install_strict_20261116.json`（SHA256 `f8b96a549b7e4037614adf1362a706d326731b423935e40abb5ce918d71392b4`）。

首个train执行已输出10次原生结果，但在原作者 `main/training.py:181` 的 `np.mean(results, axis=0)` 汇总异形列时ValueError，exit1、未生成通过的capture；原失败stdout/stderr和模型副本全部保留。已有 `numpy_ragged_summary` 运行时兼容器按固定源码SHA和10行“标量、标量、float32[11]”schema，仅在内存AST适配181/182行的mean/var汇总；原作者文件未打补丁，source_repair=false。随后在新的execution_id完整重跑原命令和全部10次实验，未沿用首失败模型，也未将首轮训练加进最终计数。

完整重试在CPU上保留原1000轮上限、early_stopping=200、全部10次重复和val_loss最佳模型选择，实际更新次数为536、584、497、596、449、561、509、484、528、572，共 **5316次**；每次均按原epoch+1核对，独立评估全部1000个测试节点。训练捕获PID2328与独立重载复算PID9248不同，10组原模型/输入及预测核对通过；独立平均准确率为 **82.44%**，论文Table6/Cora参考 **82.42%**，差 **+0.02个百分点**，满足冻结的5%相对参考容差。122个原作者文件、8个原始Cora文件、20个最终模型/输入文件哈希重核通过；这些计数和数值来自本轮，未移用旧949d运行。

首次浏览器CLI session22726退出1，原因是报告重连检查用 `.first` 选中了非活动tab中的隐藏marker并等待可见超时；这不是训练或数值比较失败，也不记为原CLI直接exit0。独立交付continuation在内存中改为 `.filter(visible=True).first` 后，真实重连页面、比较表、Markdown/ZIP下载、manifest、结构化证据、完整输出附件与刷新恢复全部通过，原failure.json保留；当时889cbf冻结产品和原结果均未改写。任务active run/worker/execution全部归零，标准清理 **18/18**，依赖及训练Python已释放；8529空闲服务核对所属26216/3020/36788后全部停止，stopreceipt亦由便携证据引用。

本轮真实pip安装成功并留存脱敏日志，SHA和大小通过直接长路径核验；原源文件39,425,323字节，只读取32MiB、最多保存8MiB，因此 `complete=false`、`truncated=true`、`incomplete_source=true`，不能称完整安装日志。8529运行、正式审计及便携证据写入期间，889cbf/214文件和78条台账保持不变；后续源码修改另记代次。

针对先前21项native跳过，随后在**同一889cbf代次、相同12个测试文件**上用应用目录外新建的独立公共wheel CPU缓存补测，结果 **379 passed、0 skipped、0 failures/errors**，pytest183.67秒，XML183.367秒，产品和测试前后字节一致。该补测执行了原21项native fixture，含测试数据上的实际训练和重载；原358通过/21跳过证据仍保留，379是本次总数，不与358相加，不证明新论文、CUDA或历史全量回归。回执、XML、日志、命令和缓存安装/健康证据见 `docs/evidence/protocol_install_native_final_20261116.json`。

交付定位修复随后落入浏览器验收脚本，形成独立新代次 `8186a4da6e4588b160a941cdff77525c285befe7e0825518428ff61752bb0242`（214个产品文件）。修复先筛选可见marker再取first，保留原数值、表格、ZIP、manifest、证据、附件和重连断言；hidden-only的参考达标/未达标案例仍必须失败。3个受影响测试文件整合 **288 passed、0 skipped、0 failures/errors**，pytest11.87秒，XML10.668秒，产品和测试前后不变，证据为 `docs/evidence/browser_visible_marker_final_20261116.json`。这不是在8186a4上重训ChebNetII；8529科学结果和独立交付continuation仍绑定889cbf。288、379及其他历史测试有重叠且对应不同源码范围，不相加，也不声称当前代次重跑历史全量。

保留的失败/中断证据：

- 初次并行回归只到 3%，无最终 XML/receipt，不计为通过。
- 初次 ChebNetII 环境安装因资源不足中断；任务为 orphaned，清理未确认，不冒充已释放。
- 随后的顺序 ChebNetII 运行在作者正常提前停止后被错误的固定步数契约拒绝，状态 ERROR，环境已释放，运行期间源码未改变。证据：`.tmp/acceptance_20261115/chebnetii_sequential_1794737854640934500/receipt.json`。
- 两次早期浏览器尝试均未创建作者执行任务，不计为论文验收。

## 范围

DropMessage 原文第 1 页明确链接作者仓库。静态筛选记录为 `docs/evidence/dropmessage_screening_20261115.json`，PDF SHA256 为 `9c3a44fda4b8291057d43d80bcb431ed5bf1e65f162f66fce7b97685b17a1e4c`，仓库固定为 `1b52da82daf52a426fb7364fea60eb90b38d0b8b`。单个文档种子的普通运行不能证明论文多次实验统计；兼容补丁必须在报告中标明。

NDLS 静态证据为 `docs/evidence/ndls_screening_20261115.json`，PDF 第17页 Table6 明确列出 `zwt233/NDLS`，第8页 Table3 的Cora参考为84.6±0.5%。原默认1次实验、dropout0.5及原始标签平滑/test选择流程与论文10次统计/搜索设置存在差异，必须在普通报告中保留；不能据此宣称整篇论文严格复现。

本轮未关闭 issue。#34 的 DGL 独立来源证明和 #42 的 Windows 打包仍是后续独立工作。
