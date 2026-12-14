# #41：作者 CLI 与设备计划一致性（2026-11-19）

真实 TCN 网页运行的计划标为 CUDA，但原作者的 `--cuda` 是 `action='store_false'`，使 `if args.cuda:` 下的设备迁移不执行。PyTorch CUDA wheel 安装成功并不能证明作者程序实际走了 CUDA。原运行和完整 GPU 对照见 `docs/issue74_tcn_20261119.md`。

## 本次修复

- 从固定入口源码读取原生 `argparse` 动作、默认值和实际 argv，并核对直接受布尔条件控制的 CUDA 调用。只在所有选中步骤的直接可见 CUDA 调用都明确被关掉时拒绝 `device=cuda`，或保留显式合理的 CPU 计划、锁定 CPU 依赖。
- 冲突作为结构化证据反馈给规划器，包括原命令、入口哈希和动作、分支与调用行号。重试耗尽时保留失败，不切换到另一条 README 示例。程序不删除作者参数或代选另一项实验。
- 对动态布尔逻辑、可见无条件 CUDA 调用、参数对象变更及多阶段混合设备不作静态结论。这不是实测设备跟踪或论文指标核验。

## 真实计划回放

回放原 PDF 网页任务 `repository_070402b439b04ed1935cf9d9ab859a34` 的程序计划。作者版本 `2f8c2b817050206397458dfd1f5a25ce8a32fe65`；`TCN/adding_problem/add_test.py` SHA-256 `ede965ca5bdc9e8f2cda0b7d3cb71deccabcea417fdd9155a5a855f08fc49891`。第 13 行声明 `store_false`，第 62 行判断 `args.cuda`，第 63 行迁移模型。

| 计划设备 | 原命令变化 | 校验结果 |
| --- | --- | --- |
| CUDA | 保留误传的 `--cuda` | 安装前拒绝，证据阶段 `author_device_placement` |
| CPU | 保留 `--cuda` | 通过，`torch==2.5.1+cpu` |
| CUDA | 省略 `--cuda`，保留作者 CUDA 默认 | 通过，`torch==2.5.1+cu121` |

三种校验都保留 `cwd=TCN/adding_problem`、`--seq_len 600 --ksize 8 --nhid 24` 和其余作者默认值。此次只回放计划，未调用 API、重装依赖或重训；不会改变原网页运行的中断结论。#41 其余运行时和数值核验继续开放。

关联的设备、作者计划、README 规划、CLI 推断和仓库计划测试：271 passed、12 skipped。覆盖逆向开关、默认值、无条件 CUDA、动态参数及模型重试不切换实验。
