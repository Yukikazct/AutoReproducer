# Windows 安装与启动

在 64 位 Windows 10/11 上运行 `AutoReproducerSetup.exe`，使用当前用户账户安装。从开始菜单打开 **AutoReproducer**，或双击安装目录中的 `package\AutoReproducer.exe`。启动器在通知区域显示启动进度，准备完成后用默认浏览器打开当前用户的本地工作台，其监听地址为 `127.0.0.1`。首次启动无需安装 Python、pip 或 Git。安装包未签名。

默认从 8501 向后选择空闲端口。再次打开同一入口会打开已有服务。关闭浏览器标签页后实验仍可继续。在通知区域右键选择 **退出并停止本次任务**，或从开始菜单选择 **退出 AutoReproducer**。启动器先通知属于本次实例的运行取消，等待最多 20 秒，再释放整个服务进程树及其文件锁。建议先在页面中取消耗时任务，等报告保存后退出，以保留完整的取消回执。

## 配置、日志和实验文件

- 默认安装目录是 `%LOCALAPPDATA%\Programs\AutoReproducer`。应用、可创建虚拟环境的 CPython 3.12 x64、pip、MinGit 与网页依赖随包提供。`package\VERSION.json` 记录版本和构建输入摘要。
- 用户目录是 `%LOCALAPPDATA%\AutoReproducer`。`data` 保存论文、源码缓存、报告和历史记录，`logs\desktop.log`、`logs\launcher.log` 保存服务及启动器诊断。安装文件和用户数据相互独立。
- 可以在界面中填写模型服务参数。需要持久配置时，按项目 README 的格式在用户目录建立 `.streamlit\secrets.toml`，然后重启工作台。安装包仅从明确列出的仓库文件和公开依赖构建。
- 可通过 `AUTOREPRO_DESKTOP_HOME` 指定专用的绝对用户目录。应用数据与实验依赖也沿用 `AUTOREPRO_DATA_ROOT`、`AUTOREPRO_DEPS_ROOT`。更改目录前退出应用。
- 首次真实实验可能下载作者仓库、数据、PyTorch 和其他原生包。下载量和解压后的用量随论文及设备变化，开始前在页面内检查网络、磁盘空间和设备资源。GPU 模式还需要受支持的 NVIDIA GPU 和驱动。运行失败时可在任务页看到阶段和原始错误，启动失败时可从托盘打开日志目录。
- 源码、数据和结果可跨任务保留。当前产品在任务结束时自动释放托管论文依赖及其下载缓存。执行实验时请按当前环境策略预留再次安装的时间。[环境生命周期](../../AutoReproducer/docs/dependency_management.md)

## 升级与卸载

退出后在同一安装目录运行新版安装包。安装器也会请求正在运行的实例正常退出，解包成功后再切换程序目录。用户配置和历史数据保留。通过 Windows“已安装的应用”或 `Uninstall.exe` 卸载。卸载对话框默认保留用户目录；明确选择删除时会清除本应用创建并带归属标识的用户目录。外部指定的数据根或依赖根由用户单独管理。

## 构建与验收

在带 Git、Python 3.11+ 和 .NET Framework 4.x 编译器的 x64 Windows 构建机上，从仓库根目录运行以下命令。锁文件指定 Windows/CPython 3.12 的应用 wheel 及本地 C++ 运行库版本和 SHA-256。NSIS、Python 和 MinGit 也按固定版本及 SHA-256 获取。每次使用独立临时目录收集文件，不复制工作区内的环境、私有配置或运行数据。安装本身离线完成。

```powershell
python packaging/windows/build.py --version 0.1.0.0 --output D:\ar-dist --cache D:\ar-build-cache
python packaging/windows/smoke.py D:\ar-dist\AutoReproducerSetup.exe --work D:\ar-smoke
python packaging/windows/paper_acceptance.py D:\ar-dist\AutoReproducerSetup.exe --work D:\ar-paper
python packaging/windows/limits_acceptance.py --package D:\ar-paper\程序\package --work D:\ar-limits
```

烟测需要空工作目录，使用仅含 Windows System32 的 PATH，在中文和含空格的隔离目录里安装、创建子 venv、实际渲染页面、复用实例、重启、升级及验证两种卸载选择。默认通过 `/PORTABLE` 仅跳过开始菜单和卸载表的注册，不影响运行时及安装文件。全新 Windows CI 机器用 `--registered` 覆盖正常系统注册。自动化会用 `--no-browser` 启动真实服务，用户双击时会打开默认浏览器。需较长时间和公网访问的 CPU 验收会执行官方 Neural ODE 螺旋预设，归档误差指标、导出报告并检查离线源码复用。

失败测试在空缓存中限制测试子进程使用 Git 的 HTTPS 传输，再分别屏蔽 CUDA 设备、将依赖目录的剩余空间要求设为超过该卷实际容量。三种情况下都要显示对应原因并停止训练准备。测试不会填满磁盘，也不会更改系统网络设置。

在全新且未安装 Python/Git 的 Windows 虚拟机中，将 `AutoReproducerSetup.exe`、`smoke.py` 和 `clean-guest.ps1` 放入同一目录，使用普通用户 PowerShell 执行以下命令。脚本记录安装前的系统与命令清单，使用安装包自己的 Python 验证系统注册、启动和卸载，并保留验收 JSON。

```powershell
.\clean-guest.ps1 -Installer .\AutoReproducerSetup.exe -EvidenceDirectory "$env:TEMP\AutoReproducer-clean-test"
```

`AutoReproducerSetup.exe.sha256` 用于核对具体构建产物。构建环境或源码变化会影响二进制字节。12 月 12 日的安装包通过了 8 项烟测。安装后核对了 300 份应用文件，执行了 2,000 轮 Neural ODE CPU 训练，检查了离线源码缓存复用、历史、导出、下载失败及资源不足的提示。该轮使用已有开发环境的 Windows 11 主机、隔离 PATH 与用户目录，未执行干净来宾、默认浏览器或开始菜单的现场验收。[本机验收记录](validation-20261212.json) · [依赖许可](THIRD-PARTY.md)
