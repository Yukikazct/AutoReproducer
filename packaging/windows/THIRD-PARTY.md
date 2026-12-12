# Windows 安装包的第三方组件

安装包分发 CPython 3.12.10 x64（Python Software Foundation License，见 `python/LICENSE.txt`），包括标准库、venv、ensurepip 和 pip。来源为 Python 官方 NuGet 包。[CPython 分发](https://www.nuget.org/packages/python/3.12.10)

MinGit 2.56.1.2 x64 提供 Git、HTTPS 和证书支持。Git 使用 GPLv2，随附工具各自的许可及归属文件保存在 `git/LICENSE.txt`、`git/mingw64/share/licenses/` 和 `git/usr/share/licenses/`。各上游组件、对应源码与构建配方可通过该版本发布和 Git for Windows SDK 查阅。[发布及源码](https://github.com/git-for-windows/git/releases/tag/v2.56.1.windows.2) · [构建与包源码](https://github.com/git-for-windows/build-extra)

Microsoft Visual C++ 运行库通过固定摘要的 `msvc-runtime` wheel 提供，按应用本地方式部署原始 DLL。其再分发遵循 Microsoft Visual Studio Distributable Code 条款，随包清单在 `python/Lib/site-packages/msvc_runtime-*.dist-info/licenses/LICENSE`。[Microsoft 再分发清单](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution)

应用 Python 依赖的许可及版权声明随 wheel 保存在 `python/Lib/site-packages/*dist-info/`。Noto Sans SC 的许可证随字体分发。安装包使用 NSIS 3.11 构建，Windows 启动器使用系统自带的 .NET Framework。各下载组件的 SHA-256 见安装目录下的 `package/VERSION.json` 及源码中的 `packaging/windows/requirements-win312.lock`。[NSIS 许可](https://nsis.sourceforge.io/License)
