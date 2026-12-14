Unicode true
!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "FileFunc.nsh"
!include "x64.nsh"

Name "AutoReproducer"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\AutoReproducer"
InstallDirRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\AutoReproducer" "InstallLocation"
RequestExecutionLevel user
ManifestDPIAware true
SetCompressor /FINAL zlib
ShowInstDetails show
ShowUninstDetails show
VIProductVersion "${PRODUCT_VERSION}"
VIAddVersionKey "ProductName" "AutoReproducer"
VIAddVersionKey "ProductVersion" "${PRODUCT_VERSION}"
VIAddVersionKey "FileVersion" "${PRODUCT_VERSION}"
VIAddVersionKey "FileDescription" "AutoReproducer Windows x64 Setup"
VIAddVersionKey "LegalCopyright" "AutoReproducer contributors"

!define ARP "Software\Microsoft\Windows\CurrentVersion\Uninstall\AutoReproducer"
Var portable
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\package\AutoReproducer.exe"
!define MUI_FINISHPAGE_RUN_NOTCHECKED
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"
!insertmacro MUI_LANGUAGE "English"

Function .onInit
    ${IfNot} ${RunningX64}
        MessageBox MB_OK|MB_ICONSTOP "需要 64 位 Windows 10 或更新版本。"
        Abort
    ${EndIf}
    SetShellVarContext current
    ${GetParameters} $0
    ClearErrors
    ${GetOptions} $0 "/PORTABLE" $1
    ${IfNot} ${Errors}
        StrCpy $portable 1
    ${EndIf}
FunctionEnd

Section "AutoReproducer"
    IfFileExists "$INSTDIR\*.*" 0 prepare
    IfFileExists "$INSTDIR\.autoreproducer-install" upgrade
    MessageBox MB_OK|MB_ICONSTOP "请选择空目录或之前的 AutoReproducer 安装目录。" /SD IDOK
    Abort
  upgrade:
    IfFileExists "$INSTDIR\package\AutoReproducer.exe" stop_existing
    IfFileExists "$INSTDIR\package.old\AutoReproducer.exe" 0 prepare
    ClearErrors
    Rename "$INSTDIR\package.old" "$INSTDIR\package"
    IfErrors failed
  stop_existing:
    ExecWait '"$INSTDIR\package\AutoReproducer.exe" --stop' $0
    ${If} $0 != 0
        MessageBox MB_OK|MB_ICONSTOP "已有任务未完成退出，请从托盘退出后重试。" /SD IDOK
        Abort
    ${EndIf}
    IfFileExists "$INSTDIR\portable.flag" 0 prepare
    StrCpy $portable 1
  prepare:
    ClearErrors
    SetOutPath "$INSTDIR"
    FileOpen $0 "$INSTDIR\.autoreproducer-install" w
    FileWrite $0 "AutoReproducer Desktop"
    FileClose $0
    IfErrors failed
    ; Only an empty or previously marked product directory reaches this point.
    ; Discard a previous partial extraction before activating the new version.
    RMDir /r "$INSTDIR\package.new"
    ClearErrors
    SetOutPath "$INSTDIR\package.new"
    File /r "${PAYLOAD}\*"
    ${If} ${Errors}
        MessageBox MB_OK|MB_ICONSTOP "解包失败。请检查剩余磁盘空间及目录写权限。" /SD IDOK
        Abort
    ${EndIf}
    SetOutPath "$INSTDIR"
    IfFileExists "$INSTDIR\package\VERSION.json" 0 activate
    RMDir /r "$INSTDIR\package.old"
    ClearErrors
    Rename "$INSTDIR\package" "$INSTDIR\package.old"
    IfErrors failed
  activate:
    ClearErrors
    Rename "$INSTDIR\package.new" "$INSTDIR\package"
    IfErrors rollback
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    ${If} $portable == 1
        FileOpen $0 "$INSTDIR\portable.flag" w
        FileClose $0
    ${Else}
        CreateDirectory "$SMPROGRAMS\AutoReproducer"
        CreateShortCut "$SMPROGRAMS\AutoReproducer\AutoReproducer.lnk" "$INSTDIR\package\AutoReproducer.exe"
        CreateShortCut "$SMPROGRAMS\AutoReproducer\退出 AutoReproducer.lnk" "$INSTDIR\package\AutoReproducer.exe" "--stop"
        WriteRegStr HKCU "${ARP}" "DisplayName" "AutoReproducer"
        WriteRegStr HKCU "${ARP}" "DisplayVersion" "${PRODUCT_VERSION}"
        WriteRegStr HKCU "${ARP}" "InstallLocation" "$INSTDIR"
        WriteRegStr HKCU "${ARP}" "DisplayIcon" "$INSTDIR\package\AutoReproducer.exe"
        WriteRegStr HKCU "${ARP}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
        WriteRegDWORD HKCU "${ARP}" "NoModify" 1
        WriteRegDWORD HKCU "${ARP}" "NoRepair" 1
    ${EndIf}
    RMDir /r "$INSTDIR\package.old"
    Goto done
  rollback:
    IfFileExists "$INSTDIR\package.old\VERSION.json" 0 failed
    Rename "$INSTDIR\package.old" "$INSTDIR\package"
  failed:
    MessageBox MB_OK|MB_ICONSTOP "无法替换程序目录。请关闭正在使用应用文件的程序后重试。" /SD IDOK
    Abort
  done:
SectionEnd

Section "Uninstall"
    SetShellVarContext current
    IfFileExists "$INSTDIR\.autoreproducer-install" 0 invalid
    ExecWait '"$INSTDIR\package\AutoReproducer.exe" --stop' $0
    ${If} $0 != 0
        MessageBox MB_OK|MB_ICONSTOP "应用尚未退出，卸载已停止。" /SD IDOK
        Abort
    ${EndIf}
    ${GetParameters} $0
    ClearErrors
    ${GetOptions} $0 "/PURGEDATA" $1
    IfErrors ask purge
  ask:
    MessageBox MB_YESNO|MB_DEFBUTTON2|MB_ICONQUESTION "同时永久删除本应用创建的用户目录？其中包含配置、论文、报告与缓存。选择“否”将保留全部数据。" /SD IDNO IDNO remove
  purge:
    ExecWait '"$INSTDIR\package\python\python.exe" -I -B "$INSTDIR\package\app\desktop.py" purge' $0
    ${If} $0 != 0
        MessageBox MB_OK|MB_ICONSTOP "用户数据目录缺乏归属标识或正在使用，未能安全清理。" /SD IDOK
        Abort
    ${EndIf}
  remove:
    IfFileExists "$INSTDIR\portable.flag" files
    ReadRegStr $0 HKCU "${ARP}" "InstallLocation"
    ${If} $0 == $INSTDIR
        DeleteRegKey HKCU "${ARP}"
        Delete "$SMPROGRAMS\AutoReproducer\AutoReproducer.lnk"
        Delete "$SMPROGRAMS\AutoReproducer\退出 AutoReproducer.lnk"
        RMDir "$SMPROGRAMS\AutoReproducer"
    ${EndIf}
  files:
    RMDir /r "$INSTDIR\package"
    RMDir /r "$INSTDIR\package.old"
    RMDir /r "$INSTDIR\package.new"
    Delete "$INSTDIR\portable.flag"
    Delete "$INSTDIR\.autoreproducer-install"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
    Goto done
  invalid:
    MessageBox MB_OK|MB_ICONSTOP "安装目录缺乏归属标识，卸载已中止。" /SD IDOK
    Abort
  done:
SectionEnd
