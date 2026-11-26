; ============================================================================
;  OpenLY 安装包脚本 —— 分卷版（适配 GitHub Release 单个资产 2 GiB 上限）
;
;  源码 = E:\pyfile\OpenLY-pro1\dist\OpenLY （OpenLY.exe + _internal，6240 文件 / 5.32 GB）
;
;  与单文件版 OpenLY.iss 的唯一区别：
;    DiskSpanning=yes + DiskSliceSize，产物拆成 setup.exe + setup-1.bin + setup-2.bin，
;    每个分卷 < 1.8 GB，可分别作为 GitHub Release 资产上传（单个资产必须 < 2 GiB）。
;
;  用户侧安装方式：
;    把 setup.exe、setup-1.bin、setup-2.bin 全部下载到同一个文件夹，
;    双击 setup.exe 即可（安装程序会自动按序读取同目录的分卷）。
;
;  编译：& "D:\InnoSetup7\Inno Setup 7\ISCC.exe" "E:\pyfile\OpenLY-pro1\installer\OpenLY-Split.iss"
; ============================================================================

#define MyAppName        "OpenLY"
#define MyAppExeName     "OpenLY.exe"
#define MySourceDir      "E:\pyfile\OpenLY-pro1\dist\OpenLY"
; 与 OpenLY.iss 一致：版本号从 OpenLY.exe 的版本资源读取（由 tools/gen_version_info.py 生成）
#define MyAppVersion     GetStringFileInfo(AddBackslash(MySourceDir) + MyAppExeName, "ProductVersion")
#define MyAppVersionInfo GetVersionNumbersString(AddBackslash(MySourceDir) + MyAppExeName)
#define MyIcoFile        "E:\pyfile\OpenLY-pro1\installer\OpenLY.ico"
#define MyOutputDir      "E:\pyfile\OpenLY-pro1\installer\output-split"

[Setup]
AppId={{2C0E9A41-7B36-4C8D-9F51-3A6D2B7E8C15}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
VersionInfoVersion={#MyAppVersionInfo}
VersionInfoCompany=OpenLY
VersionInfoDescription=OpenLY 安装程序

DefaultDirName=D:\InfoSetup\{#MyAppName}
DisableDirPage=no

DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes

; 程序把 SETTINGS.json / logs 写在安装目录，安装目录必须可写 → 免管理员
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

OutputDir={#MyOutputDir}
OutputBaseFilename={#MyAppName}-Setup-{#MyAppVersion}
SetupIconFile={#MyIcoFile}
UninstallDisplayIcon={app}\{#MyAppExeName}
WizardStyle=modern

; ---- 分卷设置 ----
; 每卷 1.8 GB（1,800,000,000 字节 ≈ 1.68 GiB），远低于 GitHub 的 2 GiB 单文件上限
DiskSpanning=yes
DiskSliceSize=1800000000
SlicesPerDisk=1

; 5.3 GB 数据 → LZMA2 最大压缩
Compression=lzma2/max
SolidCompression=yes
LZMADictionarySize=65536

ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

CloseApplications=yes
RestartApplications=no

ShowLanguageDialog=no

[Languages]
Name: "cn"; MessagesFile: "ChineseSimplified.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务："

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "立即启动 {#MyAppName}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\logs"
