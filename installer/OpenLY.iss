; ============================================================================
;  OpenLY 安装包脚本  (Inno Setup 6.5+)
;
;  源码 = PyInstaller onedir 输出：E:\pyfile\OpenLY-pro1\dist\OpenLY
;          （OpenLY.exe + _internal，共 5937 个文件 / 5.3 GB）
;
;  编译方式：
;    1) 双击本文件 → Inno Setup Compiler 打开 → 按 F9（或用菜单 Build > Compile）
;    2) 命令行：& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" "E:\pyfile\OpenLY-pro1\installer\OpenLY.iss"
;
;  产物：E:\pyfile\OpenLY-pro1\installer\output\OpenLY-Setup-<version>.exe （约 2.3~3.2 GB）
; ============================================================================

#define MyAppName        "OpenLY"
#define MyAppExeName     "OpenLY.exe"
#define MySourceDir      "E:\pyfile\OpenLY-pro1\dist\OpenLY"

; 版本号不在此手写：OpenLY.exe 的版本资源由 PyInstaller 从
; openly/share/version.py 生成，这里直接读取，保证 exe / 安装包一致。
; 注意：必须先完成 PyInstaller 打包，再编译本脚本。
#define MyAppVersion     GetStringFileInfo(AddBackslash(MySourceDir) + MyAppExeName, "ProductVersion")
#define MyAppVersionInfo GetVersionNumbersString(AddBackslash(MySourceDir) + MyAppExeName)

#define MyIcoFile        "E:\pyfile\OpenLY-pro1\installer\OpenLY.ico"
#define MyOutputDir      "E:\pyfile\OpenLY-pro1\installer\output"

[Setup]
; AppId 是"同一个软件"的身份证，用于升级覆盖安装和卸载识别，发布后不要再改
AppId={{2C0E9A41-7B36-4C8D-9F51-3A6D2B7E8C15}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
VersionInfoVersion={#MyAppVersionInfo}
VersionInfoCompany=OpenLY
VersionInfoDescription=OpenLY 安装程序

; 安装目录：按你的要求固定在 D:\InfoSetup\OpenLY，安装向导里仍可手动改
DefaultDirName=D:\InfoSetup\{#MyAppName}
DisableDirPage=no

DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes

; 免管理员权限安装。程序运行时会把 SETTINGS.json / logs 写在安装目录，
; 所以安装目录必须可写 —— 固定到 D:\ 比 Program Files 安全。
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

OutputDir={#MyOutputDir}
OutputBaseFilename={#MyAppName}-Setup-{#MyAppVersion}
SetupIconFile={#MyIcoFile}
UninstallDisplayIcon={app}\{#MyAppExeName}
WizardStyle=modern

; 5.3 GB 数据 → 用 LZMA2 最大压缩 + 独立进程（避免编译期内存占用过高）
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMADictionarySize=65536

ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

; 安装/卸载前自动结束正在运行的 OpenLY（避免文件占用）
CloseApplications=yes
RestartApplications=no

ShowLanguageDialog=no

[Languages]
; 中文界面（本目录下的 ChineseSimplified.isl，来自 Inno Setup 官方仓库，要求 6.5.0+）
Name: "cn"; MessagesFile: "ChineseSimplified.isl"
; 英文兜底
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务："

[Files]
; exe 与 _internal 整体复制，不重命名、不展开
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "立即启动 {#MyAppName}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; 只清运行期生成的日志目录；SETTINGS.json（含项目列表）保留给用户手动处理
Type: filesandordirs; Name: "{app}\logs"

; ----------------------------------------------------------------------------
; 说明 / 可选项
;
; 1. 若想装到 Program Files：把 DefaultDirName 改成 {autopf}\{#MyAppName}，
;    PrivilegesRequired 改成 admin。但程序把 SETTINGS.json、logs 写在安装目录，
;    非管理员运行时会被 UAC 虚拟化重定向（配置"丢失"），不建议。
;
; 2. 想再压小体积：Compression=lzma2/ultra64（更慢，收益有限）或
;    Compression=none（几分钟编完，产物约 5.4 GB，适合内网分发）。
;
; 3. 中文向导报错（Inno Setup 版本低于 6.5）时：删掉 cn 语言行，或从
;    https://jrsoftware.org/files/istrans/ 换对应版本的 ChineseSimplified.isl。
;
; 4. 安装包要签名的化，在 [Setup] 里加 SignTool 配置并对 exe 做代码签名，
;    否则 SmartScreen 可能提示"未知发布者"。
; ----------------------------------------------------------------------------
