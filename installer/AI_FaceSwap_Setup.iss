; Inno Setup Script cho AI FACE SWAP PRO (Windows 10/11 64-bit)
#define MyAppName "AI FACE SWAP PRO"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "AI FaceSwap Studio"
#define MyAppExeName "AI_FaceSwap_Pro.exe"

[Setup]
AppId={{B7A8C912-4F55-4E88-9B31-9A2F77C401E2}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
OutputDir=..\release
OutputBaseFilename=AI_FaceSwap_Setup
SetupIconFile=..\assets\app_icon.ico
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Tạo biểu tượng trên màn hình Desktop"; GroupDescription: "Tùy chọn bổ sung:"

[Files]
Source: "..\dist\AI_FaceSwap_Pro\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Gỡ cài đặt {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Khởi chạy {#MyAppName} ngay sau khi cài đặt"; Flags: nowait postinstall skipifsilent
