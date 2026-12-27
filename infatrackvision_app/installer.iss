[Setup]
AppName=InfaTrackVision
AppVersion=3.1
DefaultDirName={pf}\InfaTrackVision
DefaultGroupName=InfaTrackVision
ArchitecturesInstallIn64BitMode=x64
SolidCompression=yes

[Files]
Source: "dist\InfaTrackVision\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Run]
Filename: "{app}\InfaTrackVision.exe"; Description: "Mở InfaTrackVision ngay"; Flags: nowait postinstall skipifsilent

[Icons]
Name: "{group}\InfaTrackVision"; Filename: "{app}\InfaTrackVision.exe"
Name: "{commondesktop}\InfaTrackVision"; Filename: "{app}\InfaTrackVision.exe"; Tasks: desktopicon

[Tasks]
Name: desktopicon; Description: "Tạo shortcut trên Desktop"
