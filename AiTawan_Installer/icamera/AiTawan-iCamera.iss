; ============================================================================
;  AiTawan iCamera (AiTawan Solution) - Windows installer (Inno Setup 6.3 or newer)
;
;  Build:   python build_icamera.py [--tool nuitka]
;           ISCC.exe /DMyAppVersion=1.0.0.0 AiTawan-iCamera.iss
;  Input:   dist\iCamera\          (iCamera.exe + support files)
;           dist\plugin\icamera\   (the iCamera box for AiTawan Platform, raw .py files)
;  Output:  Output\AiTawan-iCamera-Setup-<version>.exe
;
;  What it does
;   - installs iCamera to C:\Program Files\AiTawan-iCamera (+ Start-menu / optional desktop shortcut)
;   - installs the iCamera box into the platform's plugin folder (from C:\ProgramData\AiTawan\config.json,
;     default C:\AiTawan-Plugins) -> folder "icamera"
;   - checks that the Hikrobot MVS Runtime is installed (MvCameraControl.dll) and warns if not.
;     The user installs the Runtime from Hikrobot; it is never included.
;   - MvImport (Hikrobot's Python wrapper): NOT included until Hikrobot allows redistribution in writing.
;     After that permission: ISCC.exe /DMvImportDir=<folder with MvCameraControl_class.py> ...
;     copies it to {app}\MvImport (iCamera looks there before the MVS folders).
;
;  Silent install:  AiTawan-iCamera-Setup-1.0.0.0.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART [/TASKS="desktopicon"]
; ============================================================================

#define MyAppName "AiTawan iCamera"
#ifndef MyAppVersion
  #define MyAppVersion "1.0.0.0"
#endif
#define MyAppPublisher "AiTawan Solution"
#define MyAppExeName "iCamera.exe"
#define DefaultPluginDir "C:\AiTawan-Plugins"

[Setup]
; Never change AppId: it links upgrades and the uninstaller to earlier versions.
AppId={{C5A4E089-DA0D-403D-B79A-91477724BAA4}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppCopyright=(c) AiTawan Solution
VersionInfoCompany={#MyAppPublisher}
VersionInfoProductName={#MyAppName}
VersionInfoVersion={#MyAppVersion}
DefaultDirName={autopf}\AiTawan-iCamera
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
OutputDir=Output
OutputBaseFilename=AiTawan-iCamera-Setup-{#MyAppVersion}
#ifexist "assets\app.ico"
SetupIconFile=assets\app.ico
#endif
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
CloseApplications=yes
; the iCamera box is a compiled module loaded by AiTawan Platform: Windows locks it while the platform runs,
; so setup asks to close the platform first (same mutex name as AiTawan-Platform.iss)
AppMutex=AiTawan-Platform-Running
RestartApplications=no
#ifexist "LICENSE.txt"
LicenseFile=LICENSE.txt
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
Type: filesandordirs; Name: "{app}\*"
; old box files (an upgrade replaces the whole box)
Type: filesandordirs; Name: "{code:GetPluginDir}\icamera"

[Dirs]
Name: "{code:GetPluginDir}"; Permissions: users-modify; Flags: uninsneveruninstall
; camera IDs (camera_ids.json) shared by all users of this PC; kept on uninstall
Name: "{commonappdata}\AiTawan\icamera"; Permissions: users-modify; Flags: uninsneveruninstall

[Files]
Source: "dist\iCamera\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "dist\plugin\icamera\*"; DestDir: "{code:GetPluginDir}\icamera"; Flags: ignoreversion recursesubdirs createallsubdirs
#ifdef MvImportDir
; only with Hikrobot's written permission (see DECISIONS.md)
Source: "{#MvImportDir}\*.py"; DestDir: "{app}\MvImport"; Flags: ignoreversion
#endif

[Icons]
Name: "{group}\iCamera"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\iCamera"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,iCamera}"; \
    Flags: nowait postinstall skipifsilent runasoriginaluser

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
Type: filesandordirs; Name: "{code:GetPluginDir}\icamera"

[Code]
function ConfigFile(): String;
begin
  Result := ExpandConstant('{commonappdata}\AiTawan\config.json');
end;

{ The platform's own flat config.json: "plugin_dir": "C:\\AiTawan-Plugins" }
function ReadPluginDir(): String;
var
  Lines: TArrayOfString;
  Text, Needle: String;
  I, P: Integer;
begin
  Result := '{#DefaultPluginDir}';
  if not LoadStringsFromFile(ConfigFile(), Lines) then
    Exit;
  Text := '';
  for I := 0 to GetArrayLength(Lines) - 1 do
    Text := Text + Lines[I] + ' ';
  Needle := '"plugin_dir"';
  P := Pos(Needle, Text);
  if P = 0 then
    Exit;
  Delete(Text, 1, P + Length(Needle) - 1);
  P := Pos('"', Text);
  if P = 0 then
    Exit;
  Delete(Text, 1, P);
  P := Pos('"', Text);
  if P = 0 then
    Exit;
  Text := Copy(Text, 1, P - 1);
  StringChangeEx(Text, '\\', '\', True);
  if Text <> '' then
    Result := Text;
end;

function GetPluginDir(Param: String): String;
begin
  Result := ReadPluginDir();
end;

function MvsRuntimeFound(): Boolean;
var
  Root: String;
begin
  Root := GetEnv('MVCAM_COMMON_RUNENV');
  Result := (Root <> '') and FileExists(AddBackslash(Root) + 'Win64_x64\MvCameraControl.dll');
end;

function MvImportFound(): Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\MvImport\MvCameraControl_class.py'))
         or FileExists(ExpandConstant('{commonpf32}\MVS\Development\Samples\Python\MvImport\MvCameraControl_class.py'))
         or FileExists(ExpandConstant('{commonpf64}\MVS\Development\Samples\Python\MvImport\MvCameraControl_class.py'));
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Missing: String;
begin
  if CurStep <> ssPostInstall then
    Exit;
  Missing := '';
  if not MvsRuntimeFound() then
    Missing := Missing + '  - Hikrobot MVS Runtime (MvCameraControl.dll) - install it from Hikrobot' + #13#10;
  if not MvImportFound() then
    Missing := Missing + '  - Hikrobot MVS Python wrapper MvImport (comes with the full Hikrobot MVS)' + #13#10;
  if Missing <> '' then
    SuppressibleMsgBox('iCamera was installed, but Hikrobot software was not found:' + #13#10#13#10 + Missing +
      #13#10 + 'Install Hikrobot MVS (from Hikrobot) before using the cameras.' + #13#10 +
      'iCamera does not include Hikrobot software.', mbInformation, MB_OK, IDOK);
end;
