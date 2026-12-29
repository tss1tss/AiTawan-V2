; ============================================================================
;  AiTawan Platform (AiTawan Solution) - Windows installer (Inno Setup 6.3 or newer)
;
;  Build:   build.bat release            (recommended: builds, tests, signs, packs)
;  Manual:  ISCC.exe /DMyAppVersion=1.0.1.0 /DMyAppFileVersion=1.0.1.0 /DSrcRoot=E:\dev\AiTawan_V2.0.0.0\AiTawan_Platform AiTawan-Platform.iss
;  Input:   dist\AiTawan-Platform\   (output of build_exe.py, in this folder)
;           SrcRoot\examples\plugins (example plugin from the source code)
;  Output:  Output\AiTawan-Platform-Setup-<version>.exe
;
;  What it does
;   - installs the app to C:\Program Files\AiTawan-Platform (upgrade in place: an earlier
;     installation stays in its folder, e.g. C:\Program Files\AiTawan-Platform,
;     old program files removed first so no stale DLLs remain)
;   - asks for the plugin folder (default C:\AiTawan-Plugins), gives Users
;     write access and stores it in C:\ProgramData\AiTawan\config.json
;   - optional: installs the example plugin "RGB to Grayscale"
;   - Start-menu shortcuts (app, headless engine, plugin folder, quick start),
;     optional desktop icon
;   - runs "AiTawan-Platform.exe --self-test" and warns if the check fails
;   - uninstall keeps plugins + settings unless the user chooses to delete them
;
;  Silent install for IT (no questions):
;     AiTawan-Platform-Setup-1.0.1.0.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART
;        [/PLUGINDIR="D:\AiTawan-Plugins"] [/TASKS="desktopicon,exampleplugin"]
;        [/LOG="C:\Temp\aitawan-setup.log"]
; ============================================================================

#define MyAppName "AiTawan Platform"
#ifndef MyAppVersion
  #define MyAppVersion "1.0.1.0"
#endif
#ifndef MyAppFileVersion
  #define MyAppFileVersion "1.0.1.0"
#endif
#define MyAppPublisher "AiTawan Solution"
#define MyAppExeName "AiTawan-Platform.exe"
; internal name, must match run_app.APP_MUTEX_NAME (unchanged by the rename)
#define MyAppMutex "AiTawan-Platform-Running"
#define SourceDir "dist\AiTawan-Platform"
#ifndef SrcRoot
  ; default layout: E:\dev\AiTawan_V2.0.0.0\{AiTawan_Installer\platform, AiTawan_Platform} (build.bat passes SrcRoot)
  #define SrcRoot "..\..\AiTawan_Platform"
#endif
#define DefaultPluginDir "C:\AiTawan-Plugins"

[Setup]
; Never change AppId: it links upgrades and the uninstaller to earlier versions.
AppId={{9C7E3F52-5B1A-4D8E-9E0B-2F4A6C1D7B3E}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppCopyright=(c) AiTawan Solution
VersionInfoCompany={#MyAppPublisher}
VersionInfoProductName={#MyAppName}
VersionInfoVersion={#MyAppFileVersion}
VersionInfoProductVersion={#MyAppFileVersion}
DefaultDirName={autopf}\AiTawan-Platform
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
; Start-menu group always gets the current name (the old "AiTawan Platform" group is removed above)
UsePreviousGroup=no
OutputDir=Output
OutputBaseFilename=AiTawan-Platform-Setup-{#MyAppVersion}
SetupIconFile=assets\app.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
; Admin rights: Program Files, C:\ProgramData and the plugin folder permissions
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Windows 10 1809 / Server 2019 or newer
MinVersion=10.0.17763
; Setup asks the user to close a running AiTawan Platform before installing / uninstalling
AppMutex={#MyAppMutex}
CloseApplications=yes
RestartApplications=no
InfoAfterFile=QUICKSTART_TH.txt
#ifexist "LICENSE.txt"
LicenseFile=LICENSE.txt
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "exampleplugin"; Description: "Install the example plugin ""RGB to Grayscale"""; GroupDescription: "Plugins:"

[InstallDelete]
; Upgrade: remove the previous program files first (plugins/settings live elsewhere)
Type: filesandordirs; Name: "{app}\*"
; shortcuts of versions named "AiTawan Platform" (before the rename)
Type: filesandordirs; Name: "{autoprograms}\AiTawan Platform"
Type: files; Name: "{autodesktop}\AiTawan Platform.lnk"

[Dirs]
Name: "{code:GetPluginDir}"; Permissions: users-modify; Flags: uninsneveruninstall
Name: "{commonappdata}\AiTawan"; Permissions: users-modify; Flags: uninsneveruninstall

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "QUICKSTART_TH.txt"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "{#SrcRoot}\examples\plugins\rgb_to_grayscale\*"; DestDir: "{code:GetPluginDir}\rgb_to_grayscale"; \
    Tasks: exampleplugin; Flags: ignoreversion recursesubdirs createallsubdirs uninsneveruninstall

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\AiTawan Engine (headless)"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--engine-only"; \
    Comment: "Run only the Engine (no window). Logs: %LOCALAPPDATA%\AiTawan\logs"
Name: "{group}\AiTawan Platform (connect to running Engine)"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--ui-only"; \
    Comment: "Open the window for an Engine that is already running headless"
Name: "{group}\Plugin Folder"; Filename: "{code:GetPluginDir}"
Name: "{group}\Quick Start (TH)"; Filename: "{app}\docs\QUICKSTART_TH.txt"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; \
    Flags: nowait postinstall skipifsilent runasoriginaluser

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
var
  PluginPage: TInputDirWizardPage;

function ConfigFile(): String;
begin
  Result := ExpandConstant('{commonappdata}\AiTawan\config.json');
end;

{ Very small JSON reader for our own flat config.json ("key": value) }
function ReadJsonValue(const Key, Default: String): String;
var
  Lines: TArrayOfString;
  Text, Needle: String;
  I, P: Integer;
begin
  Result := Default;
  if not LoadStringsFromFile(ConfigFile(), Lines) then
    Exit;
  Text := '';
  for I := 0 to GetArrayLength(Lines) - 1 do
    Text := Text + Lines[I] + ' ';
  Needle := '"' + Key + '"';
  P := Pos(Needle, Text);
  if P = 0 then
    Exit;
  Delete(Text, 1, P + Length(Needle) - 1);
  P := Pos(':', Text);
  if P = 0 then
    Exit;
  Delete(Text, 1, P);
  Text := Trim(Text);
  if (Length(Text) > 0) and (Text[1] = '"') then
  begin
    Delete(Text, 1, 1);
    P := Pos('"', Text);
    if P > 0 then
      Text := Copy(Text, 1, P - 1);
    StringChangeEx(Text, '\\', '\', True);
  end
  else
  begin
    P := Pos(',', Text);
    if P = 0 then P := Pos('}', Text);
    if P > 0 then
      Text := Trim(Copy(Text, 1, P - 1));
  end;
  if Text <> '' then
    Result := Text;
end;

function JsonEscape(const S: String): String;
begin
  Result := S;
  StringChangeEx(Result, '\', '\\', True);
  StringChangeEx(Result, '"', '\"', True);
end;

function GetPluginDir(Param: String): String;
begin
  if Assigned(PluginPage) then
    Result := PluginPage.Values[0]
  else
    Result := ReadJsonValue('plugin_dir', '{#DefaultPluginDir}');
end;

procedure InitializeWizard();
var
  Initial: String;
begin
  PluginPage := CreateInputDirPage(wpSelectDir,
    'Plugin Folder',
    'Where should AiTawan Platform look for plugins?',
    'Plugins are extra nodes you can add later (each plugin is a folder with a plugin.json).' + #13#10 +
    'All users on this computer will be able to add plugins to this folder.' + #13#10#13#10 +
    'Choose the folder, then click Next.',
    False, '');
  PluginPage.Add('');
  { Priority: /PLUGINDIR= on the command line > previous installation > default }
  Initial := ExpandConstant('{param:PLUGINDIR|}');
  if Initial = '' then
    Initial := ReadJsonValue('plugin_dir', '{#DefaultPluginDir}');
  PluginPage.Values[0] := Initial;
end;

procedure WriteConfig();
var
  Lines: TArrayOfString;
begin
  ForceDirectories(ExpandConstant('{commonappdata}\AiTawan'));
  SetArrayLength(Lines, 5);
  Lines[0] := '{';
  Lines[1] := '  "plugin_dir": "' + JsonEscape(GetPluginDir('')) + '",';
  Lines[2] := '  "rep_port": ' + ReadJsonValue('rep_port', '5555') + ',';
  Lines[3] := '  "pub_port": ' + ReadJsonValue('pub_port', '5556');
  Lines[4] := '}';
  if not SaveStringsToUTF8File(ConfigFile(), Lines, False) then
    Log('Could not write ' + ConfigFile());
end;

procedure RunSelfTest();
var
  ResultCode: Integer;
begin
  WizardForm.StatusLabel.Caption := 'Checking the installation...';
  if Exec(ExpandConstant('{app}\{#MyAppExeName}'), '--self-test', '', SW_HIDE,
          ewWaitUntilTerminated, ResultCode) then
  begin
    Log('Self-test exit code: ' + IntToStr(ResultCode));
    if ResultCode <> 0 then
      SuppressibleMsgBox(
        'AiTawan Platform was installed, but the installation check reported a problem.' + #13#10#13#10 +
        'The program may still work. If it does not start, please send the file' + #13#10 +
        'selftest-report.txt from %LOCALAPPDATA%\AiTawan\logs to support.',
        mbInformation, MB_OK, IDOK);
  end
  else
    Log('Self-test could not be started: ' + SysErrorMessage(ResultCode));
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    WriteConfig();
    RunSelfTest();
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  PluginDir: String;
begin
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent() then
  begin
    PluginDir := ReadJsonValue('plugin_dir', '{#DefaultPluginDir}');
    if MsgBox('Also delete your plugins and AiTawan Platform settings?' + #13#10#13#10 +
              'Plugin folder: ' + PluginDir + #13#10 +
              'Settings: ' + ExpandConstant('{commonappdata}\AiTawan') + #13#10#13#10 +
              'Choose "No" to keep them (recommended if you will reinstall).',
              mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
    begin
      DelTree(PluginDir, True, True, True);
      DelTree(ExpandConstant('{commonappdata}\AiTawan'), True, True, True);
    end;
  end;
end;
