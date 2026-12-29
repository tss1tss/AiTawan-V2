; AiTawan Trainer - Windows installer (Inno Setup 6.5 or newer)
;
; Built by build_trainer.py (this folder; reads the source from ..\..\AiTawan_Trainer), which first generates:
;   build\runtime-pack.iss.inc   (runtime id, pack file name, SHA256, unpacked size)
;   build\model-packs.iss.inc    (MP1 = required model pack, MP2... = optional)
;   build\app.iss.inc            (version, AppHasGui)
;
; Setup.exe itself stays small: the Python/PyTorch runtime and the model packs are EXTERNAL .7z files in
; the "packs" folder next to Setup.exe (installation media). Setup verifies their SHA256 (Hash:) and
; extracts them (extractarchive). After installation aitawan_setup verifies every runtime file again
; against runtime-manifest.json and runs the Doctor. See docs/distribution.md.

#if VER < EncodeVer(6,5,0)
  #error Inno Setup 6.5.0 or newer is required (external .7z extraction + SHA-256 Hash parameter)
#endif

#define BuildDir "build"
#include BuildDir + "\app.iss.inc"
#include BuildDir + "\runtime-pack.iss.inc"
#include BuildDir + "\model-packs.iss.inc"

#define MyAppName "AiTawan Trainer"
#define MyAppPublisher "AiTawan Solution"
#define MyAppMutex "AiTawan-Trainer-Running"
#define ModelsDir "{commonappdata}\AiTawan\models"
#define ReportDir "{commonappdata}\AiTawan\trainer"

[Setup]
AppId={{375F2146-74AD-4D71-9005-04C921EE1287}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
VersionInfoVersion={#MyAppFileVersion}
AppPublisher={#MyAppPublisher}
AppCopyright=(c) AiTawan Solution
VersionInfoCompany={#MyAppPublisher}
VersionInfoProductName={#MyAppName}
DefaultDirName={autopf}\AiTawan Trainer
DefaultGroupName=AiTawan Trainer
DisableProgramGroupPage=yes
; Start-menu group always gets the current name (old "AiTawan Trainer" shortcuts are removed in [InstallDelete])
UsePreviousGroup=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
PrivilegesRequired=admin
AppMutex={#MyAppMutex}
ArchiveExtraction=enhanced/nopassword
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
SetupIconFile=assets\app.ico
UninstallDisplayIcon={app}\assets\app.ico
OutputDir=Output
OutputBaseFilename=AiTawan-Trainer-Setup-{#MyAppVersion}
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Types]
Name: "full"; Description: "Full (all model packs found on the media)"
Name: "compact"; Description: "Standard (required model pack only)"
Name: "custom"; Description: "Custom"; Flags: iscustom

[Components]
Name: "main"; Description: "AiTawan Trainer + Python/PyTorch runtime (CUDA {#RuntimeCuda})"; Types: full compact custom; Flags: fixed
Name: "mp1"; Description: "{#MP1_Title}  (required)"; Types: full compact custom; Flags: fixed
#ifdef MP2_Id
Name: "mp2"; Description: "{#MP2_Title}  (optional, needs packs\{#MP2_File})"; Types: full
#endif

[InstallDelete]
; shortcuts of versions named "AiTawan Trainer" (before the rename)
Type: filesandordirs; Name: "{autoprograms}\AiTawan Trainer"
Type: files; Name: "{autodesktop}\AiTawan Trainer.lnk"
; old program files are replaced completely (the runtime is handled in PrepareToInstall)
Type: filesandordirs; Name: "{app}\app"

[Dirs]
Name: "{#ModelsDir}"
Name: "{#ReportDir}"

[Files]
Source: "{#BuildDir}\app\*"; DestDir: "{app}\app"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "bin\*.cmd"; DestDir: "{app}\bin"; Flags: ignoreversion
Source: "assets\app.ico"; DestDir: "{app}\assets"; Flags: ignoreversion
Source: "QUICKSTART_TH.txt"; DestDir: "{app}"; Flags: ignoreversion isreadme

; ---- external packs (from the media, verified by SHA256, extracted) ----
Source: "{code:PacksDir}\{#RuntimePackFile}"; DestDir: "{app}\runtime"; \
  Flags: external extractarchive recursesubdirs createallsubdirs ignoreversion; \
  Hash: "{#RuntimePackSha256}"; ExternalSize: {#RuntimeUnpackedSize}; Check: NeedRuntime
Source: "{code:PacksDir}\{#MP1_File}"; DestDir: "{#ModelsDir}"; Components: mp1; \
  Flags: external extractarchive recursesubdirs createallsubdirs ignoreversion uninsneveruninstall; \
  Hash: "{#MP1_Sha256}"; ExternalSize: {#MP1_Size}; Check: NeedModelPack('{#MP1_Id}')
#ifdef MP2_Id
Source: "{code:PacksDir}\{#MP2_File}"; DestDir: "{#ModelsDir}"; Components: mp2; \
  Flags: external extractarchive recursesubdirs createallsubdirs ignoreversion uninsneveruninstall; \
  Hash: "{#MP2_Sha256}"; ExternalSize: {#MP2_Size}; Check: NeedModelPack('{#MP2_Id}')
#endif

[UninstallDelete]
; extracted runtime files are not in the uninstall log
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app"

[Icons]
#ifdef AppHasGui
Name: "{group}\AiTawan Trainer"; Filename: "{app}\runtime\pythonw.exe"; \
  Parameters: "-X pycache_prefix=""{localappdata}\AiTawan\trainer\pycache"" -m aitawan_trainer.gui"; \
  WorkingDir: "{userdocs}"; IconFilename: "{app}\assets\app.ico"
Name: "{autodesktop}\AiTawan Trainer"; Filename: "{app}\runtime\pythonw.exe"; \
  Parameters: "-X pycache_prefix=""{localappdata}\AiTawan\trainer\pycache"" -m aitawan_trainer.gui"; \
  WorkingDir: "{userdocs}"; IconFilename: "{app}\assets\app.ico"; Tasks: desktopicon
#endif
Name: "{group}\AiTawan Trainer Command Prompt"; Filename: "{cmd}"; Parameters: "/k ""{app}\bin\aitawan-env.cmd"""; \
  WorkingDir: "{userdocs}"; IconFilename: "{app}\assets\app.ico"
Name: "{group}\AiTawan Trainer Doctor"; Filename: "{app}\bin\aitawan-doctor.cmd"; IconFilename: "{app}\assets\app.ico"
Name: "{group}\Installation report"; Filename: "{#ReportDir}\install-report.txt"
Name: "{group}\Uninstall AiTawan Trainer"; Filename: "{uninstallexe}"

#ifdef AppHasGui
[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked
#endif

[Run]
Filename: "{code:PacksDir}\vc_redist.x64.exe"; Parameters: "/install /quiet /norestart"; \
  StatusMsg: "Installing Microsoft Visual C++ Runtime..."; Check: VCRedistNeeded; Flags: waituntilterminated
Filename: "{win}\notepad.exe"; Parameters: """{#ReportDir}\install-report.txt"""; \
  Description: "Show the installation check report"; Flags: postinstall skipifsilent nowait unchecked

[Code]
var
  PostInstallCode: Integer;

function PacksDir(Param: String): String;
begin
  { /PACKSDIR=<folder> lets IT install from a network share or another drive }
  Result := ExpandConstant('{param:PACKSDIR}');
  if Result = '' then
    Result := ExpandConstant('{src}\packs');
end;

function PackExists(const FileName: String): Boolean;
begin
  Result := FileExists(PacksDir('') + '\' + FileName);
end;

function InstalledRuntimeId(): String;
var
  S: AnsiString;
begin
  Result := '';
  if LoadStringFromFile(ExpandConstant('{app}\runtime\runtime-id.txt'), S) then
    Result := Trim(String(S));
end;

function NeedRuntime(): Boolean;
begin
  { same runtime already installed (app-only update) -> keep it, no 3 GB extraction }
  Result := (InstalledRuntimeId() <> '{#RuntimeId}') or
            (not FileExists(ExpandConstant('{app}\runtime\runtime-manifest.json'))) or
            (not FileExists(ExpandConstant('{app}\runtime\python.exe')));
end;

function NeedModelPack(const PackId: String): Boolean;
begin
  Result := not FileExists(ExpandConstant('{#ModelsDir}\catalog.d\') + PackId + '.json');
end;

function VCRedistNeeded(): Boolean;
var
  Installed: Cardinal;
begin
  Result := not (RegQueryDWordValue(HKLM64, 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64',
                                    'Installed', Installed) and (Installed = 1));
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Missing: String;
begin
  Missing := '';
  if NeedRuntime() and not PackExists('{#RuntimePackFile}') then
    Missing := Missing + #13#10 + '    packs\{#RuntimePackFile}';
  if NeedModelPack('{#MP1_Id}') and not PackExists('{#MP1_File}') then
    Missing := Missing + #13#10 + '    packs\{#MP1_File}';
#ifdef MP2_Id
  if WizardIsComponentSelected('mp2') and NeedModelPack('{#MP2_Id}') and not PackExists('{#MP2_File}') then
    Missing := Missing + #13#10 + '    packs\{#MP2_File}';
#endif
  if VCRedistNeeded() and not PackExists('vc_redist.x64.exe') then
    Missing := Missing + #13#10 + '    packs\vc_redist.x64.exe';

  if Missing <> '' then
  begin
    Result := 'These files are missing from the installation media (' + PacksDir('') + '):' + Missing +
              #13#10#13#10 + 'Copy the complete AiTawan Trainer folder, including "packs", and run Setup again.';
    exit;
  end;

  { a different runtime version is replaced completely (no stale files mixed in) }
  if NeedRuntime() and DirExists(ExpandConstant('{app}\runtime')) then
    DelTree(ExpandConstant('{app}\runtime'), True, True, True);
  Result := '';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Params: String;
begin
  if CurStep = ssPostInstall then
  begin
    WizardForm.StatusLabel.Caption := 'Verifying the runtime and checking this PC (can take a few minutes)...';
    Params := '-X pycache_prefix="' + ExpandConstant('{tmp}\pycache') + '" -m aitawan_setup post-install' +
              ' --report-dir "' + ExpandConstant('{#ReportDir}') + '"' +
              ' --models "' + ExpandConstant('{#ModelsDir}') + '"';
    if not Exec(ExpandConstant('{app}\runtime\python.exe'), Params, ExpandConstant('{app}'),
                SW_HIDE, ewWaitUntilTerminated, PostInstallCode) then
      PostInstallCode := -1;
    Log('aitawan_setup post-install exit code: ' + IntToStr(PostInstallCode));
  end;

  if CurStep = ssDone then
  begin
    case PostInstallCode of
      0: ;
      1: SuppressibleMsgBox('AiTawan Trainer is installed, but this PC is not ready to train yet ' +
           '(for example the NVIDIA driver is too old or no NVIDIA GPU was found).' + #13#10#13#10 +
           'Details and what to do: ' + ExpandConstant('{#ReportDir}\install-report.txt') + #13#10 +
           'Run "AiTawan Trainer Doctor" from the Start menu after fixing it.', mbInformation, MB_OK, IDOK);
      2: SuppressibleMsgBox('The runtime files failed verification (damaged media or disk).' + #13#10 +
           'Please run Setup again. Details: ' + ExpandConstant('{#ReportDir}\install-report.txt'),
           mbError, MB_OK, IDOK);
    else
      SuppressibleMsgBox('The installation check could not be run (exit code ' + IntToStr(PostInstallCode) + ').' +
           #13#10 + 'Run "AiTawan Trainer Doctor" from the Start menu.', mbError, MB_OK, IDOK);
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and DirExists(ExpandConstant('{#ModelsDir}')) then
  begin
    { default = keep: the models are large and are needed again after a re-install }
    if SuppressibleMsgBox('Also remove the offline AI models from' + #13#10 + ExpandConstant('{#ModelsDir}') + ' ?' +
         #13#10#13#10 + 'Choose "No" if AiTawan Trainer will be installed again. Your projects are never removed.',
         mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
      DelTree(ExpandConstant('{#ModelsDir}'), True, True, True);
  end;
end;
