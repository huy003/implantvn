; ============================================================================
; DIBIX Studio - Inno Setup 6 Standalone Windows Installer (Path A, DoD #10)
; Publisher: DITHABI | Product: DIBIX Studio (Implant)
; Offline-first, LZMA2 solid compression.
; Install path policy (R-PKG2-1/2/3):
;   - ASCII {localappdata} & {tmp}: {localappdata}\Programs\DIBIXStudio (lowest)
;   - Non-ASCII {localappdata} or {tmp}: per-machine {autopf}\DIBIXStudio
;     (one-time admin prompt; per-user data isolated in ACL-locked C:\DIBIXData)
; ============================================================================

#ifndef AppVersion
  #define AppVersion "0.1.0-beta"
#endif
#ifndef StagingDir
  #define StagingDir "..\..\outputs\installer\staging"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\outputs\installer"
#endif

#define AppName "DIBIX Studio"
#define AppDirName "DIBIXStudio"
#define AppPublisher "DITHABI"
#define AppExeName "DIBIXStudio.exe"

[Setup]
AppId={{D4A9B7E2-5C31-4F8A-9E12-7B6C8D0F1A23}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={code:GetDefaultInstallDir}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
OutputDir={#OutputDir}
OutputBaseFilename=DIBIX-Studio-Setup-{#AppVersion}-win64
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\{#AppExeName}
InfoBeforeFile={#StagingDir}\INSTALL_NOTICE.txt
#ifexist "assets\dibix_studio.ico"
SetupIconFile=assets\dibix_studio.ico
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; R-PKG2-5 / P3-3: Clear stale Python/Slicer modules, presets/catalogs, native DLLs, manuals, and __pycache__ before copying an upgrade.
Type: filesandordirs; Name: "{app}\ivn"
Type: filesandordirs; Name: "{app}\slicer\ImplantVN"
Type: filesandordirs; Name: "{app}\scripts"
Type: filesandordirs; Name: "{app}\config"
Type: filesandordirs; Name: "{app}\native"
Type: filesandordirs; Name: "{app}\docs\manual"

[Files]
; R-PKG2-6/11: Strict exclusions; Slicer/Qt/VTK/ITK/DCMTK/PSF notices stay verbatim in slicer-runtime & licenses\.
Source: "{#StagingDir}\{#AppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StagingDir}\BUILD_MANIFEST.json"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#StagingDir}\INSTALL_NOTICE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StagingDir}\slicer-runtime\*"; DestDir: "{app}\slicer-runtime"; Excludes: "*.local.json,seg_tmp,seg_tmp\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\ivn\*"; DestDir: "{app}\ivn"; Excludes: "*.pyc,__pycache__,*.local.json,*.dcm,*.stl,*.npz,seg_tmp,seg_tmp\*,.venv,.git,cases,outputs"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\slicer\ImplantVN\*"; DestDir: "{app}\slicer\ImplantVN"; Excludes: "*.pyc,__pycache__,*.local.json,*.dcm,*.stl,*.npz,seg_tmp,seg_tmp\*,.venv,.git,cases,outputs"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\config\*"; DestDir: "{app}\config"; Excludes: "*.local.json,catalogs\pdfs\*,catalogs\local\*,catalogs\staging\*,pdfs\*,pdfs,local\*,staging\*,*.dcm,*.stl,*.npz,seg_tmp,seg_tmp\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\scripts\*"; DestDir: "{app}\scripts"; Excludes: "*.pyc,__pycache__,*.local.json,*.dcm,*.stl,*.npz,seg_tmp,seg_tmp\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\native\*"; DestDir: "{app}\native"; Excludes: "*.obj,*.lib,*.exp,*.pdb,*.local.json,seg_tmp,seg_tmp\*"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "{#StagingDir}\docs\manual\*.md"; DestDir: "{app}\docs\manual"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "{#StagingDir}\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "{#StagingDir}\THIRD_PARTY.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StagingDir}\LICENSE*"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
; R-PKG2-13: Default launch mode is clinic; demo is only reachable via the Demo Start Menu shortcut.
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\{#AppExeName}"
Name: "{autoprograms}\{#AppName} (Demo)"; Filename: "{app}\{#AppExeName}"; Parameters: "--mode demo"; WorkingDir: "{app}"; IconFilename: "{app}\{#AppExeName}"
Name: "{autoprograms}\{#AppName} Clinician Manual (VI)"; Filename: "{app}\docs\manual\DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md"; Check: FileExists(ExpandConstant('{app}\docs\manual\DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md'))
Name: "{autoprograms}\{#AppName} Windows Deployment Guide (VI)"; Filename: "{app}\docs\manual\DIBIX_CLINIC_DEPLOYMENT_WINDOWS_VI.md"; Check: FileExists(ExpandConstant('{app}\docs\manual\DIBIX_CLINIC_DEPLOYMENT_WINDOWS_VI.md'))
Name: "{autoprograms}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\slicer-runtime\bin\PythonSlicer.exe"; Parameters: "-X utf8 ""{app}\scripts\workstation_check.py"""; WorkingDir: "{app}"; Description: "Run clinic preflight check (workstation_check.py)"; Flags: postinstall nowait skipifsilent unchecked runhidden runasoriginaluser
Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: postinstall nowait skipifsilent unchecked runasoriginaluser

[UninstallDelete]
; Clean ONLY the application install directory ({app}).
; NEVER touch user clinic data under %LOCALAPPDATA%\DIBIXStudio or C:\DIBIXData.
Type: filesandordirs; Name: "{app}\ivn"
Type: filesandordirs; Name: "{app}\slicer"
Type: filesandordirs; Name: "{app}\scripts"
Type: filesandordirs; Name: "{app}\slicer-runtime"
Type: filesandordirs; Name: "{app}\config"
Type: filesandordirs; Name: "{app}\native"
Type: filesandordirs; Name: "{app}\docs"
Type: filesandordirs; Name: "{app}\licenses"
Type: dirifempty; Name: "{app}"

[Code]
const
  SHARED_DATA_ROOT = 'C:\DIBIXData';
  WIN_INVALID_FILE_ATTRIBUTES = $FFFFFFFF;
  WIN_FILE_ATTRIBUTE_DIRECTORY = $00000010;
  WIN_FILE_ATTRIBUTE_REPARSE_POINT = $00000400;

function WinGetFileAttributes(lpFileName: String): DWORD;
  external 'GetFileAttributesW@kernel32.dll stdcall';

function IsAsciiPath(const Value: String): Boolean;
var
  I, Code: Integer;
  Ch: Char;
begin
  Result := Length(Value) > 0;
  for I := 1 to Length(Value) do
  begin
    Ch := Value[I];
    Code := Ord(Ch);
    if (Code < 32) or (Code > 127) or (Code = 127) then
    begin
      Result := False;
      Exit;
    end;
    if (Ch = '&') or (Ch = '|') or (Ch = '<') or (Ch = '>') or
       (Ch = '^') or (Ch = '%') or (Ch = '!') or (Ch = '"') then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

function PerUserPathsAreAscii(): Boolean;
begin
  Result := IsAsciiPath(ExpandConstant('{localappdata}')) and IsAsciiPath(ExpandConstant('{tmp}'));
end;

function GetDefaultInstallDir(Param: String): String;
begin
  if IsAdminInstallMode or (not PerUserPathsAreAscii()) then
    Result := ExpandConstant('{autopf}\{#AppDirName}')
  else
    Result := ExpandConstant('{localappdata}\Programs\{#AppDirName}');
end;

function InitializeSetup(): Boolean;
begin
  Result := True;
  if not PerUserPathsAreAscii() then
  begin
    if not IsAdminInstallMode then
    begin
      if not WizardSilent() then
      begin
        MsgBox(
          'Your Windows user profile or TEMP path contains non-ASCII characters (for example Vietnamese diacritics).' + #13#10 +
          'For security and 3D Slicer compatibility, DIBIX Studio must be installed per-machine with administrator approval.' + #13#10#13#10 +
          'Please re-run Setup and choose "Install for all users" (or pass /ALLUSERS with administrator rights).',
          mbError,
          MB_OK
        );
      end;
      Result := False;
      Exit;
    end;
    if not IsAsciiPath(ExpandConstant('{autopf}')) then
    begin
      if not WizardSilent() then
      begin
        MsgBox(
          'The per-machine Program Files path contains non-ASCII characters, which are unsupported by 3D Slicer on Windows.',
          mbError,
          MB_OK
        );
      end;
      Result := False;
      Exit;
    end;
  end;
end;

procedure InitializeWizard();
begin
  if not IsAsciiPath(WizardForm.DirEdit.Text) then
  begin
    WizardForm.DirEdit.Text := ExpandConstant('{autopf}\{#AppDirName}');
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    if (not PerUserPathsAreAscii()) and (not IsAdminInstallMode) then
    begin
      if not WizardSilent() then
      begin
        MsgBox(
          'Per-machine installation with administrator approval is required when the user profile or TEMP path contains non-ASCII characters.',
          mbError,
          MB_OK
        );
      end;
      Result := False;
      Exit;
    end;
    if not IsAsciiPath(WizardDirValue) then
    begin
      if not WizardSilent() then
      begin
        MsgBox(
          'The selected installation folder contains unsupported or non-ASCII characters.' + #13#10#13#10 +
          'Please choose an ASCII-only folder (for example the default folder inside Program Files).',
          mbError,
          MB_OK
        );
      end;
      Result := False;
    end;
  end;
end;

function EnsureHardenedSharedDataRoot(): Boolean;
var
  Attrs: DWORD;
  ResultCode: Integer;
  IcaclsExe: String;
  IcaclsParams: String;
begin
  Result := False;
  Attrs := WinGetFileAttributes(SHARED_DATA_ROOT);
  if Attrs = WIN_INVALID_FILE_ATTRIBUTES then
  begin
    if not CreateDir(SHARED_DATA_ROOT) then
      Exit;
    Attrs := WinGetFileAttributes(SHARED_DATA_ROOT);
  end;
  if (Attrs = WIN_INVALID_FILE_ATTRIBUTES) or
     ((Attrs and WIN_FILE_ATTRIBUTE_DIRECTORY) = 0) or
     ((Attrs and WIN_FILE_ATTRIBUTE_REPARSE_POINT) <> 0) then
    Exit;

  { Protected DACL: SYSTEM/Admins full (OI)(CI)F; Builtin Users RX+AD on this folder only (no inheritance, no Authenticated Users Modify). }
  IcaclsExe := ExpandConstant('{sys}\icacls.exe');
  IcaclsParams := '"' + SHARED_DATA_ROOT + '" /inheritance:r /grant:r ' +
    '"*S-1-5-18":(OI)(CI)F "*S-1-5-32-544":(OI)(CI)F "*S-1-5-32-545":(RX,AD)';
  if not Exec(IcaclsExe, IcaclsParams, ExpandConstant('{sys}'), SW_HIDE, ewWaitUntilTerminated, ResultCode) then
    Exit;
  Result := (ResultCode = 0);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Attrs: DWORD;
begin
  Result := '';
  if IsAdminInstallMode then
  begin
    if not EnsureHardenedSharedDataRoot() then
    begin
      Attrs := WinGetFileAttributes(SHARED_DATA_ROOT);
      if ((Attrs <> WIN_INVALID_FILE_ATTRIBUTES) and ((Attrs and WIN_FILE_ATTRIBUTE_REPARSE_POINT) <> 0)) or
         (not PerUserPathsAreAscii()) then
        Result := 'Failed to create or harden C:\DIBIXData (reparse point or ACL failure).'
      else
        Log('WARNING: Could not pre-create hardened C:\DIBIXData during per-machine install.');
    end;
  end;
end;
