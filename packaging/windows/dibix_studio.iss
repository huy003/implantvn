; ============================================================================
; DIBIX Studio - Inno Setup 6 Standalone Windows Installer (Path A, DoD #10)
; Publisher: DITHABI | Product: DIBIX Studio (Implant)
; Offline-first, per-user (PrivilegesRequired=lowest), LZMA2 solid compression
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
#define AppPublisher "DITHABI"
#define AppExeName "DIBIXStudio.exe"

[Setup]
AppId={{D4A9B7E2-5C31-4F8A-9E12-7B6C8D0F1A23}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={localappdata}\Programs\DIBIX Studio
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
OutputDir={#OutputDir}
OutputBaseFilename=DIBIX-Studio-Setup-{#AppVersion}-win64
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\{#AppExeName}
InfoBeforeFile={#StagingDir}\THIRD_PARTY.md
#ifexist "assets\dibix_studio.ico"
SetupIconFile=assets\dibix_studio.ico
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#StagingDir}\{#AppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StagingDir}\BUILD_MANIFEST.json"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#StagingDir}\slicer-runtime\*"; DestDir: "{app}\slicer-runtime"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\ivn\*"; DestDir: "{app}\ivn"; Excludes: "*.pyc,__pycache__,*.local.json"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\slicer\ImplantVN\*"; DestDir: "{app}\slicer\ImplantVN"; Excludes: "*.pyc,__pycache__,*.local.json"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\config\*"; DestDir: "{app}\config"; Excludes: "*.local.json,pdfs\*,pdfs,local\*,staging\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\scripts\*"; DestDir: "{app}\scripts"; Excludes: "*.pyc,__pycache__"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\THIRD_PARTY.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StagingDir}\LICENSE*"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\{#AppExeName}"
Name: "{autoprograms}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\slicer-runtime\bin\PythonSlicer.exe"; Parameters: "-X utf8 ""{app}\scripts\workstation_check.py"""; WorkingDir: "{app}"; Description: "Run clinic preflight check (workstation_check.py)"; Flags: postinstall nowait skipifsilent unchecked runhidden
Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: postinstall nowait skipifsilent unchecked

[UninstallDelete]
; Clean ONLY the application install directory ({app}).
; NEVER touch user clinic data under %LOCALAPPDATA%\DIBIX Studio\cases, config, reports, logs, or seg.
Type: filesandordirs; Name: "{app}\ivn"
Type: filesandordirs; Name: "{app}\slicer"
Type: filesandordirs; Name: "{app}\scripts"
Type: filesandordirs; Name: "{app}\slicer-runtime"
Type: filesandordirs; Name: "{app}\config"
Type: dirifempty; Name: "{app}"

[Code]
const
  FallbackAsciiInstallDir = 'C:\DIBIXStudio';

function IsAsciiPath(const Value: String): Boolean;
var
  I, Code: Integer;
begin
  Result := Length(Value) > 0;
  for I := 1 to Length(Value) do
  begin
    Code := Ord(Value[I]);
    if (Code < 32) or (Code > 126) then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

procedure InitializeWizard();
begin
  if not IsAsciiPath(WizardForm.DirEdit.Text) then
  begin
    WizardForm.DirEdit.Text := FallbackAsciiInstallDir;
    if not WizardSilent() then
    begin
      MsgBox(
        'Your Windows user profile path contains non-ASCII characters (for example Vietnamese diacritics).' + #13#10 +
        'The bundled 3D Slicer runtime on Windows requires an ASCII-only install directory.' + #13#10#13#10 +
        'The default install folder has been switched to: ' + FallbackAsciiInstallDir,
        mbInformation,
        MB_OK
      );
    end;
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    if not IsAsciiPath(WizardDirValue) then
    begin
      if not WizardSilent() then
      begin
        MsgBox(
          'The selected installation folder contains non-ASCII characters, which are unsupported by 3D Slicer on Windows.' + #13#10#13#10 +
          'Please choose an ASCII-only folder such as ' + FallbackAsciiInstallDir + '.',
          mbError,
          MB_OK
        );
      end;
      WizardForm.DirEdit.Text := FallbackAsciiInstallDir;
      Result := False;
    end;
  end;
end;
