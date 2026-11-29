' CQ-RoadNet Cross-Domain Road Marking Studio launcher, double-click to use.
' Starts scripts\road_perception_studio.py and opens http://127.0.0.1:7866.

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

projectRoot = fso.GetParentFolderName(WScript.ScriptFullName)
pythonExe  = projectRoot & "\.venv\Scripts\python.exe"
studioPy   = projectRoot & "\scripts\road_perception_studio.py"

If Not fso.FileExists(pythonExe) Then
    MsgBox "Python environment not found:" & vbCrLf & pythonExe, 48, "CQ-RoadNet Studio"
    WScript.Quit 1
End If

If Not fso.FileExists(studioPy) Then
    MsgBox "Studio script not found:" & vbCrLf & studioPy, 48, "CQ-RoadNet Studio"
    WScript.Quit 1
End If

shell.CurrentDirectory = projectRoot
' 1 = normal console window so user can close it to stop the FastAPI server cleanly.
rc = shell.Run("""" & pythonExe & """ """ & studioPy & """ --open-browser", 1, True)

Const RC_CTRL_C = -1073741510
If rc <> 0 And rc <> RC_CTRL_C Then
    MsgBox "Studio exited with code " & rc & "." & vbCrLf & vbCrLf _
         & "Run in terminal for details:" & vbCrLf _
         & "  .venv\Scripts\python.exe scripts\road_perception_studio.py", 48, "CQ-RoadNet Studio"
    WScript.Quit rc
End If
