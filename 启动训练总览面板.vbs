' BeamNG Autopilot - unified training dashboard (read-only), double-click to use.
' Serves scripts\road_perception_studio.py on port 7866 and opens the training
' tab (http://localhost:7866/#training) in the default browser.
'
' The server is started in a hidden console because the browser is the window.
' Unlike the recognition launcher this one first probes port 7866: if a studio
' instance is already up (the same script, almost always) it just re-opens the
' tab instead of starting a second server that would fail to bind.
'
' Everything the page shows comes from data\road_perception_models\*\
' train_history.json - this file only locates the interpreter, starts the
' server, waits for it to answer, and surfaces a failure that would otherwise
' be swallowed by the hidden console.

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

projectRoot = fso.GetParentFolderName(WScript.ScriptFullName)
pythonExe   = projectRoot & "\.venv\Scripts\python.exe"
studioPy    = projectRoot & "\scripts\road_perception_studio.py"
dashboardUrl = "http://localhost:7866/#training"

Const PORT = 7866
Const LOG_NAME = "training_dashboard_7866.log"

If Not fso.FileExists(pythonExe) Then
    MsgBox "Python environment not found:" & vbCrLf & pythonExe, 48, "Training dashboard"
    WScript.Quit 1
End If

If Not fso.FileExists(studioPy) Then
    MsgBox "Studio script not found:" & vbCrLf & studioPy, 48, "Training dashboard"
    WScript.Quit 1
End If

shell.CurrentDirectory = projectRoot

' --- Port probe: ServerXMLHTTP with an explicit timeout, so a hung socket
'     cannot freeze the launcher. Any HTTP answer means "already listening".
Function PortAnswers(url)
    Dim http
    PortAnswers = False
    On Error Resume Next
    Set http = CreateObject("MSXML2.ServerXMLHTTP.6.0")
    If Err.Number <> 0 Then
        Err.Clear
        On Error GoTo 0
        Exit Function
    End If
    http.setTimeouts 800, 800, 800, 1200
    http.open "GET", url, False
    http.send
    If Err.Number = 0 Then
        PortAnswers = True
    Else
        Err.Clear
    End If
    On Error GoTo 0
End Function

If PortAnswers("http://127.0.0.1:" & PORT & "/api/training/runs") Then
    ' Already serving: just reopen the tab (double-click should be idempotent).
    shell.Run """" & dashboardUrl & """", 1, False
    WScript.Quit 0
End If

' Where the hidden console's output goes, so a crash is diagnosable later.
logPath = projectRoot & "\logs\" & LOG_NAME
If Not fso.FolderExists(projectRoot & "\logs") Then
    logPath = fso.GetSpecialFolder(2) & "\" & LOG_NAME
End If

' 0 = hidden console, do not wait: the server must outlive this launcher.
cmd = "cmd /c """"" & pythonExe & """ """ & studioPy _
    & """ --port " & PORT & " > """ & logPath & """ 2>&1"""
rc = shell.Run(cmd, 0, False)

If rc <> 0 Then
    MsgBox "Could not start the training dashboard server." & vbCrLf & vbCrLf _
         & "Run it in a terminal to see why:" & vbCrLf _
         & "  .venv\Scripts\python.exe scripts\road_perception_studio.py --port " & PORT _
         , 48, "Training dashboard"
    WScript.Quit rc
End If

' ~2 s for the interpreter to boot, then poll up to 30 s: importing torch and
' loading the flagship checkpoint can take a few seconds on a cold start.
WScript.Sleep 2000
ready = PortAnswers("http://127.0.0.1:" & PORT & "/api/training/runs")
waited = 2000
Do While (Not ready) And waited < 30000
    WScript.Sleep 500
    waited = waited + 500
    ready = PortAnswers("http://127.0.0.1:" & PORT & "/api/training/runs")
Loop

If ready Then
    shell.Run """" & dashboardUrl & """", 1, False
    WScript.Quit 0
End If

MsgBox "The training dashboard server did not answer on port " & PORT & "." & vbCrLf & vbCrLf _
     & "Its output was written to:" & vbCrLf _
     & "  " & logPath & vbCrLf & vbCrLf _
     & "Run it in a terminal to see the reason:" & vbCrLf _
     & "  .venv\Scripts\python.exe scripts\road_perception_studio.py --port " & PORT _
     , 48, "Training dashboard"
WScript.Quit 1
