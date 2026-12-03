# Registers a Windows Task Scheduler job that runs the GridWise daily forecast at 11:30 every day.
# Usage (PowerShell):   .\scripts\schedule_windows.ps1
# Remove it later with: Unregister-ScheduledTask -TaskName "GridWise Daily Forecast" -Confirm:$false
$root   = Split-Path -Parent $PSScriptRoot
$python = (Get-Command python).Source
$action = New-ScheduledTaskAction -Execute $python -Argument "scripts\daily_forecast.py" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Daily -At 11:30am
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable `
            -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName "GridWise Daily Forecast" -Action $action -Trigger $trigger `
    -Settings $settings -Description "Day-ahead electricity demand forecast for Great Britain" -Force
Write-Host "Scheduled. Run now with: Start-ScheduledTask -TaskName 'GridWise Daily Forecast'"
