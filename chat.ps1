# Chat with Qwen4-35B-A3B on this machine through the Qwen Blackwell Engine.
#   .\chat.ps1                      interactive chat (empty line to quit)
#   .\chat.ps1 --prompt "..."       one question
#   .\chat.ps1 --think              let the model reason first
# Engine options go after "--", e.g.  .\chat.ps1 -- --ram-cache-mib 2048
# Model folder: $env:QBE_MODEL, else C:\models\Qwen4-35B-A3B-NVFP4.
$model = if ($env:QBE_MODEL) { $env:QBE_MODEL } else { "C:\models\Qwen4-35B-A3B-NVFP4" }
python "$PSScriptRoot\tools\run\chat.py" "$PSScriptRoot\bin\qbe_run.exe" $model @args
