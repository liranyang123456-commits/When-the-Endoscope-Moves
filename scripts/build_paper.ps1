$ErrorActionPreference='Continue'
Set-Location o:\egoMotionBased_Motion_Capture\paper
$o=@('00_front','03_method','04_setup','05a_results','05b_recognition','05c_fusion_audit','06_discussion_appendix') | % { Get-Content -Raw -Encoding utf8 "new/$_.tex" }
[IO.File]::WriteAllText("$PWD\main.tex",($o -join "`n"),(New-Object Text.UTF8Encoding $false))
$env:PATH="C:\CTEX\MiKTeX\miktex\bin\x64;$env:PATH"
pdflatex -interaction=nonstopmode main *>$null; bibtex main *>$null; pdflatex -interaction=nonstopmode main *>$null; pdflatex -interaction=nonstopmode main *>$null
pdflatex -interaction=nonstopmode main 2>$null | Select-String 'Output written'
Select-String main.log -Pattern 'undefined|Float too large|Label\(s\) may have changed' | select -First 5
Copy-Item main.pdf main_InformationFusion.pdf -Force
python -I ..\scripts\verify_manuscript_claims.py
