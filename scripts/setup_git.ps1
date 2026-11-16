# Run from the repo root in PowerShell:  .\scripts\setup_git.ps1
# Prerequisite: Git installed, and `git config --global user.name/user.email` set.
if (-not (Test-Path .git)) { git init; git branch -M main }
git add .
git status
$ans = Read-Host "Check above: no .env or venv listed? Commit now? (y/n)"
if ($ans -eq "y") { git commit -m "Initial project structure" }
Write-Host "Next: create an EMPTY repo on github.com, then run:"
Write-Host "  git remote add origin https://github.com/<username>/evidence-grounded-rag.git"
Write-Host "  git push -u origin main"
