# PowerShell script to prepare repository for public sharing

Write-Host "Preparing Multimodal Sentiment Analysis for Public Repository" -ForegroundColor Green
Write-Host "============================================================="

Write-Host "`nStep 1: Remove proprietary files from git tracking..." -ForegroundColor Cyan

# Remove enhanced models
$filesToRemove = @(
    "src/models/enhanced_multimodal_model.py",
    "src/models/enhanced_image_model.py",
    "train_celeba_colab.py",
    "colab_setup.py", 
    "mount_drive_helper.py",
    "src/dataset_generators/enhanced_multimodal_dataset.py",
    "src/dataset_generators/large_scale_dataset.py",
    "src/evaluation/comprehensive_evaluation.py",
    "src/utils/logging_utils.py",
    "logs.txt",
    "RESEARCH_PAPER_PHASE1_RUN1_COMPREHENSIVE.md",
    "FRONTEND_IMPLEMENTATION_SUMMARY.md"
)

foreach ($file in $filesToRemove) {
    if (git ls-files $file) {
        Write-Host "Removing from git tracking: $file" -ForegroundColor Yellow
        git rm --cached $file 2>$null
    }
}

# Remove directories
$dirsToRemove = @("src/preprocessing", "data/celeba", "frontend", "hf_space_files")
foreach ($dir in $dirsToRemove) {
    if (git ls-files "$dir/*") {
        Write-Host "Removing directory from git tracking: $dir" -ForegroundColor Yellow
        git rm --cached -r $dir 2>$null
    }
}

Write-Host "`nStep 2: Stage .gitignore..." -ForegroundColor Cyan
git add .gitignore

Write-Host "`nStep 3: Verify what will be public..." -ForegroundColor Cyan
$publicFiles = @(
    "README.md",
    "LICENSE",
    "requirements.txt", 
    "main.py",
    "predict.py",
    "src/models/text_model.py",
    "src/models/image_model.py",
    "src/models/multimodal_model.py"
)

Write-Host "`nFiles that WILL BE PUBLIC:" -ForegroundColor Green
foreach ($file in $publicFiles) {
    if (Test-Path $file) {
        Write-Host "  ✅ $file" -ForegroundColor Green
    } else {
        Write-Host "  ❌ MISSING: $file" -ForegroundColor Red
    }
}

Write-Host "`nPREPARATION COMPLETE!" -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "1. Review changes: git status"
Write-Host "2. Commit: git commit -m 'Prepare for public repository'"
Write-Host "3. Create public repo on GitHub and push"
