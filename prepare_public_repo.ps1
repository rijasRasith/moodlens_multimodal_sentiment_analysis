#!/usr/bin/env pwsh
# PowerShell script to prepare repository for public sharing
# This script removes sensitive files from git tracking while preserving them locally

Write-Host "🚀 Preparing Multimodal Sentiment Analysis for Public Repository" -ForegroundColor Green
Write-Host "=============================================================="

# Function to safely remove files from git tracking
function Remove-FromGitTracking {
    param([string]$Pattern)
    
    Write-Host "🔒 Removing from git tracking: $Pattern" -ForegroundColor Yellow
    
    # Check if files exist matching the pattern
    $files = git ls-files $Pattern 2>$null
    if ($files) {
        # Remove from git tracking but keep local files
        git rm --cached $Pattern 2>$null
        Write-Host "   ✅ Removed: $files" -ForegroundColor Green
    } else {
        Write-Host "   ℹ️  No tracked files found for: $Pattern" -ForegroundColor Cyan
    }
}

Write-Host "`n📋 Step 1: Remove proprietary files from git tracking..." -ForegroundColor Cyan

# Enhanced Models & Architecture (Core IP)
Remove-FromGitTracking "src/models/enhanced_multimodal_model.py"
Remove-FromGitTracking "src/models/enhanced_image_model.py"

# Advanced Training Infrastructure  
Remove-FromGitTracking "train_celeba_colab.py"
Remove-FromGitTracking "colab_setup.py"
Remove-FromGitTracking "mount_drive_helper.py"

# Proprietary Dataset Handlers
Remove-FromGitTracking "src/dataset_generators/enhanced_multimodal_dataset.py"
Remove-FromGitTracking "src/dataset_generators/large_scale_dataset.py"

# Advanced Evaluation & Analytics
Remove-FromGitTracking "src/evaluation/comprehensive_evaluation.py"
Remove-FromGitTracking "src/utils/logging_utils.py"

# Face Detection & Preprocessing
Remove-FromGitTracking "src/preprocessing/*"

# Training Data & Results
Remove-FromGitTracking "data/celeba/*"
Remove-FromGitTracking "logs.txt"

# UI Implementations
Remove-FromGitTracking "frontend/*"
Remove-FromGitTracking "hf_space_files/*"

# Advanced Documentation
Remove-FromGitTracking "RESEARCH_PAPER_*"
Remove-FromGitTracking "FRONTEND_IMPLEMENTATION_SUMMARY.md"

# Python cache files
Remove-FromGitTracking "src/**/__pycache__/*"
Remove-FromGitTracking "**/__pycache__/*"

Write-Host "`n📋 Step 2: Clean up cache and temporary files..." -ForegroundColor Cyan

# Remove pycache directories (they'll be recreated as needed)
if (Test-Path "src") {
    Get-ChildItem -Path "src" -Recurse -Name "__pycache__" -Directory | ForEach-Object {
        $path = Join-Path "src" $_
        Write-Host "🧹 Removing cache: $path" -ForegroundColor Yellow
        Remove-Item -Recurse -Force $path -ErrorAction SilentlyContinue
    }
}

Write-Host "`n📋 Step 3: Verify public repository contents..." -ForegroundColor Cyan

Write-Host "`n✅ Files that WILL BE PUBLIC:" -ForegroundColor Green
$publicFiles = @(
    "README.md",
    "LICENSE", 
    "requirements.txt",
    "CELEBA_README.md",
    "PUBLIC_REPOSITORY_STRATEGY.md",
    "CLEANUP_SUMMARY.md",
    "RESULTS_INTERPRETATION_GUIDE.md",
    "main.py",
    "predict.py",
    "src/models/text_model.py",
    "src/models/image_model.py", 
    "src/models/multimodal_model.py",
    "src/dataset_generators/text_dataset.py",
    "src/dataset_generators/image_dataset.py",
    "src/dataset_generators/multimodal_dataset.py",
    "src/utils/device_utils.py",
    "src/utils/utils.py"
)

foreach ($file in $publicFiles) {
    if (Test-Path $file) {
        Write-Host "   ✅ $file" -ForegroundColor Green
    } else {
        Write-Host "   ⚠️  MISSING: $file" -ForegroundColor Red
    }
}

Write-Host "`n🔒 Files that WILL BE PRIVATE (excluded by .gitignore):" -ForegroundColor Red
$privateFiles = @(
    "src/models/enhanced_multimodal_model.py",
    "src/models/enhanced_image_model.py",
    "train_celeba_colab.py",
    "src/dataset_generators/enhanced_multimodal_dataset.py",
    "src/evaluation/comprehensive_evaluation.py",
    "frontend/",
    "hf_space_files/",
    "data/celeba/"
)

foreach ($file in $privateFiles) {
    if (Test-Path $file) {
        Write-Host "   🔒 $file (protected)" -ForegroundColor Red
    } else {
        Write-Host "   ℹ️  $file (not found)" -ForegroundColor Yellow
    }
}

Write-Host "`n📋 Step 4: Prepare for commit..." -ForegroundColor Cyan

# Stage the updated .gitignore
git add .gitignore

Write-Host "`n✅ PREPARATION COMPLETE!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host "🎯 Your repository is now ready for public sharing" -ForegroundColor Cyan
Write-Host "🔒 Sensitive files have been removed from git tracking" -ForegroundColor Cyan
Write-Host "📁 Files remain on your local system for continued development" -ForegroundColor Cyan
Write-Host ""
Write-Host "📋 Next Steps:" -ForegroundColor Yellow
Write-Host "   1. Review the changes: git status" 
Write-Host "   2. Commit the changes: git commit -m 'Prepare for public repository - Phase 1 Run 1'"
Write-Host "   3. Create public repository on GitHub"
Write-Host "   4. Push to public repository: git remote add public YOUR_REPO_URL; git push public master"
Write-Host ""
Write-Host "🎭 Ready to showcase Phase 1 Run 1 achievements publicly!" -ForegroundColor Green
