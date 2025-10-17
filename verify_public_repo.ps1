#!/usr/bin/env pwsh
# Verification script to check what will be included in the public repository

Write-Host "🔍 MULTIMODAL SENTIMENT ANALYSIS - Public Repository Verification" -ForegroundColor Green
Write-Host "=================================================================="

Write-Host "`n📊 Analyzing repository contents..." -ForegroundColor Cyan

# Check git status
Write-Host "`n📋 Git Status:" -ForegroundColor Yellow
git status --short

Write-Host "`n📁 Files that will be PUBLIC (tracked by git):" -ForegroundColor Green
Write-Host "================================================"

$trackedFiles = git ls-files | Where-Object { $_ -ne "" }
$publicCount = 0

foreach ($file in $trackedFiles) {
    # Skip if file doesn't exist (might have been removed)
    if (Test-Path $file) {
        $publicCount++
        
        # Categorize files by type
        if ($file -match "\.md$|LICENSE|README") {
            Write-Host "   📄 $file" -ForegroundColor Green
        }
        elseif ($file -match "requirements.*\.txt$") {
            Write-Host "   📦 $file" -ForegroundColor Blue  
        }
        elseif ($file -match "main\.py|predict\.py") {
            Write-Host "   🚀 $file" -ForegroundColor Cyan
        }
        elseif ($file -match "src/models/(text_model|image_model|multimodal_model)\.py$") {
            Write-Host "   🧠 $file" -ForegroundColor Magenta
        }
        elseif ($file -match "src/dataset_generators/(text_dataset|image_dataset|multimodal_dataset)\.py$") {
            Write-Host "   📊 $file" -ForegroundColor Yellow
        }
        elseif ($file -match "src/utils/(device_utils|utils)\.py$") {
            Write-Host "   🔧 $file" -ForegroundColor White
        }
        else {
            Write-Host "   ⚠️  $file" -ForegroundColor Red
        }
    }
}

Write-Host "`n🔒 Files that will be PRIVATE (ignored by git):" -ForegroundColor Red
Write-Host "================================================"

$ignoredFiles = git ls-files --ignored --exclude-standard | Where-Object { $_ -ne "" }
$privateCount = 0

foreach ($file in $ignoredFiles) {
    if (Test-Path $file) {
        $privateCount++
        
        if ($file -match "enhanced_.*\.py$") {
            Write-Host "   🔒 $file (Enhanced/Proprietary)" -ForegroundColor Red
        }
        elseif ($file -match "train_celeba|colab_setup|mount_drive") {
            Write-Host "   🔒 $file (Training Infrastructure)" -ForegroundColor Red  
        }
        elseif ($file -match "frontend/|hf_space_files/") {
            Write-Host "   🔒 $file (UI Implementation)" -ForegroundColor Red
        }
        elseif ($file -match "data/|\.pth|\.pkl|logs") {
            Write-Host "   🔒 $file (Training Data/Results)" -ForegroundColor Red
        }
        else {
            Write-Host "   🔒 $file" -ForegroundColor DarkRed
        }
    }
}

Write-Host "`n📊 SUMMARY:" -ForegroundColor Yellow
Write-Host "============"
Write-Host "✅ Public files: $publicCount" -ForegroundColor Green
Write-Host "🔒 Private files: $privateCount" -ForegroundColor Red
Write-Host "📁 Total analyzed: $($publicCount + $privateCount)" -ForegroundColor Cyan

Write-Host "`n🎯 EXPECTED PUBLIC STRUCTURE:" -ForegroundColor Yellow
Write-Host "=============================="

$expectedStructure = @"
📦 multimodal-sentiment-analysis/
├── 📄 README.md                     # Phase 1 Run 1 showcase
├── 📄 requirements.txt              # Dependencies  
├── 📄 LICENSE                       # MIT license
├── 📄 CELEBA_README.md              # Dataset information
├── 📄 PUBLIC_REPOSITORY_STRATEGY.md # This strategy document
├── 📄 CLEANUP_SUMMARY.md            # Project structure  
├── 📄 RESULTS_INTERPRETATION_GUIDE.md
│
├── 🚀 main.py                       # Demo web interface
├── 🔮 predict.py                    # Inference script
│
└── 📁 src/
    ├── 📁 models/
    │   ├── text_model.py            # Basic DistilBERT encoder
    │   ├── image_model.py           # Basic MobileNet encoder  
    │   └── multimodal_model.py      # Simple fusion model
    │
    ├── 📁 dataset_generators/
    │   ├── text_dataset.py          # Basic text processing
    │   ├── image_dataset.py         # Basic image processing
    │   └── multimodal_dataset.py    # Basic multimodal data
    │
    └── 📁 utils/
        ├── device_utils.py          # GPU/CPU management
        └── utils.py                 # General utilities
"@

Write-Host $expectedStructure -ForegroundColor Cyan

Write-Host "`n✅ VERIFICATION COMPLETE!" -ForegroundColor Green

# Check for potential issues
Write-Host "`n🔍 POTENTIAL ISSUES:" -ForegroundColor Yellow
$issues = @()

# Check if sensitive files are still tracked
$sensitiveFiles = @(
    "src/models/enhanced_multimodal_model.py",
    "src/models/enhanced_image_model.py", 
    "train_celeba_colab.py"
)

foreach ($file in $sensitiveFiles) {
    if ($file -in $trackedFiles) {
        $issues += "🚨 SENSITIVE FILE STILL PUBLIC: $file"
    }
}

# Check if required public files exist
$requiredFiles = @(
    "README.md",
    "LICENSE",
    "requirements.txt",
    "main.py",
    "predict.py"
)

foreach ($file in $requiredFiles) {
    if (-not (Test-Path $file)) {
        $issues += "⚠️  MISSING REQUIRED FILE: $file"
    }
}

if ($issues.Count -eq 0) {
    Write-Host "✅ No issues found - Repository ready for public sharing!" -ForegroundColor Green
} else {
    Write-Host "Issues found:" -ForegroundColor Red
    foreach ($issue in $issues) {
        Write-Host "   $issue" -ForegroundColor Red
    }
}

Write-Host "`n🎭 Public Repository Status: READY FOR PHASE 1 RUN 1 SHOWCASE" -ForegroundColor Green
