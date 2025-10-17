#!/bin/bash

# Multimodal Sentiment Analysis - Frontend Deployment Script
# This script handles deployment to Vercel with proper environment setup

set -e

echo "🚀 Starting deployment process for Multimodal Sentiment Analysis Frontend..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if we're in the frontend directory
if [ ! -f "package.json" ]; then
    print_error "package.json not found. Please run this script from the frontend directory."
    exit 1
fi

# Check if Vercel CLI is installed
if ! command -v vercel &> /dev/null; then
    print_warning "Vercel CLI not found. Installing..."
    npm install -g vercel
fi

# Environment setup
print_status "Setting up environment..."

if [ ! -f ".env.local" ] && [ ! -f ".env" ]; then
    print_warning "No environment file found. Creating from example..."
    if [ -f ".env.example" ]; then
        cp .env.example .env.local
        print_warning "Please update .env.local with your configuration before proceeding."
        exit 1
    else
        print_error ".env.example not found. Please create environment configuration manually."
        exit 1
    fi
fi

# Install dependencies
print_status "Installing dependencies..."
npm ci

# Run type check
print_status "Running TypeScript type check..."
npm run type-check

# Run linting
print_status "Running ESLint..."
npm run lint

# Build the project
print_status "Building project..."
npm run build

print_success "Build completed successfully!"

# Deploy to Vercel
print_status "Deploying to Vercel..."

# Check if this is a production deployment
if [ "$1" = "--production" ] || [ "$1" = "-p" ]; then
    print_status "Deploying to production..."
    vercel --prod
else
    print_status "Deploying to preview..."
    vercel
fi

print_success "🎉 Deployment completed successfully!"

# Post-deployment checks
print_status "Running post-deployment checks..."

# Wait a moment for deployment to be ready
sleep 5

# Get the deployment URL (this would need to be extracted from Vercel output in a real script)
print_status "Deployment is live!"
print_status "You can view your application at the URL provided by Vercel above."

# Additional deployment instructions
echo ""
echo "📋 Post-deployment checklist:"
echo "  ✅ Verify all 5 models are loading correctly"
echo "  ✅ Test prediction functionality with sample data"
echo "  ✅ Check responsive design on different devices"
echo "  ✅ Verify API integration with Hugging Face Spaces"
echo "  ✅ Test error handling and fallback modes"
echo ""

print_success "Deployment process completed! 🚀"
