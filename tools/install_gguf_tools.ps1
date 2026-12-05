# Install the llama.cpp tools DistillStudio uses to export a model to GGUF.
# Only the CPU build is needed: conversion and quantization do not use the GPU.
# Safe to run twice; it skips anything already present.

$ErrorActionPreference = "Stop"
$root = Join-Path $env:USERPROFILE "DistillStudio-tools"
# If an older EasyDistill-tools folder is already there with the tools in it,
# keep using it rather than downloading a second copy.
$legacy = Join-Path $env:USERPROFILE "EasyDistill-tools"
if ((Test-Path (Join-Path $legacy "convert_hf_to_gguf.py")) -and -not (Test-Path (Join-Path $root "convert_hf_to_gguf.py"))) {
    $root = $legacy
}
$tag = "b12994"
$asset = "llama-$tag-bin-win-cpu-x64.zip"
$zip = Join-Path $root "llama-cpu.zip"

New-Item -ItemType Directory -Force -Path $root | Out-Null

$sourceRoot = Join-Path $root "src\llama.cpp-$tag"
$converter = Join-Path $sourceRoot "convert_hf_to_gguf.py"
$quantize = Join-Path $root "llama\llama-quantize.exe"

if (-not (Test-Path $quantize)) {
    Write-Host "Downloading llama.cpp $tag (CPU build)..."
    Invoke-WebRequest -Uri "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$asset" -OutFile $zip
    Expand-Archive -Path $zip -DestinationPath (Join-Path $root "llama") -Force
    Remove-Item $zip -Force
    Write-Host "Quantizer installed."
} else {
    Write-Host "Quantizer already installed."
}

if (-not (Test-Path $converter)) {
    Write-Host "Downloading the llama.cpp source for the GGUF converter..."
    $srcZip = Join-Path $root "llama-src.zip"
    Invoke-WebRequest -Uri "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$tag.zip" -OutFile $srcZip
    Expand-Archive -Path $srcZip -DestinationPath (Join-Path $root "src") -Force
    Remove-Item $srcZip -Force
    Write-Host "Converter installed."
} else {
    Write-Host "Converter already installed."
}

if (-not (Test-Path $quantize) -or -not (Test-Path $converter)) {
    throw "One of the GGUF tools is still missing."
}

Write-Host "GGUF tools ready in $root"
