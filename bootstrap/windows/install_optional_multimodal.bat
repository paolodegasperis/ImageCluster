@echo off
setlocal
pushd "%~dp0..\.."
title ImageCluster - Optional multimodal models installer

echo.
echo Optional multimodal embedding models installer.
echo This enables: EmbeddingGemma 2, Clipstral, Qwen3-VL Embedding (2B and 8B), and Jina v5 Omni (Small).
echo Clipstral needs Python 3.11 or newer. Qwen 8B needs a BF16-capable CUDA GPU.
echo These models are large and need a GPU; the main app works without them.
echo Note: Jina v5 Omni is licensed CC BY-NC 4.0 (non-commercial use).
echo.

if not exist ".venv" (
  echo .venv was not found. Run Start Windows.bat first.
  pause
  popd
  exit /b 1
)
.venv\Scripts\python.exe -m pip install "sentence-transformers>=6.1,<7.0" "transformers>=5.19,<6.0" "qwen-vl-utils>=0.0.14" peft
echo.
echo Done. Restart the app (Start Windows.bat) so the new models become selectable.
popd
pause
