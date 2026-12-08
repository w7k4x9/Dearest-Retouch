@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo  보정 작업실 설치를 시작해요. (처음 한 번만, 5~10분)
echo.
rem ---- 예전 배치에서 남은 파일 정리 (프로그램 폴더로 옮겨진 것들) ----
if exist "프로그램\app.py" (
  for %%F in (app.py core.py face.py head.py nose.py icon.ico requirements.txt) do if exist "%%F" del /q "%%F"
  if exist "ui" rmdir /s /q "ui"
  if exist "models" rmdir /s /q "models"
)
if exist "이전\보정도구\enhance.py" if exist "..\..\보정도구\enhance.py" (
  rmdir /s /q "..\..\보정도구"
  echo  예전 보정도구 폴더는 보정 작업실\이전\보정도구 로 옮겼어요.
)
cd /d "%~dp0프로그램"
set "PY="
py -3 -c "import sys" >nul 2>nul && set "PY=py -3"
if not defined PY ( python -c "import sys" >nul 2>nul && set "PY=python" )
if not defined PY (
  echo  파이썬이 없어서 설치할게요...
  winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
  set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)
if not defined PY goto nopy
%PY% -c "import sys" >nul 2>nul || goto nopy
if not exist ".venv\Scripts\python.exe" (
  echo  작업 환경 만드는 중...
  %PY% -m venv .venv || ( echo  환경 만들기 실패 & pause & exit /b 1 )
)
echo  필요한 부품 받는 중...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip uninstall -y opencv-python-headless opencv-python -q >nul 2>nul
".venv\Scripts\python.exe" -m pip install --force-reinstall --no-deps opencv-contrib-python -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt -q || ( echo  부품 설치 실패. 인터넷 연결을 확인해 주세요. & pause & exit /b 1 )
echo  머리 줄이기용 AI 모델 받는 중... (약 380MB, 처음 한 번만)
if not exist "models\anime_seg.onnx" curl.exe -L --fail -o "models\anime_seg.onnx.part" https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx && move /y "models\anime_seg.onnx.part" "models\anime_seg.onnx" >nul
if not exist "models\lama.onnx" curl.exe -L --fail -o "models\lama.onnx.part" https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx && move /y "models\lama.onnx.part" "models\lama.onnx" >nul
if not exist "models\dwpose.onnx" curl.exe -L --fail -o "models\dwpose.onnx.part" https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx && move /y "models\dwpose.onnx.part" "models\dwpose.onnx" >nul
echo  눈 찾기·머리카락 AI 모델 받는 중... (약 230MB, 처음 한 번만)
if not exist "models\sam2" mkdir "models\sam2"
if not exist "models\anime_eye.onnx" curl.exe -L --fail -o "models\anime_eye.onnx.part" https://huggingface.co/deepghs/anime_eye_detection/resolve/main/eye_detect_v1.0_s/model.onnx && move /y "models\anime_eye.onnx.part" "models\anime_eye.onnx" >nul
if not exist "models\sam2\vision_encoder.onnx" curl.exe -L --fail -o "models\sam2\vision_encoder.onnx.part" https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder.onnx && move /y "models\sam2\vision_encoder.onnx.part" "models\sam2\vision_encoder.onnx" >nul
if not exist "models\sam2\vision_encoder.onnx_data" curl.exe -L --fail -o "models\sam2\vision_encoder.onnx_data.part" https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder.onnx_data && move /y "models\sam2\vision_encoder.onnx_data.part" "models\sam2\vision_encoder.onnx_data" >nul
if not exist "models\sam2\prompt_encoder_mask_decoder.onnx" curl.exe -L --fail -o "models\sam2\prompt_encoder_mask_decoder.onnx.part" https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx && move /y "models\sam2\prompt_encoder_mask_decoder.onnx.part" "models\sam2\prompt_encoder_mask_decoder.onnx" >nul
if not exist "models\sam2\prompt_encoder_mask_decoder.onnx_data" curl.exe -L --fail -o "models\sam2\prompt_encoder_mask_decoder.onnx_data.part" https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx_data && move /y "models\sam2\prompt_encoder_mask_decoder.onnx_data.part" "models\sam2\prompt_encoder_mask_decoder.onnx_data" >nul
echo  얼굴 셀렉(내 안목 복사) AI 모델 받는 중... (약 550MB, 처음 한 번만)
if not exist "models\anime_face.onnx" curl.exe -L --fail -o "models\anime_face.onnx.part" https://huggingface.co/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_s/model.onnx && move /y "models\anime_face.onnx.part" "models\anime_face.onnx" >nul
if not exist "models\dinov2_small.onnx" curl.exe -L --fail -o "models\dinov2_small.onnx.part" https://huggingface.co/onnx-community/dinov2-small-ONNX/resolve/main/onnx/model.onnx && move /y "models\dinov2_small.onnx.part" "models\dinov2_small.onnx" >nul
if not exist "models\anime_aesthetic.onnx" curl.exe -L --fail -o "models\anime_aesthetic.onnx.part" https://huggingface.co/deepghs/anime_aesthetic/resolve/main/swinv2pv3_v0_448_ls0.2/model.onnx && move /y "models\anime_aesthetic.onnx.part" "models\anime_aesthetic.onnx" >nul
if not exist "models\lama.onnx" echo  [주의] 모델을 못 받았어요. 머리 줄이기만 안 되고 나머지는 다 돼요. 나중에 이 파일을 다시 실행하면 돼요.
echo  바탕화면 바로가기 만드는 중...
".venv\Scripts\python.exe" shortcut.py
echo.
echo  다 됐어요! 바탕화면의 '보정 작업실' 아이콘으로 실행하세요.
echo  작업 표시줄에 고정하려면: 앱을 켠 뒤 작업 표시줄 아이콘을 오른쪽 클릭 - '작업 표시줄에 고정'
echo.
pause
exit /b 0

:nopy
echo  파이썬 자동 설치가 안 됐어요. 열리는 페이지에서 파이썬을 설치한 뒤 이 파일을 다시 실행해 주세요.
echo  설치할 때 "Add python.exe to PATH" 를 꼭 체크해 주세요.
start https://www.python.org/downloads/windows/
pause
exit /b 1
