GUI Application (gui_app.exe)
==============================

The compiled GUI application is located at:
  d:\All About my thesis project\Thesis_system\dist\gui_app\gui_app.exe

IMPORTANT: The exe requires its _internal\ folder to run (bundled Python + all dependencies).
Do NOT move the exe without also moving the entire gui_app\ folder.

The final trained model embedded in the app:
  Thesis_system\dist\gui_app\_internal\yolov8m_v3\

Test outputs from real-world testing are saved in:
  06_system\test_outputs\video_output\   (annotated output videos: 13, 19, 32)
  06_system\test_outputs\saved_logs\     (detection/tracking logs)

If you need to repackage the app:
  1. Recover or rewrite gui_app.py (the source was compiled into the exe)
  2. Run: pyinstaller --onedir gui_app.py
  3. Copy the trained model (yolov8m_v3\) and bytetrack.yaml into the dist\gui_app\_internal\ folder
