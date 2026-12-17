@echo off
REM LSTM confirmatoria del diagnostico (tarea C5 y C6): 8 replicas x 2 particiones, robustez en la
REM particion por simulacion (91 niveles de eta) y, al final, el formato comun juntado y validado.
REM Se ejecuta desde la raiz de tfm-oe3, con el entorno (tfm) activado, el repositorio limpio
REM (todo confirmado) y tfmfdd instalado desde la etiqueta de la adenda.
REM Uso:  lanzar_lstm_confirmatorio.bat

setlocal
set GRUPOS=C:\Users\FTP\tfm\tfm-fdd-core-v051\configs\referencias\Grupos_prueba_diagnostico_8x12_12dic.csv
set SALIDA=results\raw\confirmatorio
if "%TFM_RIETH_DIR%"=="" set TFM_RIETH_DIR=C:\Users\FTP\datos_tfm\tep_rieth

if not exist "%GRUPOS%" (
  echo No encuentro %GRUPOS%. Haz git pull en tfm-fdd-core-v051.
  exit /b 1
)
git diff --quiet HEAD
if errorlevel 1 (
  echo Hay cambios sin confirmar en tfm-oe3: haz commit antes de lanzar.
  exit /b 1
)

for /L %%r in (1,1,8) do (
  echo ===== Replica %%r: particion por simulacion con robustez =====
  python experiments\oe3_lstm_diagnostico.py --modo confirmatorio --replica %%r --paso 10 --robustez --ids-prueba "%GRUPOS%" --salida %SALIDA% --confirmo-lectura-confirmatoria || exit /b 1
  echo ===== Replica %%r: particion por muestra =====
  python experiments\oe3_lstm_diagnostico.py --modo confirmatorio --replica %%r --paso 10 --particion muestra --ids-prueba "%GRUPOS%" --salida %SALIDA% --confirmo-lectura-confirmatoria || exit /b 1
)

echo ===== Formato comun =====
python experiments\oe3_lstm_diagnostico.py --juntar --modo confirmatorio --salida %SALIDA% || exit /b 1
echo Listo: %SALIDA%\OE2_confirmatorio_confusion_LSTM.csv y su .json
endlocal
