$projectRoot = $PSScriptRoot
$env:PIP_CACHE_DIR = Join-Path $projectRoot '.cache\pip'
$env:HF_HOME = Join-Path $projectRoot '.cache\huggingface'
$env:YOLO_CONFIG_DIR = Join-Path $projectRoot '.cache\ultralytics'
$env:MPLCONFIGDIR = Join-Path $projectRoot '.cache\matplotlib'
$env:CONDA_PKGS_DIRS = Join-Path $projectRoot '.cache\conda-pkgs'
. (Join-Path $projectRoot '.tools\miniforge3\shell\condabin\conda-hook.ps1')
conda activate (Join-Path $projectRoot '.envs\thermal_yolo')
