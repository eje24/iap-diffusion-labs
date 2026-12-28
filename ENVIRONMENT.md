# MIT 6.S184 · 2026 实验环境配置

适用于 Windows PowerShell、Conda 和 NVIDIA RTX 5060 Ti。三个 Lab 共用 `flow-matching` 环境，采用 Python 3.11、PyTorch 2.10.0 和 CUDA 12.8 版安装包。

## 1. 进入项目并选择环境

在已初始化 Conda 的 PowerShell 中运行以下命令。

```powershell
Set-Location 'D:\code\iap-diffusion-labs'
conda env list
```

**如果列表中已有 `flow-matching`，跳过创建命令。** 首次创建时只使用清华镜像的 conda-forge 社区频道，避免访问触发 ToS 提示的默认频道。

```powershell
conda create -n flow-matching python=3.11 pip --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge -y
```

每次打开新终端后激活环境。已安装依赖时可直接跳到第 4 节验证。

```powershell
conda activate flow-matching
python --version
python -c "import sys; print(sys.executable)"
```

确认版本为 3.11.x，解释器路径指向 `flow-matching`。

## 2. 安装课程依赖

从 PyTorch 官方源安装 GPU 版。以下命令中的镜像设置只对本次安装生效，不会修改其他环境的 pip 配置。

```powershell
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

从阿里云 PyPI 镜像安装三个实验的其余依赖和 Jupyter 工具。

```powershell
python -m pip install numpy matplotlib seaborn tqdm scikit-learn celluloid einops jupyterlab ipykernel ipywidgets --index-url https://mirrors.aliyun.com/pypi/simple/
```

如果阿里云镜像连接超时，将上一条命令末尾的地址替换为 `https://pypi.tuna.tsinghua.edu.cn/simple/`。

## 3. 可选安装 FFmpeg

Lab 1 中导出 HTML5 视频的两个可选单元需要 FFmpeg。如果第 4 节显示 FFmpeg 可用，可以跳过此步。

```powershell
conda install -n flow-matching --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge ffmpeg -y
ffmpeg -version
```

## 4. 检查依赖和 GPU

在已激活的环境中运行。第一条命令检查包依赖，第二条命令注册 Jupyter 内核，首次使用时注册一次即可。

```powershell
python -m pip check
python -m ipykernel install --user --name flow-matching --display-name "Python 3.11 (Flow Matching)"
```

在 VS Code 中打开 `labs/lab_one.ipynb`，点击右上角的“选择内核”，选择 **Python 3.11 (Flow Matching)**。也可以运行以下命令启动 JupyterLab。

```powershell
python -m jupyterlab
```

在 Notebook 的新代码单元中运行以下 Python 代码。

```python
import sys
import torch, torchvision, numpy, matplotlib.pyplot, seaborn, tqdm, sklearn, einops
from torch.func import vmap, jacrev
from celluloid import Camera
from matplotlib import animation

print("Python", sys.executable)
print("PyTorch", torch.__version__, "Torchvision", torchvision.__version__)
print("CUDA", torch.version.cuda, "Available", torch.cuda.is_available())
print("FFmpeg", animation.writers.is_available("ffmpeg"))

if torch.cuda.is_available():
    print("GPU", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x.T
    torch.cuda.synchronize()
    print("GPU test passed", y.shape)
```

正常时应看到 `CUDA 12.8 Available True`、显卡名称和 `GPU test passed`。如果 CUDA 不可用，先检查 Notebook 的解释器路径，再在 PowerShell 中运行 `nvidia-smi` 检查驱动。重新安装 PyTorch 后需重启 Notebook 内核。

## 5. 日常启动

完成一次配置后，后续只需运行以下命令。

```powershell
Set-Location 'D:\code\iap-diffusion-labs'
conda activate flow-matching
python -m jupyterlab
```
