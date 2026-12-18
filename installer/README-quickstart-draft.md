## Quick start (prebuilt 1.0.0)

No compiler is needed. You need an RTX Spark laptop with the N1X chip running Windows 11 on Arm, a current NVIDIA driver, an
internet connection, and about 38 GB of free disk for the Qwen4-35B-A3B pack. Python is set up for you.

### One step

1. Download `emerald-v1.0.0-windows-arm64.zip` from [Releases](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.0.0)
   and unzip it somewhere you want to keep it. The executables are not code-signed, so Windows may ask you to confirm
   ("More info", then "Run anyway").
2. Open the unzipped folder, then `installer`, and double-click **`Install Emerald.cmd`**. No administrator rights are needed.
3. When it says "Emerald is installed", open the Start Menu, find the **Emerald** folder and click **Start Emerald**. The model
   loads in about 16 to 17 seconds. The API is then at `http://127.0.0.1:8080/v1` and the web UI at `http://127.0.0.1:8080/`.

The installer checks the computer (Windows on Arm, NVIDIA driver, RAM, GPU memory share, disk space), adds NVIDIA's cuBLAS DLLs
to `bin\` (downloaded from NVIDIA and checked against its SHA-256), builds the Python environment with `uv` (downloading a
pinned, checksummed `uv` if you have none), downloads the 34.38 GB pack (pinned to revision `e986e975`, resumable, checked
against the SHA-256 below), runs `basalt.exe doctor` and `basalt.exe config check basalt_config.json`, and adds Start Menu
shortcuts (Start, Stop, Uninstall). Run it again at any time: every step that is already right is skipped, and a cut-off
download resumes.

Options (run `installer\install.ps1` from PowerShell):

| Option | Effect |
|---|---|
| `-DryRun` | print what each step would do; change nothing |
| `-Source <folder> [-Link]` | take the pack from a folder you already have; `-Link` hard-links it on the same drive instead of copying |
| `-SkipModel` | leave the model out (run again later to add it) |
| `-Verify` | also hash the model pack (several minutes) |
| `-Autostart` | start Emerald when you sign in to Windows |

`installer\INSTALL.txt` has the same steps in plain words. "Uninstall Emerald" in the Start Menu removes the shortcuts, the
Python environment, the downloaded `uv` and the cuBLAS DLLs, and asks before deleting the model pack.

### Alternative: set it up by hand

1. Download and unzip the release as above.
2. Add NVIDIA's cuBLAS library, which the engine loads at start. Download the `libcublas` archive from
   <https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-arm64/> and copy `cublas64_13.dll` and
   `cublasLt64_13.dll` from its `bin\arm64` folder into the unzipped folder's `bin`, beside `basalt.exe`.
3. In a command prompt in the unzipped folder, set up the server's Python environment (ARM64 Python 3.12 or newer, or `uv`)
   and download the **34.38 GB** Basalt model pack from the Basalt author's Hugging Face repository (pinned to revision
   `e986e975`, with updated MTP drafter weights):

   ```bat
   uv sync
   .venv\Scripts\pip install huggingface_hub
   .venv\Scripts\hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision e986e975 --local-dir models
   ```

   Expected file: `34,384,266,513` bytes, SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`. (Earlier
   revision `8d5b2768`, SHA-256 `82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371`, also works unchanged.)

4. Check your setup and start:

   ```bat
   bin\basalt.exe doctor
   bin\basalt.exe config check basalt_config.json
   bin\basalt.exe serve --config basalt_config.json
   ```

If Windows reports that `MSVCP140.dll` or `VCRUNTIME140.dll` is missing, install Microsoft's
[Visual C++ Redistributable for ARM64](https://aka.ms/vc14/vc_redist.arm64.exe). The download's `basalt_config.json` is the
one in this repository ([Configuration](#configuration)).
