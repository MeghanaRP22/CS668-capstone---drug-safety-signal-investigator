# Running VeriSignal on NRP (Nautilus) JupyterHub

Namespace: `nrp-nairr260536`. JupyterHub is all you need to start. The namespace matters later, if you move to
Kubernetes Jobs for unattended runs (see the end of this guide).

## 1. Start a GPU server
1. Open https://jupyterhub-west.nrp-nautilus.io and sign in with Pace (CILogon).
2. On the start page, choose **1 GPU**, at least **16 GB RAM** and **4 CPU cores**, and a standard image
   (for example a PyTorch or "Stack" image). Then start the server.
3. Open **File → New → Terminal**.

## 2. Upload the project (first time only)
On the Mac, the bundle is `Capstone-1/verisignal_nrp.tar.gz` (61 MB). It contains the code, the evidence cache
and the results so far, but not `.venv` or `.env`.

1. Drag the bundle into the JupyterHub file browser, so it lands in your home folder.
2. In the terminal, unpack it:
   ```bash
   cd ~ && tar -xzf verisignal_nrp.tar.gz && rm verisignal_nrp.tar.gz
   ```
3. Recreate `.env` with your API keys, since they weren't included in the bundle:
   ```bash
   nano ~/verisignal/.env
   ```
   Put in the same two lines as on the Mac: `OPENFDA_API_KEY=...` and `NCBI_API_KEY=...`.

The home folder keeps its contents between sessions, but it holds only 5 GB.

## 3. Set up (every session)
```bash
cd ~/verisignal && bash scripts/nrp_setup.sh
```
The script:
- checks for the GPU;
- installs uv and Ollama 0.40.16, the same version as on the Mac;
- starts the Ollama server and pulls the model;
- checks that the model runs on the GPU, and prints its speed;
- records the GPU, Ollama version and model ID in `results/nrp_hardware.txt`, for the paper;
- installs the Python packages;
- writes `.nrp_env`.

Ollama and the model total about 6 GB, which is more than the home folder holds, so they go in `/tmp/ollama`.
That folder is wiped when the server stops, so the script reinstalls them each session. This takes a few minutes.

**Which model:** the Mac's `qwen3.5:4b` uses NVFP4, a 4-bit format that needs NVIDIA's newest (Blackwell) GPUs.
NRP's A10 is an older (Ampere) GPU, where Ollama would fall back to the slow CPU. So on NRP the script uses
`qwen3.5:4b-q4_K_M`: the same Qwen3.5-4B model in the standard 4-bit format. Use this one tag for every method.
For the quantization check, rerun with the 8-bit build:
```bash
VERISIGNAL_MODEL=qwen3.5:4b-q8_0 bash scripts/nrp_setup.sh
```

## 4. Run
In every terminal, first load the settings:
```bash
cd ~/verisignal && source .nrp_env
```
Then start a run:
```bash
bash scripts/run_until_done.sh multi
```
To check progress from a second terminal:
```bash
tail -f ~/verisignal/results/multi_run.log
```
Runs resume where they stopped, so a restart only loses the task in progress. Every result line records the
model tag it used.

## 5. Session limits
- **Idle shutdown:** the server stops about **1 hour after the browser disconnects**. Keep the JupyterHub tab
  open and the Mac awake: the lid stays open, but it can be plugged in with the screen off.
- **Six-hour limit:** interactive servers are removed after **6 hours**. Start a new server, rerun step 3,
  and rerun the same command. It resumes.
- **GPU use:** don't keep a GPU server running when nothing is running. NRP flags GPUs that sit idle.

## 6. Bring results back
In the JupyterHub file browser, right-click `verisignal/results/<method>.jsonl` and choose **Download**. Copy the
file into `verisignal/results/` on the Mac.

## 7. Keep the comparison fair
The Mac results (`single`, `single_blind`, `stats`) used the NVFP4 model on Apple hardware, so they don't
compare directly with NRP results. So:
- Run **every** language-model method on NRP with the same tag: `no_tools`, `single`, `multi`, `single_blind`
  and `multi_blind`. The statistics baseline (`stats`) uses no model and needn't be rerun.
- Before rerunning `single` and `single_blind` on NRP, move the earlier Mac files out of `results/`
  (for example to a separate backup folder) so they do not mix with the NRP outputs.
- Report the hardware in the paper, from `results/nrp_hardware.txt`.

## Later: unattended runs (Kubernetes Jobs)
For overnight runs without a browser, use a Job in namespace `nrp-nairr260536`. It needs `kubectl`, an NRP
config file from https://nrp.ai, and a persistent volume for the results. NRP doesn't allow Jobs that just
`sleep`, and Jobs should keep the GPU busy.
