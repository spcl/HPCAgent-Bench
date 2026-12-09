To be removed before final PR

### Phase 1: SSH & Cluster Setup

#### 1. Configure SSH
Add the following configuration to your local `~/.ssh/config` (replace `<eth-username>` with your nethz username):

```ssh
Host student-cluster
    HostName student-cluster.inf.ethz.ch
    User <eth-username>
    ForwardAgent yes
    Compression yes
    ServerAliveInterval 30
    ServerAliveCountMax 4

Host euler-cluster
   HostName euler.ethz.ch
   User <eth-username>
   ServerAliveInterval 30
   ServerAliveCountMax 4
```

Copy your SSH key to the cluster so you do not need to type your password repeatedly:
```bash
ssh-copy-id student-cluster # Or "euler-cluster"
```
*(Note: If you are connecting from outside ETH, connect to the ETH VPN first).*

#### 2. Connect & Check Allocation on Student Cluster
Log in to the cluster and verify your remaining GPU hours:
```bash
ssh student-cluster
courses
```
Our course tag is `dphpc` (you should see it listed along with your remaining GPU hours).

#### 3. Recommended IDE Setup (VS Code Remote-SSH)
- In VS Code, install the **Remote - SSH** extension (`ms-vscode-remote.remote-ssh`).
- Press `F1` (or `Ctrl+Shift+P`), choose **Remote-SSH: Connect to Host...**, and select `student-cluster` or `euler-cluster`.

---

### Phase 2: Student Cluster Setup

#### 1. Clone & Branch Setup
On the login node, clone the fork, checkout the project development branch (`dphpc-baselines-project-dev`), and create your own branch to work on:
```bash
git clone git@github.com:schreadr/HPCAgent-Bench.git
cd HPCAgent-Bench
git checkout dphpc-baselines-project-dev
git checkout -b <your-branch-name>
```

#### 2. Install `uv`
`uv` is not pre-installed on the cluster. Install it to your user home directory:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc  # or restart your shell / add ~/.cargo/bin or ~/.local/bin to PATH
```
---
### Phase 3: Euler Cluster Setup

#### 1. Install HPCAgent-Bench
On the login node, run (inside any folder you like):
```bash
module load stack/2024-06 gcc/12.2.0 python/3.12.8 
python -m venv ~/hpcagent-bench s
source ~/hpcagent-bench/bin/activate 
pip install --upgrade pip 
pip install "hpcagent-bench==1.0.5" 
```
And check that HPCAgent-Bench was successfully installed with:
```bash
hpcagent-bench --version
```

#### 2. Copy the necessary scripts from the student cluster
The Euler cluster is only used for the evaluation of Numba baslines. Since the repo was not cloned, you have to copy and paste the following files and directories from the repo checkout on the student cluster to the Euler cluster:

- `kernels_eval` (which is a folder containing some `txt` files)
- `numba_eval.sh` (a script used for the evaluation)

*(Note: in Windows, using VSCode, you can download the files and folders from the student cluster to your local computer, and then "upload" them to the Euler cluster by simply copying and pasting them into it)*

---
### Phase 4: Triton Kernel Implementation and Validation


#### 1. Implement Your Triton Kernel
Create `<kernel>_triton.py` in the same directory as `<kernel>_numpy.py`.

Key conventions ([docs/triton_authoring.md](docs/triton_authoring.md)):
- **Function Name**: Matches the sole top-level function of `<kernel>_numpy.py` (usually `kernel`).
- **Arguments**: Dense arrays are passed as GPU `torch.Tensor`. Scalars are passed as NumPy scalars—convert them (`int(a)`, `float(a)`) before passing to `@triton.jit`.
- **Autotune**: Order configs best-first. If accumulating into an output (e.g. `atomic_add`), use `restore_value=["<output_name>"]`. Also, use `cache_results=True` so the autotuning phase can be skipped in case of multiple evaluation runs (so, the time it takes to evaluate a kernel is lower).
- **Synchronization**: The harness automatically synchronizes with CUDA events after the call; **do not** call `torch.cuda.synchronize()` inside your entry function.

Example structure (`<kernel>_triton.py`):
```python
import torch
import triton
import triton.language as tl
from hpcagent_bench.support.helpers.triton_utilities import powers_of_2

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": b}, num_warps=w)
        for b in powers_of_2(8) for w in [2, 4, 8]
    ],
    key=["N"],
)
@triton.jit
def _kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val * 2.0, mask=mask)

def kernel(x: torch.Tensor, out: torch.Tensor):
    N = x.numel()
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    _kernel[grid](x, out, N)
    return out
```

#### 2. Allocate and set up an Interactive GPU Node
  ```bash
  srun --gpus 5060ti:1 --pty -A dphpc -t 60 bash --login
  ```
To validate against the compiled reference (which uses OpenMP), the harness enforces specific shell environment limits before starting:
- Set the correct UV environment: `export UV_PROJECT_ENVIRONMENT=.venv-x86`
- The stack limit must be raised to its hard limit: `ulimit -s "$(ulimit -H -s)"`
- OpenMP thread and stack settings: `export OMP_STACKSIZE=512M` and `export OMP_THREAD_LIMIT=$(nproc)`
- Disable namespace seal on the student cluster: `export HPCAGENT_BENCH_GRADING_SEAL=false`
- Disable the parent-side trusted clock (`process_vm_readv` is blocked on the student cluster): `export HPCAGENT_BENCH_MEASUREMENT_PARENT_CLOCK=false`

You can do all of the above by running this once in your interactive GPU session before benchmarking:
```bash
source node_setup.sh
```
*(You might need to run `chmod +x node_setup.sh` first).*

#### 3. Validate with the HPCAgent-Bench Harness
Run the official benchmark harness.
```bash
# Validate against reference at preset S (3 repetitions)
uv run hpcagent-bench run-framework -f triton -b <kernel> -p S -r 3 -d float32
```
Look for `validation: SUCCESS` in the output.

**Note:** it might happen that, even though the output gets validated on the `S` preset, it might fail the validation on the `L` or `XL` preset during the evaluation. That is probably due to numerical errors. To fix it, try to disable FMA operations by adding `enable_fp_fusion=False` in the Triton kernel call. Example:
```
_force_lj_kernel[grid](pos, scalars, force, N, enable_fp_fusion=False)
```

---
### Phase 5: Comparison with Numba Baselines

#### 1. Triton Evaluation (on the Student Cluster)
Before the evaluation, remember to do the node setup and output validation as described in Phase 4.

For the validation you can use preset `S`, which is very small and intended primarily as a quick sanity check. Whenever is possible, use the `L` or `XL` along with the `float32` datatype to observe representative speedups on GPU. Furthermore, run the Triton kernel multiple times using the `-r` option. Example:

```bash
# Run the Triton kernel 10 times on the XL preset with datatype float32
uv run hpcagent-bench run-framework -f triton -b <kernel> -p XL -r 10 -d float32
```
To run multiple kernels with different options, it can be helpful to use the `triton_eval.sh` script (again, executions permissions might be required). Run:
 ```bash
./triton_eval.sh -h
 ```
for more information. In particular, you can specify the names of the kernels you want to run in a `txt` file.

#### 2. Numba Evaluation (on the Euler Cluster)
The Numba evaluation is performed on the Euler cluster, and is done similarly to the Triton evaluation. Euler only has the pip-installed package (no repo checkout), so activate the environment from Phase 3 and call `hpcagent-bench` directly instead of `uv run`. For a single kernel, you can run:
```bash
module load stack/2024-06 gcc/12.2.0 python/3.12.8
source ~/hpcagent-bench/bin/activate
# Run the Numba kernel on the XL preset with datatype float32
hpcagent-bench run-framework -f numba -b <kernel> -p XL -d float32
```
*(Note: for the Numba baseline, multiple repetitions are not needed)*

To run several kernels, use the `numba_eval.sh` script that you copied in Phase 3. It does the whole environment setup itself (modules, virtual environment, thread settings), clears the Numba cache before starting, and is meant to be submitted as a batch job from the directory that contains `kernels_eval/`:
```bash
./numba_eval.sh -h   # all options (same as triton_eval.sh, but there is no -f: it always runs numba)

# Run the kernels listed in kernels_eval/n_body_methods.txt on the XL preset, float32 (the default), 1 repetition
sbatch numba_eval.sh --file n_body_methods.txt -p XL -r 1
```
The script writes the database next to where you submitted the job:
```
results/numba_<Preset>_<Datatype>.db     # e.g. results/numba_XL_float32.db
```
and one log per kernel in `eval_logs/`. The job output goes to `numba-baseline-<jobid>.out`. If some kernels fail, the end of that file lists them (the rows of the other kernels are still saved).

**Use exactly the same preset (`-p`) and datatype (`-d`) as in the Triton evaluation**, otherwise the two databases have no kernels in common and nothing can be compared.

#### 3. Merging the Databases and Plotting the Results
The Triton results (`results/triton_<Preset>_<Datatype>.db`) live on the student cluster, while the Numba results (`results/numba_<Preset>_<Datatype>.db`) live on Euler. The plot needs both in one database, so first:

**3.1 Copy the Numba database from the Euler cluster to the student cluster.** Put it in the `results/` folder of the repo checkout on the student cluster, next to the Triton database. From your local machine (using the hosts defined in Phase 1), `-3` makes the copy go through your machine, so the two clusters don't need to reach each other:
```bash
scp -3 euler-cluster:<path-on-euler>/results/numba_XL_float32.db \
       student-cluster:~/HPCAgent-Bench/results/
```
*(Alternatively, with VSCode connected to Euler, download the file to your computer and then upload it by copying and pasting it into the `results` folder of the student cluster, as in Phase 3.)*

If the student cluster doesn't have a `results` folder yet, create it (`mkdir -p results`) or run `triton_eval.sh` once, which creates it.

**3.2 Merge the two databases (on the student cluster).** `data.sh` merges them into a new file and never modifies the two inputs. It needs the Python environment of the repo, so run `source node_setup.sh` first (see Phase 4):
```bash
./data.sh merge results/merged_XL_float32.db \
    results/triton_XL_float32.db results/numba_XL_float32.db
```
Some useful things to know (run `./data.sh -h` for all commands):
- `./data.sh info results/merged_XL_float32.db` shows what a database holds: for each framework (`triton`, `numba`), preset and datatype, the number of rows, how many were validated and how many failed. After the merge you should see both a `triton` and a `numba` line.
- The merge refuses to overwrite an existing output file; add `--force` to replace it (for example when you re-run an evaluation and merge again).
- The merge refuses databases written with a different results-schema version (`info` shows it). If this happens, the package on Euler and the repo on the student cluster are different versions: install the same version on both.
- A warning that the result "mixes presets/datatypes" means one of the inputs has a different preset or datatype than the other; the plot would put them in the same figure.

**3.3 Plot the speedups.** Plot Triton against the Numba baseline, optionally restricting the figure to the kernels listed in a `txt` file:
```bash
uv run hpcagent-bench plot kernel-speedups \
    --canon-db results/merged_XL_float32.db \
    --canon-columns triton \
    --baseline numba \
    --tag-file ./kernels_eval/n_body_methods.txt \
    --out results/plots/speedups_preset_XL_float32.pdf
```
This produces the figure in both `.pdf` and `.png` format, plus two `.csv` tables (`...-kernels.csv` with one row per kernel and `...-summary.csv`) in `results/plots/`. At the end of a successful run, `triton_eval.sh` prints the merge and plot commands with the right file names, and `numba_eval.sh` prints the merge command.


---

### Phase 6: Cluster Etiquette & Rules Checklist

- [ ] **Never run GPU jobs on login nodes**: Login nodes are strictly for editing, git, and building x86 dependencies.
- [ ] **Always set `-t <minutes>`**: Always specify a reasonable wall-time limit (e.g. `-t 30` or `-t 60`) on `srun` to prevent accidental billing if you forget about the terminal.
- [ ] **Exit interactive sessions immediately**: Slurm deducts from your 200 GPU hours for the **entire duration** of the allocation, even when completely idle! Type `exit` or `Ctrl+D` whenever you step away.
- [ ] **One GPU at a time**: You are allowed a maximum of **1 running job with 1 GPU** simultaneously.
- [ ] **Use the right node**:
  - `5060ti:1` for x86 / Blackwell CC 12.0
  - `gb10:1` for ARM64 CC 12.1 (build your ARM Python env here!)
  - Skip 1080 Ti; only use 2080 Ti for quick sanity checks if necessary.