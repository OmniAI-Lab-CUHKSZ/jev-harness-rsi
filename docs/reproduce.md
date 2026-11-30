# Run the AppWorld campaign

The controller uses Python 3.10 or newer. The official model worker runs on Linux with CUDA and uses a full BF16 Jev-27B replica on each GPU. The AppWorld worker uses a separate Python environment.

## Model worker

The reference worker uses an 80 GB NVIDIA A800, Python 3.10, vLLM 0.31.0, and Transformers 5.17.0. Install a compatible NVIDIA driver, CUDA build tools, and Python development headers before setting up the worker. The download includes the official decision service and its adapter. [Model revision and usage terms](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-27B/tree/14b425269ed24452e0a5ad5a8f3e51d139647a88)

```bash
python3.10 -m venv .venv-model
.venv-model/bin/python -m pip install "vllm==0.31.0" "transformers==5.17.0" "huggingface_hub==1.33.0"
.venv-model/bin/hf download autotrust/AutoTrust-Decider-Pro-27B \
  --revision 14b425269ed24452e0a5ad5a8f3e51d139647a88 --local-dir models/jev-27b
```

## AppWorld worker

Use AppWorld 0.2.0.dev0 and data version 0.2.0. The included adapter handles SQLite compatibility and submits official AppWorld scores. [AppWorld source](https://github.com/StonyBrookNLP/appworld/tree/42b5bcf3cd334fee33f0c37c02070a9f5807add5) · [Scoring adapter](../deployment/src/jev_harness/appworld_compat.py)

```bash
python3.12 -m venv .venv-appworld
export APPWORLD_ROOT="$PWD/appworld-data"
.venv-appworld/bin/python -m pip install \
  "appworld @ git+https://github.com/stonybrooknlp/appworld.git@42b5bcf3cd334fee33f0c37c02070a9f5807add5" \
  "sqlalchemy==2.1.6" "sqlmodel==0.0.48"
.venv-appworld/bin/python -m appworld.cli install
.venv-appworld/bin/python -m appworld.cli download data --version 0.2.0 --mode minimal
```

## Connect and launch

Copy the applicable template to `deployment/connections.json` and replace the placeholders with paths on each worker's machine. For SSH, place the checkout on the worker hosts, use the controller's identity path, and list the available nodes under `model_nodes`. [Local template](../configs/connections.local.example.json) · [SSH template](../configs/connections.ssh.example.json)

The account provider uses a signed-in Codex CLI. For the Responses API, install `.[sol]`, configure the SDK credentials in the environment, and use `--sol-provider api`. The controller requires GPT-6.2 Sol with max reasoning for either provider.

```bash
python appworld_jev/optimizer_campaign.py init --out runs/formal --shuffle-seed 20261128
python appworld_jev/launch_experiment.py --out runs/formal --sol-provider account
```

Run the launcher again with the same arguments to resume a stopped campaign from its saved files. With an existing deployment archive, pass `--archive-root <path>`. Start a new directory for a different task order, starting harness, or execution configuration.

If official Jev services are already running, give the controller a directory of JSON records containing `node`, `port`, and `max_num_seqs`. The node names correspond to entries in `deployment/connections.json`.

```bash
python appworld_jev/optimizer_campaign.py run --out runs/formal --services runs/services \
  --sol-provider account --semantic-judge sol
```

The controller saves training outcomes in `trained.json`, dev selection in `selected.json`, and official test scores in `final.json`. Store any training histories and raw task traces in the local run directory.
