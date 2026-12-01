# Jev Harness RSI for AppWorld

The online harness builds choices from the task, official API definitions, and live receipts. Jev-27B selects actions, reusable programs, objects, and arguments. Programs handle deterministic work, and the same model generates locally when the available choices are insufficient.

GPT-6.2 Sol Max improves the harness offline using six batches of 30 training tasks. Each batch has two repair stages and one stage for reducing inference cost or consolidating specialized components. Each stage has 25 charged Sol interactions. Each repair stage can address up to three categories. The efficiency stage can address up to two categories. Drafts are trialed on the selected evidence and checked against prior successes at the first affected action. The controller ranks batch-end versions on 51 held-out tasks and runs the selected version on 429 test tasks. [Optimization protocol](appworld_jev/batch_optimizer.md)

## Quickstart

The tests and campaign initialization run on a CPU with Python 3.10 or newer.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python appworld_jev/optimizer_campaign.py init --out runs/formal
```

After setting up the official Jev and AppWorld workers and `deployment/connections.json`, start the campaign from the initialized directory. The launcher uses up to six available GPUs and serves two inference sequences per GPU with CUDA Graphs. It records progress every hour in `runs/formal/hourly.jsonl`. [Worker setup and resuming](docs/reproduce.md)

```bash
python appworld_jev/launch_experiment.py --out runs/formal --sol-provider account
```

The starting harness and public API metadata are bundled. Use `init --history <path>` to import previously verified training successes from a local archive.

## Source layout

| Location | Purpose |
| --- | --- |
| [appworld_jev](appworld_jev) | Online harness, optimizer, local verification, tests and experiment entry points |
| [appworld_jev/resources](appworld_jev/resources) | Starting harness and public return fields |
| [deployment/src/jev_harness](deployment/src/jev_harness) | Official model and AppWorld worker adapters and shared execution code |
| [configuration.json](configuration.json) | Per-task execution budgets |
