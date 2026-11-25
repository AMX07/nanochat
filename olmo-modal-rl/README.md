# OLMo GSM8K RL on Modal

Full-parameter post-training of `allenai/OLMo-2-0425-1B` on GSM8K. Uses the
CS336 Spring 2026 R1-Zero prompt/grader and nanochat's simplified GRPO objective
and numeric defaults. See [PARITY.md](PARITY.md) for the precise contract.

One Modal H100 runs both rollouts and optimization. No Tinker account or separate
inference server is needed. W&B logs rewards, answer format rate, pass@1–8,
loss, learning rates, sequence length, wall time, and peak GPU memory.

## Credentials

From the repository root, create a local environment for the Modal launcher:

```bash
cd olmo-modal-rl
python -m venv .venv
source .venv/bin/activate
pip install modal==1.2.4
export MODAL_CONFIG_PATH="$PWD/.modal.toml"
modal token new
```

Complete the CLI's browser authentication. Credentials stay outside source
control. In the Modal dashboard, create a secret named `wandb-secret` containing
`WANDB_API_KEY`; optionally add `WANDB_ENTITY` and `WANDB_PROJECT`.
The default W&B project is `olmo-gsm8k-nanochat-rl`. Do not paste API keys into chat.
The model/dataset are public; Hugging Face credentials are not required.

## Connection status and launching from another machine

At setup time, this workspace's Modal CLI could not connect to api.modal.com
(direct TCP connections were refused); ordinary HTTPS through the environment's
proxy did reach the endpoint. Retrying outside the command sandbox also failed.
No authentication completed and no GPU job launched. The CUDA smoke test is pending.

If that connection limitation persists, clone this repository on your own
machine and install only the launcher dependency locally:

```bash
python -m pip install modal==1.2.4
modal token new
```

Run the commands below from the `olmo-modal-rl` directory. Modal builds
and installs all training dependencies remotely; your machine does not need a GPU.
Create `wandb-secret` in the same Modal workspace/environment that you launch into.

## Launch and resume

First run a separate smoke test (real base model, one tiny update):

```bash
modal run modal_app.py --run-name olmo-smoke-001 --smoke
```

After that succeeds, launch the full 467-step experiment:

```bash
modal run --detach modal_app.py --run-name olmo-gsm8k-001
```

This incurs Modal GPU charges. The function has a 24-hour timeout; runtime and
GPU memory have not yet been measured for this workload. Detached execution
continues if this cloud workspace disconnects. For interruptions, resume from
the most recent completed checkpoint:

```bash
modal run --detach modal_app.py --run-name olmo-gsm8k-001 --resume
```

Don't launch concurrent writers with the same run name. Resume restores model,
optimizer, RNG, dataset position, and W&B run ID. Work since the last checkpoint
may be repeated. W&B may retain logs from that repeated interval; use the
explicit `step` metric to identify it. Resume is intended for trusted checkpoints
created by this code (trainer.pt contains Python optimizer state).

## Outputs

Modal Volume `olmo-gsm8k-checkpoints`, path `/<run-name>/`:
- `config.json`: full configuration and source revisions
- `step-000061/`, etc.: HF weights/tokenizer, optimizer/RNG state, COMPLETE marker
- `latest`: most recent complete checkpoint directory

```bash
modal volume get olmo-gsm8k-checkpoints /olmo-gsm8k-001 ./outputs
```

HF download cache lives in Modal Volume `olmo-gsm8k-cache`.

## Local tests

```bash
pip install -r requirements.txt
TORCHDYNAMO_DISABLE=1 python -m pytest -q
```

CPU tests check masking, exact policy-gradient loss/gradients against the reference,
optimizer mapping and update on a tiny OLMo, prompt/grader behavior, and generation
stop semantics. CPU tests disable optimizer compilation; the real GPU smoke test
must additionally validate CUDA compilation, memory, downloads, W&B, and persistence.
