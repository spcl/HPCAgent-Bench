# Swiss AI research service (hosted inference)

The Swiss AI research service is a hosted, OpenAI-compatible endpoint. A setup that uses it runs no inference node:
its agents reach the service through one LiteLLM proxy per node, and the job asks Slurm only for agent and judge
nodes. This page covers what such a setup needs, the models it can name, and the limits the service imposes.

## The model blocks

`experiments/experiments.toml` declares one `[model.<name>]` block per hosted model. Each extends the `service`
layer (`INFERENCE_SOURCE=service`, `INFERENCE_NODES=0`) and sets the provider to `swissai`:

| Block | Served model | Keys | Requests per key at once |
|---|---|---|---|
| `glm53swissai` | `CSCS-Inference/zai-org/GLM-5.3` | `SWISSAI_RESEARCH_API_KEY*` | 10 |
| `oss120bswissai` | `RCP-AIaaS/openai/gpt-oss-120b` | `SWISSAI_RESEARCH_API_KEY*` | 10 |
| `qwen38swissai` | `SwissAI-Research/Qwen/Qwen3.8-27B` | `SWISSAI_RESEARCH_API_KEY*` | 10 |
| `glm53flashswissai` | `RCP-AIaaS/zai-org/GLM-5.3-Flash` | `SWISSAI_RESEARCH_API_KEY*` | 40 |
| `kimik31swissai` | `RCP-AIaaS/moonshotai/Kimi-K3.1-Pro` | `SWISSAI_RESEARCH_API_KEY*` | 40 |
| `kimik31mxfp4swissai` | `RCP-AIaaS/moonshotai/Kimi-K3.1-Pro-mxfp4` | keys 1-5 only | 16 |

The table copies the blocks; if the two disagree, the blocks win.

## What a launch needs

`hpcagent_bench/cluster/inference_service.py` (`REQUIRED`) refuses a service setup unless all of these are set:

| Variable | Set by | Value |
|---|---|---|
| `INFERENCE_SERVICE_PROVIDER` | model block | `swissai` |
| `INFERENCE_SERVICE_MODEL` | model block | the served model name |
| `INFERENCE_SERVICE_TIER` | model block | `research` |
| `INFERENCE_SERVICE_API` | model block | `openai` |
| `INFERENCE_SERVICE_AUTH` | `service` layer | `bearer` |
| `INFERENCE_SERVICE_KEY_ENV` | model block | the variables that hold the keys (below) |
| `INFERENCE_SERVICE_BASE_URL` | **the setup's env file** | the service's `/v1` URL |

The base URL is a site value, so no block in the repository sets it. Add it to the rendered env file of each
service setup (`experiments/.env.<setup>`, which git ignores) before the launch:

```bash
echo 'INFERENCE_SERVICE_BASE_URL=<service /v1 URL>' >>experiments/.env.<setup>
```

A setup without it stops right after its prepare step with `a service setup must set INFERENCE_SERVICE_BASE_URL`,
and its nodes sit idle until the line is requeued (job 790812, 12-09).

## Keys

The keys live only in the launching environment, never in a file of the repository: source the owner-only key file
in the shell that submits the job. `INFERENCE_SERVICE_KEY_ENV` names the variables, not the keys:

- `SWISSAI_RESEARCH_API_KEY*` takes every set variable named `SWISSAI_RESEARCH_API_KEY` or
  `SWISSAI_RESEARCH_API_KEY_<n>`, one proxy slot per distinct key (`expand_key_env`).
- A comma-separated list pins the slots. `kimik31mxfp4swissai` lists keys 1 to 5, because key 0 belongs to a
  person, not to the study.
- `INFERENCE_SERVICE_KEY_PARALLEL` caps the requests one key has in flight. The agents of a node share the slots
  evenly.

## Rate limits

The service limits the account, not the key: the 429 limit (15 requests per minute on `CSCS-Inference`, job 774025)
is shared by every key and every model on the account. Two jobs on the same keys therefore slow each other down,
whatever the key split. Job 775744 ran 80 Kimi agents on five keys, 16 per key, without one 429 (1065 requests in
89 min) on `RCP-AIaaS`, the provider that serves several times the turns per hour of `CSCS-Inference`. When a job
runs two hosted models at once, give each model its own keys (for example `_0,_1` and `_2,_3`) so that neither
waits on the other's leases.

## Checks before a long run

1. Render the setup and confirm the seven variables above are set; print the names, never the values.
2. Run `submit.sh` without `--submit` first; the dry run validates the service block without starting agents.
3. In the first minutes of the run, check the agent logs for 429 and authentication errors, filtering out any line
   that echoes a key.
