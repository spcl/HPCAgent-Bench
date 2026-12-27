# Swiss AI research service (hosted inference)

The Swiss AI research service is a hosted, OpenAI-compatible endpoint. A setup that uses it runs no inference node:
its agents reach the service through one LiteLLM proxy per node, and the job asks Slurm only for agent and judge
nodes. This page covers what such a setup needs, the models it can name, and the limits the service imposes.

## The model blocks

`experiments.yaml` declares one `model.<name>` block per hosted model. Each extends the `service`
layer (`INFERENCE_SOURCE=service`, `INFERENCE_NODES=0`) and sets the provider to `swissai`:

| Block | Served model | Keys | Requests per key at once |
|---|---|---|---|
| `oss120bswissai` | `RCP-AIaaS/openai/gpt-oss-120b` | `SWISSAI_RESEARCH_API_KEY*` | 10 |
| `qwen38swissai` | `SwissAI-Research/Qwen/Qwen3.8-27B` | `SWISSAI_RESEARCH_API_KEY*` | 10 |
| `kimik31swissai` | `RCP-AIaaS/moonshotai/Kimi-K3.1-Pro` | `SWISSAI_RESEARCH_API_KEY*` | 40 |
| `kimik31mxfp4swissai` | `RCP-AIaaS/moonshotai/Kimi-K3.1-Pro-mxfp4` | keys 1-5 only | 16 |

The table copies the blocks; if the two disagree, the blocks win.

## What a launch needs

The model block in the site's `experiments.yaml` holds the whole service, its address included:

| Key | Value |
|---|---|
| `inference.service.provider`, `inference.service.tier` | `swissai`, `research`: what `inference.json` records |
| `inference.service.base_url` | the service's `/v1` URL, a site value that this repository does not know |
| `inference.service.model` | the served model name |
| `inference.service.api`, `inference.service.auth` | `openai`, `bearer` (the default) |
| `inference.service.key_env` | the variables that hold the keys (below) |
| `agent.effort_ladder` | the efforts the service takes for this model, lowest first: `[low, medium, high, max]` for Kimi K3.1, which refuses `xhigh` |

`submit.sh` resolves the service as the job will. A dry run ends with one `refusing to submit: <setup>: ...` line for each
setup whose address or key is missing, by variable name. A line appended to a staged `.env.<setup>` is lost at the next
staging, so the address belongs in the model block.

## Keys

The keys live only in the launching environment, never in a file of the repository. Source the owner-only key file in the
shell that submits the job (`set -a; . FILE; set +a`), or export `INFERENCE_SERVICE_KEYS_FILE=FILE` (mode 400 or 600,
`NAME=key` lines, outside the checkout and the site folder, which a judge mounts beside the code it grades).
`inference.service.key_env` names the variables, not the keys:

- `SWISSAI_RESEARCH_API_KEY*` takes every set variable named `SWISSAI_RESEARCH_API_KEY` or
  `SWISSAI_RESEARCH_API_KEY_<n>`, one proxy slot per distinct key (`expand_key_env`).
- A comma-separated list pins the slots. `kimik31mxfp4swissai` lists keys 1 to 5, because key 0 belongs to a
  person, not to the study.

### Keys and limits

An episode holds one key at a time and starts on the one with the fewest running episodes. Two keys of `config.yaml` cap how
many episodes a key serves at once, and an episode waits while every key is at a cap:

- `inference.service.key_parallel` counts over every setup, node and job of yours, through lock files in
  `$SCRATCH/.hpcagent-bench/key-leases`. **A key with a rate limit needs this one.** Setups of one job that name the same
  keys share the count, so two Kimi setups in one job stay under the same limit as one.
- `inference.service.key_agents` counts the episodes of one setup over all its nodes.

An episode has one request in flight, and a packet's subagents add theirs. `submit.sh` says when the setups of a launch start
more agents at once than their keys serve, because the others hold their nodes and wait.

What an episode does when its key fails:

| Answer | The key | The episode |
|---|---|---|
| 429, 5xx, no connection | rests for 30 s, doubling to 10 min | goes on with another key, or with this one after the rest |
| 401, 402, 403 | rests for 5 min, and is out for the run once it then refuses another episode | the same, but waits 5 min after a second refusal in a row |
| nothing for 6 h, or no key left | | ends, recorded as `infra` and owed |
| three refusals in a row | | the same, and one of its attempts is spent: its session may hold what the service refuses |

Only the last of these costs the episode an attempt. Neither the wait nor the request that went unanswered, with all its retries,
counts against its time limit.

## Rate limits

The service limits the account, not the key: the 429 limit (15 requests per minute on `CSCS-Inference`, job 774025)
is shared by every key and every model on the account. Two jobs on the same keys therefore slow each other down,
whatever the key split. Job 775744 ran 80 Kimi agents on five keys, 16 per key, without one 429 (1065 requests in
89 min) on `RCP-AIaaS`, the provider that serves several times the turns per hour of `CSCS-Inference`. When a job
runs two hosted models at once, give each model its own keys (for example `_0,_1` and `_2,_3`) so that neither
waits on the other's leases.

## Checks before a long run

1. Run `submit.sh` without `--submit` first, in the shell that holds the keys: it resolves the service and its keys.
   The job itself then asks for the model list and one short reply per key, before it starts an agent.
2. In the first minutes of the run, look at `<run dir>/key-slots`: `<variable>.refused` names a key that is
   out, `<variable>.doubted` one that refused an episode, and `<variable>.resting` one that rests. `inference.json` lists the keys the launch check accepted.
