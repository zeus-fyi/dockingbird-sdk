---
title: Container vs host capabilities and local services
summary: What a Linux Dockingbird container can and cannot do compared to your host OS, how to reach localhost servers via host.docker.internal, how to use Apple Silicon GPUs and local models, and how containers call host programs with bus_request.
audience: daily
commands:
  - connect --folder
  - connect --service
  - connect --database
  - connect --browser
  - connect --github
  - connect --mcp
  - serve
  - serve --all
  - serve --unit
  - egress
---

> Part of the Dockingbird customer docs. The index for agents is [llms.txt](../../llms.txt).

# Container vs host capabilities and local services

Every Dockingbird agent runs inside an isolated Linux (`arm64`) Docker container with a read-only root filesystem, its own copy of your branch at `/work/<repo-name>`, and no direct access to your Mac or Linux host environment. When something works on your local OS but fails inside a container, use the capability table below to pick the exact Dockingbird bridge.

## Container vs host OS capability matrix

| Host OS capability | Works directly in container? | How to grant or bridge it in Dockingbird |
|---|---|---|
| Files in your home directory (datasets, PDFs, local folders) | No (only `/work/<repo>` is mounted; your home directory is never mounted) | `dockingbird connect NAME --folder PATH`, then list `connections = ["NAME"]` in an added config; add `[folders] NAME = "write"` for write access ([connections](connections.md)) |
| Small UTF-8 text inputs (<= 1 MiB, max 16 files) | Via CLI/bus attachments | Pass `--file PATH` on `start`/`send`, or use `bus_artifact_put` (up to 262 KiB) |
| Localhost HTTP API or dev server on the host | Not via `127.0.0.1` | Call `http://host.docker.internal:PORT` with `--egress full`, or wrap it in `connect --service` + `serve` to keep `allowlist`/`models` egress |
| Local PostgreSQL database | Not via `127.0.0.1` without `full` egress | `dockingbird connect NAME --database postgres://ROLE@HOST:PORT/DB --password` (read-only by default; add `--writes` for `db.execute`, or attach `uses = ["db"]` to a `--service`) ([databases](databases.md)) |
| Apple Silicon Metal GPU / local MLX scripts | No (Linux Docker containers have no Metal GPU) | For local LLM inference, set `local_model` via Docker Model Runner; for custom MLX/GPU jobs, expose a host script with `connect --service` + `dockingbird serve` |
| macOS commands, apps, Keychain, `osascript`, GUI automation | No (the container runs Linux, so macOS commands cannot run inside it) | Expose the specific narrow action as a host program via `connect --service` + `dockingbird serve` |
| Your authenticated Chrome, Firefox, or Safari | No (container has no host logins) | `dockingbird connect NAME --browser chrome\|firefox\|safari` + `dockingbird serve NAME` (Mac only); for an isolated browser with no logins, set `browser = "chrome"` in an added config ([mcp-and-services](mcp-and-services.md)) |
| GitHub `git fetch` / `git push` / pull requests | No host `~/.ssh` or `gh` credentials | `dockingbird connect NAME --github OWNER/REPO` from inside the repo checkout, then list it in an added config's `connections` ([github](github.md)) |
| `apt-get` / root package installs | No (containers run non-root with read-only rootfs) | Install user-space packages via `uv`, `pip`, `npm`, `go install`, or declare runtimes in `mise.toml` ([toolchains](toolchains.md)) |
| External HTTP MCP servers | Only when connected | `dockingbird connect NAME --mcp https://...` (for swarm roles) ([mcp-and-services](mcp-and-services.md#an-mcp-server-by-url)) |

Only configs registered with `dockingbird config add` (never repo `.dockingbird/*.toml` files) may declare `connections`, `browser = "chrome"`, or `local_model`.

## Reaching a localhost HTTP API or server on your host

Inside a Dockingbird container, `127.0.0.1` and `localhost` point to the **container itself**, not your Mac or Linux host.

1. **Use the host alias, not `localhost`:**
   - On **macOS (Docker Desktop)**, containers reach host services at `http://host.docker.internal:<PORT>`.
   - On **Linux (Docker Engine)**, use the Docker bridge gateway IP (or add `--add-host` / bind the service to the bridge interface) and ensure host firewall rules allow traffic from the container bridge.
2. **Check the host server's bind address:** If your local server listens only on a specific interface, confirm Docker Desktop forwards `host.docker.internal:<PORT>` to it (most macOS services listening on `127.0.0.1` or `0.0.0.0` are reachable via `host.docker.internal`; on Linux, bind to the Docker bridge IP or `0.0.0.0`).
3. **Check egress mode (`407` proxy refusal):**
   - Under `--egress full` (the default), there is no proxy and containers can reach `http://host.docker.internal:<PORT>` directly.
   - Under `--egress allowlist` or `--egress models`, Dockingbird's egress proxy **refuses every private and loopback address with HTTP `407`**, including `host.docker.internal`, LAN IPs, and other containers — even if you put the hostname in `allow`.
   - If you need strict egress (`allowlist` or `models`) **and** access to a local host API, do not call it over direct TCP. Instead, wrap the specific API call in a host service via `dockingbird connect NAME --service FILE` + `dockingbird serve NAME`.

```bash
# Direct access to a local HTTP API on macOS (requires full egress)
dockingbird start --egress full "Query http://host.docker.internal:8080/health and report the JSON."
```

## Apple Silicon GPU, Metal, and local MLX models

Linux containers inside Docker Desktop cannot access Apple Silicon Metal GPUs directly. Dockingbird provides two supported paths depending on what the agent needs:

1. **Local LLM inference (`local_model`):** Add `local_model = "<model-tag>"` to an **added** config (`dockingbird config add`). Dockingbird routes the model through Docker Desktop's Model Runner on the Mac at `http://model-runner.docker.internal`, which runs natively on Apple Silicon GPU and is admitted even under `models` or `allowlist` egress.
2. **Custom MLX, PyTorch, OCR, or GPU scripts on the host:** Write a small non-symlink host wrapper script that runs your MLX or GPU job on the Mac, declare its allowed arguments in a service TOML file, register it with `dockingbird connect gpu-job --service ./gpu-job.toml`, and run `dockingbird serve gpu-job` (or `dockingbird serve --all`). The agent invokes it via `bus_request` without ever touching host credentials or leaving the container sandbox.

## Calling a host service from inside a container with `bus_request`

To let a container agent run a host program or script safely:

1. **Create an added config** with `tools = "default"` or `tools = "full"` (the default `bus` tool set does not include `bus_connections` or `bus_request`) and `connections = ["convert"]`.
2. **Keep `dockingbird serve` running on the host:** Run `dockingbird serve convert`, `dockingbird serve --all`, or install the background launchd/systemd unit printed by `dockingbird serve --unit`. If `serve` is not running, container `bus_request` calls stay queued waiting until you start `serve`.
3. **Avoid symlinks for `program`:** `dockingbird serve` refuses a `program` path that is a symlink (such as `.venv/bin/python`, which fails with `program-missing`) or writable by others. Wrap virtualenv commands in a regular owner-only executable shell script (`chmod 700`). Remember that the host program runs with a scrubbed environment (`PATH`, `HOME`, `LANG`, `TMPDIR`, `DOCKINGBIRD_SERVICE_OUTPUT`, plus `PG*` if `uses` names a database).
4. **How the agent invokes it inside the container:**
   - Call `bus_connections` to get the session's `grant_id`, `connection_id`, allowed `operations`, and `resource` alias (`"run"`).
   - Call `bus_request` with `operation: "service.run"` and `resource: "run"`:

     ```json
     {
       "grant_id": "<grant-uuid-from-bus_connections>",
       "connection_id": "<connection-uuid-from-bus_connections>",
       "operation": "service.run",
       "resource": "run",
       "parameters": {
         "pages": 50,
         "mode": "fast"
       }
     }
     ```

   - Poll `bus_request_status` with the returned `job_id` until `state` is `"succeeded"` (or `"failed"` / `"refused"`).
   - Read the host program's output files plus `stdout.txt` and `stderr.txt` (up to 64 MiB and 10,000 entries) in the agent's log folder under `log/connections/<job_id>/`.

See [MCP servers, services and browsers](mcp-and-services.md) for the full service TOML schema, `[call]` Python entrypoints, and `serve --unit` setup, and [connections](connections.md) for granting and revoking access.
