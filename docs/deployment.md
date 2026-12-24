# Deployment

citetrail runs as a macOS LaunchAgent so it stays up for Synapse and citelab. launchd starts it at login, restarts it after a crash, and runs a pinned release, not the moving checkout. The wrapper and plist are in `deploy/launchd/`.

The launchd steps below have not been run on the live machine yet. The wrapper itself was tested on a scratch port.

## Layout

- `~/cite-live/citetrail/releases/<sha>/`: a git worktree pinned to one commit, with its own `.venv`.
- `~/cite-live/citetrail/current`: a symlink to the live release.
- `~/cite-live/citetrail/run.sh` and `config.yaml`: the wrapper and the config. The config sets `bundle` to an absolute path in the data dir.
- `~/citetrail-data/`: the documents and the bundle. It lives outside every release and must survive upgrades.
- `~/Library/Logs/cite/`: `citetrail.log` (rotated at each start, 5 kept) and `restarts.log`.
- Port 8720 on 127.0.0.1 with mTLS. Token and key files are read by path and must be mode 600. The plist holds no secret.

## What the wrapper does

1. Checks the release exists, the secret files are mode 600, the two tokens differ and port 8720 is free.
2. Waits up to 60 s for Ollama and checks that `gpt-oss:20b` and `nomic-embed-text` are pulled.
3. Starts the server and waits for `/readyz` over mTLS (up to 240 s).
4. Appends one line to `restarts.log`: time, ready or NOT-READY, build, port and `index_version`.
5. Forwards TERM to the server, so a stop is clean.

A permanent fault (missing file, wrong mode, model not pulled) exits 0 and launchd stops. A transient fault (Ollama down, port busy) exits non-zero and launchd retries after 30 s.

## Install

1. Cut a release: `git worktree add --detach ~/cite-live/citetrail/releases/<sha> <sha>`, then `uv sync --frozen` inside it.
2. Point `current` at it: `ln -sfn ~/cite-live/citetrail/releases/<sha> ~/cite-live/citetrail/current`.
3. Copy `deploy/launchd/run.sh` to `~/cite-live/citetrail/run.sh` (mode 700). Copy `config.yaml` there and set `bundle` to `/Users/<you>/citetrail-data/bundle`.
4. Install the plist with your home directory filled in (launchd does not expand `$HOME`): `sed "s|__HOME__|$HOME|g" deploy/launchd/com.cite.citetrail.plist > ~/Library/LaunchAgents/com.cite.citetrail.plist`.
5. Stop any citetrail already on 8720, then run `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.cite.citetrail.plist`.
6. Check `restarts.log` for a `ready` line and `/v1/capabilities` for the expected `index_version`.

## Restart and upgrade

A planned restart needs a Synapse GO and a row in `compute.md`. Tell citelab the start and end times.

- Same release: `launchctl kickstart -k gui/$(id -u)/com.cite.citetrail`.
- New release: back up `~/citetrail-data`, cut the release, repoint `current`, then kickstart.
- Plist change: `launchctl bootout` then `launchctl bootstrap`. A kickstart does not reread the plist.
- Rollback: repoint `current` to the previous release and kickstart. This rolls back code only, not data.

After every restart, `index_version` must be unchanged unless the corpus changed.

## Crashes and limits

- A crash restarts the server with no GO. The restart still writes a line to `restarts.log`.
- A LaunchAgent runs only while you are logged in. After a reboot nothing runs until login.
- launchd manages only port 8720. Scratch instances (8741, 8742, 8750 to 8799) are never started by launchd.
- Keep the purge and write tokens out of the plist. Purge stays off until the host creates a purge token.
