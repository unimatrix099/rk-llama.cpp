# Working conventions, board access and gotchas (RK3588)

From the assistant's notes (2026-08 to 2026-10). These are the rules the previous sessions followed. They are not enforced by the repo. Complements the gotchas section of `README.md`.

## Conventions

- **Measure before building.** A standalone probe with explicit go/no-go thresholds gates every change. Write a research-doc section, then probe, then plan, then TDD, then board validation, then record the results.
- **Exactness.** TDD against element-exact scalar references. Validation is bit-identical perplexity versus the previous build, with KLD against CPU logits where needed. Fused float ops need an `asm("" : "+w"(p))` barrier because GCC contracts `vmulq`+`vaddq` into an FMA.
- **Document every attempt**, including failures, so dead ends stay closed (`RKNPU2-optimization-notes.md` and the decode-research sections).
- **Approvals.** The llama.cpp fork's `AGENTS.md` says never commit or push without explicit human approval; the user writes commit messages and PR text. Pushes to the user's own fork were acknowledged (2026-10-07); force-pushing `main` and anything to upstream always needs a fresh OK. Never push or open PRs to upstream projects.
- **Commit identity.** Commit as `unimatrix099 <unimatrix099@github.com>`. Set it repo-locally (`git config user.name unimatrix099`, `git config user.email unimatrix099@github.com`) before committing. Never let a profile/work address into a commit or reflog. **Check this on every new clone**: the global git config on the old machine used a different identity.
- Commits from sessions carry a `Co-Authored-By: Claude ...` trailer.

## Board (Orange Pi 5 Ultra, RK3588, 16 GB)

- `pi@192.168.0.178`. Credentials are not recorded here. Key-based SSH must be re-installed on every new machine: `ssh-keygen`, `ssh-keyscan` into known_hosts, then append the public key to the board's `authorized_keys` with a pty-driven password helper (no sshpass or root in the container).
- "No route to host" for 192.168.0.x means the sandbox firewall; the user restarts the sandbox without it. huggingface.co is blocked from the container but reachable from the board, so download there.
- Always `ulimit -n 65536` before NPU work. Clock pinning is lost on reboot: `echo <pw> | sudo -S -p "" bash ~/rk3588-scripts/fix_freq_rk3588.sh`, then check `scaling_governor` is `userspace`. Reset to `schedutil` afterwards.
- The kernel is `6.1.115-vendor-rk35xx`. The board was reflashed on 2026-09-24. Disk was 91% full on 10-02, so ERNIE, the Bonsai v1 demo and several models were deleted.
- Run long benchmarks with `ssh -f ... 'nohup ... &'` and poll the log; plain `&` hangs the SSH session.
- `llama-cli` busy-spins on EOF stdin: use `llama-bench` or `llama-server`.
- Never `taskset` a two-model process onto 4 cores (2.6x cost). Pin the MTP server with `taskset -c 4-7`.
- Killing a bench with `pkill` leaves its chained shell running and holding NPU memory ("Failed to allocate tensor memory" / "IOVA"). Kill the bash pid and wait ~20 s.
- Never let the CPU write into an rknn DMA buffer (C) and reuse it: dirty cache lines are written back over the NPU's next output (intermittent garbage). Combine results in host memory.
- The RKNN driver converts a non-native runtime B matrix at `rknn_matmul_set_io_mem`, so re-bind after writing it.
- Perf: `perf record -e cycles:u -D 12000` works without sudo. Rebuilt binaries swing +-5%, so use a same-binary env-var A/B and pin code alignment (`-falign-*=64`).

## Container and tooling

- The tool shell is zsh: unquoted variables are not word-split. Use bash scripts for multi-variable configs.
- `pkill -f <pattern>` kills the calling shell when the pattern is in its own command text (exit 144). Use `pkill -x`, anchored patterns (`^bash`), or the `serve[r].py` regex trick, and write a script in one call and start it in another.
- Project hooks (the autoresearch plugin) block `rm -rf`, `.venv` in command text, and reads of `*.log` files. Use `.txt` for scratch output.
- `grep` is ugrep in the container; use `/bin/grep -E` for braces.
- The scratchpad can vanish mid-session; keep probe scripts in the repo or on the board.
- `~/.gitconfig` may be read-only. The GitHub push workaround is `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push origin <branch>`. `gh` logs out when the container is recreated; log in as unimatrix099 with the `workflow` scope.
- The autoresearch skill (`uditgoenka/autoresearch` v2.2.2, commit 050e30d) was installed project-level into `.claude/{skills,commands}` and kept out of git via `.git/info/exclude`. Its loop logs go to a git-ignored `autoresearch/` folder.
- Dev machine history: first an aarch64 2-core container (compile and link only), then from 2026-10-07 an x86_64 32-core box with no NEON locally (`check-prep` runs on the board).

## Upstream-reporting rule

Do not file AI-written issues or PRs upstream. Candidate upstream topics (the split-KV FA divergence, the `llama-kv-cache` `seq_rm` fix, the centroid drafter, GQA-grouped FA) were identified but **not reported**; that is the user's call.
