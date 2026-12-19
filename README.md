# btcpuzzle.info client v2

Official pool client for [btcpuzzle.info](https://btcpuzzle.info). It is written from scratch in Rust and licensed under GPLv3.

- **Range puzzles** run on NVIDIA (CUDA or OpenCL), AMD and Intel (OpenCL) GPUs, on the GPU of Apple silicon Macs (M1 to M4, OpenCL) and on the CPU. Several GPUs can work at once.
- **Kangaroo puzzles** run on the same devices. The pool chooses the mode per puzzle, so there is nothing to set.
- **Upgrading from v1** needs no changes: v1 `pool.conf` files, environment variables, command-line flags and Docker start commands keep working (see [Upgrading from v1](#upgrading-from-v1)).

Measured speeds (`btcpuzzle benchmark`, and `--kangaroo` for kangaroo steps):

| Device | Backend | Range | Kangaroo |
|---|---|---|---|
| NVIDIA RTX 3090 | CUDA | 2.2 Gkey/s | 3.4 Gstep/s |
| NVIDIA RTX 4080 (320 W limit) | CUDA | 3.8 Gkey/s | 5.3 Gstep/s |
| NVIDIA RTX 4090 (450 W limit) | CUDA | 5.1 Gkey/s | 7.5 Gstep/s |
| NVIDIA RTX 5080 (290 W limit) | CUDA | 4.25 Gkey/s | 5.6 Gstep/s |
| NVIDIA RTX 5090 (500 W limit) | CUDA | 7.77 Gkey/s | 10.1 Gstep/s |
| NVIDIA RTX 3090 | OpenCL | 2.0 Gkey/s | 2.2 Gstep/s |
| Apple M2 Pro, 19-core GPU | OpenCL | 233 Mkey/s | 234 Mstep/s |
| AMD Ryzen 9 9950X3D, 32 threads | CPU | 108 Mkey/s | not measured |
| Apple M2 Pro, 12 cores | CPU | 20 Mkey/s | 73 Mstep/s |

## Quick start

1. Download the release for your system and unpack it.
2. Run `btcpuzzle` (on Windows, `btcpuzzle.exe`). On a Mac, see [macOS](#macos) first.
3. On the first run it asks for your **miner token** (from your btcpuzzle.info dashboard; the input is hidden) and a puzzle number, then writes `pool.conf`.

That's all. To change settings later, edit `pool.conf`; [pool.conf.example](pool.conf.example) explains every option. Puzzle **38** is the test pool: use it to check a new setup, including notifications and key encryption.

## Commands

| Command | What it does |
|---|---|
| `btcpuzzle` | Work on the pool |
| `btcpuzzle selftest` | Check that every selected device finds known keys (`--bits 28` sets the test size) |
| `btcpuzzle benchmark` | Measure the speed (`--kangaroo` for kangaroo steps, `--seconds 15` per device) |
| `btcpuzzle devices` | List the usable devices and their numbers |

Useful options: `--puzzle 38`, `--token <token>`, `--worker rig1`, `--devices 1` (alias `--gpu-index 1`), `--gpu-mode shared`, `--backend cpu`, `--threads 8`, `--custom-range 2D`, `--config other.conf`, `--plain`.

Settings are read in this order, later ones win: `pool.conf`, environment variables, command-line options.

### Status panel

In a terminal the client shows a live panel at the bottom of the window: puzzle and target, total speed with a speed graph (average and peak), a progress bar with ETA for every device, and the session totals. Log messages scroll above it. Without a terminal (`docker run` without `-t`, a pipe, a service) it prints a one-line status every 30 seconds instead. `--plain` (or `BTCPUZZLE_PLAIN=1`) forces that plain output; `NO_COLOR=1` turns colors off.

### Resuming a range

Progress of the current range is saved about every two minutes in `ranges/`. After a stop, a crash or a reboot, the client continues the same range from the last save, with the proof keys it already found, and flags it when it is done. A save belongs to the range, not to a worker: every worker of the same puzzle first finishes the saved ranges, so a changed worker name or number of GPUs loses nothing. This works in untrusted computer mode too. Use only one btcpuzzle process with a given working directory and its ranges/ folder at a time. Multiple GPUs are managed by that single process; do not run concurrent client instances sharing the same ranges/ folder.

### Several GPUs

By default every dedicated GPU is used (an integrated GPU only when you choose it by number or it is the only one). `btcpuzzle devices` shows their numbers; pick some with `devices=0,2` (or the v1 setting `gpu_index=1`).

- `gpu_mode=separate` (default): every GPU is its own worker (`rig1g0`, `rig1g1`, ...) and scans its own range.
- `gpu_mode=shared`: all GPUs scan one range together, as one worker. Faster cards take more of it. If one card fails, the others finish its part.

With a single GPU the worker name is used as it is.

### Worker names

1 to 16 letters or digits. Other characters are removed, with a warning. An empty name is replaced by a random one (`worker123456`, or `cloud123456` with `CLOUDSEARCH_MODE=true`), kept in `worker.name` so that it survives restarts.

### Custom range

`custom_range` limits the ranges you get: `none`, a hex prefix such as `2D`, or `start:end` such as `3400000:38FFFFF`. To ask for one exact range, give the same id twice (`2832ED7:2832ED7`): a single id of full range-id length is ignored by the pool, as in v1. When nothing is free in your window, the pool hands out a range elsewhere (as in v1).

## When a key is found

Range mode:

- The key is written to a new file `WINNER_<first 8 characters of the address>.txt` in the working directory. If that file exists, `_2`, `_3`, ... are used: an earlier winner file is never overwritten. If the file cannot be written, the client says so loudly; copy the key from the screen.
- It is shown on the screen. It never goes to the log file.
- Telegram and the webhook (if set) are notified. Each delivery is retried every 5 seconds until it succeeds or the client is stopped.
- With `save_key=true` the **encrypted** key is also stored on your btcpuzzle.info account (Found Keys page).

Kangaroo mode: the key is never computed on your computer. Your device sends distinguished points; the pool operator solves the collision offline. See [Kangaroo puzzles](#kangaroo-puzzles).

**Do not spend a found key through the public mempool.** Spending reveals the public key, and bots can then solve a puzzle-sized range in seconds and replace your transaction. Use a direct-to-miner (private) transaction service.

### Untrusted computer mode (RSA)

Set `public_key` to an RSA public key, and a found key is encrypted on the worker before it is shown, saved or sent. Only your RSA private key can decrypt it, so a rented or shared machine never holds the plain key. The range id is also partly hidden in the output.

Create a key pair on your own computer and keep `private.pem` safe. Without it, an encrypted key cannot be recovered by anyone:

```
openssl genrsa -out private.pem 4096
openssl rsa -in private.pem -pubout -out public.pem
```

Put `public.pem` on one line in `pool.conf`, with its line breaks replaced by `|` (or `@`):

```
public_key=-----BEGIN PUBLIC KEY-----|MIICIjANBgkq...|...|-----END PUBLIC KEY-----
```

To decrypt a found key, put the base64 text from the winner file, Telegram or the Found Keys page into `key.b64` and run:

```
openssl base64 -d -A -in key.b64 -out key.bin
openssl pkeyutl -decrypt -inkey private.pem -pkeyopt rsa_padding_mode:oaep -pkeyopt rsa_oaep_md:sha1 -in key.bin
```

The output is the private key in 64 hex characters. The format is the same as v1 (RSA-OAEP with SHA-1, base64), so keys from either client decrypt the same way. Test the whole chain once on puzzle 38 before you rely on it.

- Use at least 2048 bits (4096 recommended). 1024-bit keys (what the v1 instructions suggested) still work, but the client prints a warning: create a new pair when you can.
- The example key from the v1 README must not be used: its private key is public. The client warns about it.
- The key is test-encrypted at start. If encryption ever fails later, the plain key is written only to the local winner file. It is not shown and never sent.

### Notifications

- **Telegram:** set `telegram_token` (from @BotFather) and `telegram_chat_id`. You get a message when a worker starts or stops, when a range is scanned and when a key is found. The key text in the message is the encrypted one in untrusted computer mode, otherwise the plain key: keep the chat private.
- **Webhook (API share):** set `api_share_url`. The client sends an empty `POST` with the data in headers (`Status`, `Targetpuzzle`, `Workername`, `Customrange`, `Securityhash`, and for a found key `HEX`, `PrivateKey`, `Address`, `Encrypted`), the same as v1. Your endpoint answers `true` or `1`. Use `https://` when the key is sent in plain text.

## Kangaroo puzzles

For puzzles whose public key is known, the pool runs a shared kangaroo search. Your device walks kangaroos from bases signed by the pool operator and sends distinguished points (DPs). The pool checks every DP, and the operator solves a collision on an offline computer. The puzzle key never reaches the pool server or your computer. The reward is split as shown at start: 5% operator fee, 5% for the two finders, 90% by work.

- The client verifies the operator's signature on the parameters and on every base, and refuses unsigned work. It prints the operator key fingerprint at start: compare it with the one on btcpuzzle.info. The official one is **`5B53-0434-B750-28C7-ABC4`**.
- Progress is saved in `kangaroo/` (checkpoint, sent-DP journal, unsent DPs). After a restart the client continues the same job, and DPs that could not be sent are sent first.

### Kangaroo settings on NVIDIA GPUs

The client chooses the kangaroo layout of an NVIDIA card by itself. There is nothing to set. The deciding value is the card's *persisting L2 cache*, which the driver reports:

| Card | Persisting L2 | Kangaroos per thread | Threads per SM | L2 kept | Kangaroos |
|---|---|---|---|---|---|
| RTX 30 series (3090: 4 MB) | below 16 MB | 128 | 512 | no | 5.4 M on a 3090 |
| RTX 40 and 50 series (4090: 49 MB, 5090: 60 MB) | 16 MB or more | 12 | 448, and 64 for inversions | yes | 0.69 M on a 4090, 0.91 M on a 5090 |

On the RTX 40 and 50 series the walk is limited by memory, not by the arithmetic. With a herd whose state stays in the L2 cache it runs much faster. There the field inversions run on two separate warps of each block while the other threads walk, so the walk does not wait for them (measured: RTX 4090 about 7.5 instead of 3.8 Gstep/s, RTX 5090 10.1 instead of 5.9). On the RTX 30 series the L2 cache is too small for that, and the large layout stays faster.

To try other values, for example on a card that is not in the table, set these environment variables (each one alone is enough):

| Variable | Values | Default |
|---|---|---|
| `BTCPUZZLE_KANG_GROUP` | `small` (12 per thread) or `large` (128 per thread) | from the persisting L2 size |
| `BTCPUZZLE_KANG_PER_SM` | threads per SM, e.g. `256` | as in the table |
| `BTCPUZZLE_KANG_BLOCK` | threads per block: `128`, `256` or `512` | 512 |
| `BTCPUZZLE_KANG_L2` | `0` turns the L2 cache window off | on with small groups |
| `BTCPUZZLE_KANG_TURBO` | `0`: small groups without the inversion warps (also when `PER_SM` or `BLOCK` is set) | on with small groups |

Compare with `btcpuzzle benchmark --kangaroo`, and run `btcpuzzle selftest` after a change.

## macOS

The macOS package (`btcpuzzle-<version>-macos-arm64.tar.gz`) is for Macs with Apple silicon (M1, M2, M3, M4) and macOS 11 or later. The GPU runs through Apple's OpenCL, which is part of macOS: there is nothing to install. CUDA does not exist on macOS. `btcpuzzle devices` lists the GPU (for example "Apple M2"); `--backend cpu` uses the CPU cores instead.

The package is not notarized by Apple, so macOS blocks it on the first start ("cannot be opened because the developer cannot be verified"). Check the archive first (see [Security notes](#security-notes)), then unpack it in Terminal and clear the download flag:

```
tar -xzf btcpuzzle-<version>-macos-arm64.tar.gz
cd btcpuzzle-<version>-macos-arm64
xattr -d com.apple.quarantine btcpuzzle
./btcpuzzle
```

Keep the Mac from sleeping while it works, for example with `caffeinate -i ./btcpuzzle`.

## Docker

```
docker build -t btcpuzzle .
docker run --gpus all -e USERTOKEN="..." -e PUZZLE=71 btcpuzzle
docker run --gpus all -e USERTOKEN="..." btcpuzzle --puzzle 135 --devices 0,1
docker run --gpus all btcpuzzle selftest
```

> **Using the old client:** the published image `ilkercndk/btcpuzzle:latest` is the v2 client. If you want to keep using the old (v1) client, use the `:v1` tag: `ilkercndk/btcpuzzle:v1`.

- **Environment variables**, the same as the v1 image: `PUZZLE`, `USERTOKEN`, `WORKERNAME`, `APISHARE`, `PUBKEY`, `TELEGRAM_TOKEN`, `TELEGRAM_CHATID`, `CUSTOM_RANGE`, `SAVE_KEY` and `CLOUDSEARCH_MODE`. New in v2: `GPU_MODE`, `DEVICES` (or `GPU_INDEX`), `BACKEND`, `CPU_THREADS` and `API_URL`. Arguments after the image name go to the client and override them.
- **One container drives every GPU** it sees. Each GPU reports as its own worker (`WORKERNAME` plus `g0`, `g1`, ...); v1 started one process per GPU. `GPU_MODE=shared` makes all GPUs work on one range instead.
- **Keep `/data`** (the working directory) across restarts, with a volume (`-v btcpuzzle-data:/data`) or the instance disk on vast.ai. It holds the range and kangaroo progress, the winner files and the generated worker name (`worker.name`), so a restarted container continues its work. A `pool.conf` placed there is read as well.
- **Stopping.** On `docker stop` the client saves its checkpoint first, then sends the last DPs. It needs only a few seconds; `docker stop -t 30` leaves extra room on slow disks.
- **NVIDIA only.** The image needs the NVIDIA container toolkit (`--gpus all`; vast.ai provides it). The CUDA kernel is built into the image, so range and kangaroo puzzles both run through CUDA; OpenCL is only a fallback.

## Upgrading from v1

| v1 | v2 |
|---|---|
| `pool.conf` | Read as it is. The switches `untrusted_computer`, `telegram_share` and `api_share` are ignored: a feature is on when its values are set (a `public_key`, both Telegram values, an `api_share_url`). Clear `api_share_url` to turn the webhook off. |
| `btcpuzzle -puzzle 71 -token T -worker W` | Works. All v1 flags are accepted: `-gpuId`, `-pubkey`, `-apishare`, `-telegramtoken`, `-telegramchatid`, `-customrange`, `-savekey`, `-gpu`, `-g`, `-l`. The v2 form is `--puzzle 71 --token T --worker W`. |
| Docker on-start `bash /app/btcpuzzle.sh` (Cloud Search, vast.ai templates) | Works. The image keeps `/app/btcpuzzle.sh` and `/app/btcpuzzle`. |
| `APISHARE=false` | Means "no webhook", as in v1. |
| One process per GPU, workers `name_0`, `name_1` | One process for all GPUs, workers `nameg0`, `nameg1` (`gpu_mode=separate`, one range per GPU as before). |
| 1024-bit RSA keys | Still accepted, with a warning. |

## Security notes

- `pool.conf` contains your miner token (and your Telegram bot token, if set). Keep it private. On Linux and macOS the setup wizard writes it readable by you only.
- `api_url` must use `https://`; plain `http://` is accepted only for `localhost` / `127.0.0.1` test pools. Redirects are not followed, so the miner token never goes to another server.
- Without `public_key`, a found key is stored in plain text in the winner file and sent in plain text to Telegram and the webhook. On a machine you do not fully control, always set `public_key`.
- Download the client only from btcpuzzle.info or this repository, check the file against `SHA256SUMS.txt`, and compare the operator key fingerprint printed at start.
- Official releases also contain `SHA256SUMS.txt.minisig`, a [minisign](https://jedisct1.github.io/minisign/) signature of the checksum file. Check it, then the archive:

  ```
  minisign -Vm SHA256SUMS.txt -P RWQKmbP3AC+1IGbzvf+7JDKWBNpxusGpSyK6xNeGludg0C86BWlg3qQN
  sha256sum -c SHA256SUMS.txt                          (Linux)
  shasum -a 256 -c SHA256SUMS.txt                      (macOS)
  Get-FileHash <archive> -Algorithm SHA256             (Windows: compare with SHA256SUMS.txt)
  ```

  Do not use an archive if either check fails.

**Release public key:** `RWQKmbP3AC+1IGbzvf+7JDKWBNpxusGpSyK6xNeGludg0C86BWlg3qQN`. The same key is published on btcpuzzle.info ("How to start" page). The release-signing key is separate from the kangaroo operator key; its private key is password-protected and kept offline by the maintainer, and the operator seed is never used for releases.

## Building

```
cargo build --release
cargo test --workspace
```

The binary is `target/release/btcpuzzle`.

**Release packages.** `scripts/package.ps1 -Target windows|linux|all` builds `dist/btcpuzzle-<version>-windows-x64.zip` and `dist/btcpuzzle-<version>-linux-x64.tar.gz` (Linux inside Docker, CUDA 12.8). On a Mac, `scripts/package.ps1 -Target macos` (PowerShell 7, `brew install powershell`) builds `dist/btcpuzzle-<version>-macos-arm64.tar.gz` for Apple silicon, without CUDA. Each package comes with README, LICENSE, `pool.conf.example` and `SHA256SUMS.txt`. Official builds set `BTCPUZZLE_BUILD_HASH` at compile time (for Docker: `docker build --build-arg BTCPUZZLE_BUILD_HASH=...`); without it the client says "Unofficial build".

Official releases are made with `scripts/release.ps1` (see [Official releases](#official-releases)). It refuses `BTCPUZZLE_OPERATOR_KEY`, creates one checksum file for both archives, signs it with the release key and verifies the signature.

**Operator key (kangaroo puzzles).** The client verifies the pool's kangaroo parameters and job bases against the operator's Ed25519 public key in [`crates/client/operator.pub`](crates/client/operator.pub), fingerprint **`5B53-0434-B750-28C7-ABC4`**. A client that shows another one is not an official build. `BTCPUZZLE_OPERATOR_KEY` at compile time replaces the key, for tests against a test pool only; `package.ps1` warns that such packages are not official. The operator created the key once on an offline computer, with a separate tool that is not part of this repository.

**CUDA kernel.** If `nvcc` is available, the build compiles the GPU kernel into a fat binary and embeds it. Users then need only the NVIDIA driver, not the CUDA toolkit. Without `nvcc` the build still succeeds; NVIDIA cards then run through OpenCL.

- CUDA 12 installs are tried first, because CUDA 13 no longer targets GTX 10xx (Pascal) cards. CUDA 13 and `CUDA_PATH` follow.
- **Release builds** should use CUDA 12.8 (the newest with both Pascal and RTX 50xx machine code) together with Visual Studio 2022 (on Linux, gcc). CUDA 12 rejects the C++ headers of VS 2026, so with VS 2026 the build falls back to CUDA 13 (no Pascal).
- Overrides:
  - `BTCPUZZLE_NVCC=<path>`: use this nvcc.
  - `BTCPUZZLE_NO_CUDA=1`: build without CUDA.
  - `BTCPUZZLE_NVCC_FLAGS="..."`: extra nvcc flags, for tuning experiments.

The kernel source (`crates/client/src/kernels/kernels.cl`: range scan and kangaroo walk) is shared by OpenCL and CUDA. On NVIDIA cards the kangaroo walk runs through CUDA (faster for this kernel than NVIDIA's OpenCL) and falls back to OpenCL when the build has no CUDA kernel; set `BTCPUZZLE_KANG_OPENCL=1` to force OpenCL.

## Official releases

Official packages are built and signed by the maintainer. Anyone can build the client from source, but only these packages carry the build hash and the release signature.

**Release machine**

- Windows with Rust ([rustup](https://rustup.rs); the toolchain pinned in `rust-toolchain.toml` installs itself), CUDA 12.8 and the Visual Studio 2022 C++ build tools (the Windows package embeds the CUDA kernel), Docker (the Linux package is built in a container) and minisign.
- Kept offline by the maintainer, never in this repository: the minisign secret key with its password, and the build-hash file (one fixed random value, the same for every release). The kangaroo operator seed is not needed for a release.

**Steps**

1. On a clean `main`: set the version in `Cargo.toml` (`[workspace.package] version`), run `cargo test --workspace`, then commit, tag `v<version>` and push.
2. Build and sign both packages (Docker must be running; minisign asks for the key password):

   ```powershell
   ./scripts/official-release.ps1                      # key folder: ~/btcpuzzle-release
   ./scripts/official-release.ps1 -KeyFolder <folder>  # holding build-hash.txt, minisign.key, minisign.pub
   ```

   The VS Code task `dist: official release` runs the same script. It stops if a key file is missing, and at the end it checks that the Windows package is an official build with the right version and fingerprint. `dist/` then holds the Windows zip, the Linux archive, `SHA256SUMS.txt` and `SHA256SUMS.txt.minisig`. (`scripts/package.ps1` alone builds unofficial packages and warns about it.)
3. Check before publishing:
   - Unpack the Windows zip on an NVIDIA machine. At start the client must show the new version and the fingerprint `5B53-0434-B750-28C7-ABC4`, with no "Unofficial build" line. `btcpuzzle devices` must list the NVIDIA cards through CUDA, and `btcpuzzle selftest` must pass.
   - Linux archive: `./scripts/verify-fatbin.ps1 -Archive dist/btcpuzzle-<version>-linux-x64.tar.gz -Cuobjdump <CUDA 12.8 cuobjdump>`.
   - `minisign -Vm dist/SHA256SUMS.txt -P RWQKmbP3AC+1IGbzvf+7JDKWBNpxusGpSyK6xNeGludg0C86BWlg3qQN`.
4. Publish a GitHub release for the tag with those four files. The release notes repeat the operator fingerprint and the release public key.
5. Docker image (optional), built from the same tag with the same build hash:

   ```powershell
   docker build --build-arg "BTCPUZZLE_BUILD_HASH=$((Get-Content "$k\build-hash.txt").Trim())" -t ilkercndk/btcpuzzle:<version> -t ilkercndk/btcpuzzle:latest .
   docker push ilkercndk/btcpuzzle:<version>
   docker push ilkercndk/btcpuzzle:latest
   ```

   Before `latest` moves to a new major version, the previous one must stay available under its own tag (the v1 client is `ilkercndk/btcpuzzle:v1`).

## Layout

| Path | Contents |
|---|---|
| `crates/core` | secp256k1 field and points, hashing, addresses, CPU scanner (also the reference for the GPU kernels) |
| `crates/client` | the `btcpuzzle` program: config, setup wizard, pool API, notifications, range and kangaroo modes, CUDA/OpenCL backends |
| `docker/` | `btcpuzzle.sh`, the image's start script (v1 path `/app/btcpuzzle.sh`) |
| `scripts/` | release packaging and signing (`package.ps1`, `release.ps1`, `official-release.ps1`) |

## License

Copyright (C) 2026 Ilker Cindik

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.
