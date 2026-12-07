# Horizon Emu

**A low-level Nintendo Switch emulator that boots the real Horizon OS kernel on Apple silicon.**

Horizon Emu runs the unmodified Horizon kernel at EL1 and its processes at EL0 on the host CPU through Hypervisor.framework.

<p align="center">
  <img src="docs/screenshots.gif" width="100%" alt="Horizon Emu booting firmware 23.5.0, setting up a user, and running Minecraft" />
</p>

<details>
<summary>More screenshots</summary>

<img width="1918" height="1080" alt="image" src="https://github.com/user-attachments/assets/71ff4e38-9f68-4987-9331-8e15fcee0a8b" />
<img width="1915" height="1080" alt="image" src="https://github.com/user-attachments/assets/0c67abe7-e51d-4983-b924-587ffbd03350" />
<img width="1919" height="1080" alt="image" src="https://github.com/user-attachments/assets/d961d569-2a38-4bdf-823e-202cd5b0c963" />
<img width="1918" height="1078" alt="image" src="https://github.com/user-attachments/assets/895263d0-6c38-478d-b282-102088cb7ee3" />

</details>

## Features

- **CPU:** native ARM64 under Hypervisor.framework, with breakpoints and single-step the guest can't see
- **Boot:** HLE boot ROM or a real ROM dump on the BPMP; secure monitor cold boot and sleep/wake
- **GPU:** GM20B front end and Maxwell B engines; shaders translated to Metal, with a software rasterizer fallback
- **Media:** H.264 decode/encode through VideoToolbox, Opus audio
- **Storage:** eMMC, microSD, NCA/NSP/RomFS/FAT/saves
- **Network:** emulated WiFi with DHCP, DNS and NAT to the host; port forwarding; local wireless between emulators
- **Input:** Joy-Con, Pro Controller, touch, host gamepads, amiibo
- **Tooling:** snapshots, a JSON control socket, input scripts, tracing, crash dumps

## Nintendo Switch 2

Horizon Emu is built primarily to execute NVIDIA Maxwell 2.0 architecture, and includes theoretical capacity to execute NVIDIA's Ampere architecture, but has not been meaningfully tested due to the current Switch 2 research lifecycle.

## Requirements

- A Mac with **Apple silicon** (`aarch64-apple-darwin`)
- Rust with 2024 edition support
- **Console's keys and firmware\*:** `prod.keys` in `k=v` format, a firmware dump

## Building

```sh
cargo build --release
cargo test
```

`cargo run` and `cargo test` sign each binary with the hypervisor entitlement through `tools/hvf-run.sh`. To run a binary from `target/` directly, sign it first:

```sh
codesign --sign - --force --entitlements tools/hypervisor.entitlements target/release/horizon-emu
```

## Quick start

```sh
horizon-emu download-firmware fw/ --keys prod.keys --prodinfo PRODINFO.bin
horizon-emu format-emmc emmc.img --keys prod.keys --firmware fw/ --boot0 boot0.img --boot1 boot1.img
horizon-emu format-sd sd.img --size 4G --add hbmenu.nro=/hbmenu.nro   # optional
horizon-emu power-on --keys prod.keys --emmc emmc.img \
    --emmc-boot0 boot0.img --emmc-boot1 boot1.img --sd sd.img --window
```

## Usage

Commands: `boot`, `power-on`, `restore`, `info`, `format-emmc`, `install-boot`, `patch-prodinfo`, `format-sd`, `download-firmware`, `install-nsp`. Run `horizon-emu` with no arguments for the full list of options.

| Option | Does |
| --- | --- |
| `--window` | Show the screen; keyboard, mouse and gamepads drive the console |
| `--renderer metal\|software` | Pick the 3D renderer (Metal by default) |
| `--wifi-ssid NAME` | Put an access point with internet access in range |
| `--joycons` / `--pro-controller` / `--amiibo` | Attach controllers and NFC tags |
| `--homebrew NRO` | Run homebrew through hbloader |
| `--verbose`, `--trace-svc`, `--trace-ipc` | Trace the boot, supervisor calls and IPC |
| `--list-threads`, `--crash-dump DIR` | Inspect guest threads and crashes |
| `--break` / `--step` / `--poke` | Hardware breakpoints at kernel or process addresses |

## Legal

Horizon Emu is a research tool for analyzing the security architecture of the Nintendo Switch system software and the NVIDIA Tegra X1 platform. It is not designed, produced or marketed for running commercial video games, and it is not intended as a substitute for authorized hardware.

This repository does not contain, and does not distribute:

- source code, object code, firmware, boot ROM images or cryptographic keys belonging to NVIDIA Corporation; or
- source code, object code, firmware, system software, cryptographic keys, title keys or copyrighted game content belonging to Nintendo Co., Ltd. or its affiliates.

All hardware and software behavior in this project was implemented independently, from publicly available documentation and from analysis of lawfully obtained hardware and software, for the purposes of interoperability and security research. Where the code refers to specific firmware addresses, build identifiers or data layouts, it does so only to describe functional, non-copyrightable facts that interoperability requires.

To use Horizon Emu, a user must supply their own system firmware, keys and other data, extracted from hardware they lawfully own. This project does not provide these materials, does not explain how to obtain them from third parties, and does not support any use that infringes copyright or circumvents technological protection measures in violation of applicable law, including 17 U.S.C. § 1201.

Horizon Emu is not affiliated with, endorsed by or sponsored by Nintendo Co., Ltd. or NVIDIA Corporation. "Nintendo Switch" and "NVIDIA Tegra" are trademarks of their respective owners.

The project does not provide support for, and will not accept contributions intended to enable, the piracy of copyrighted software.
