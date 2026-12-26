# Installation

## Rust Library

Use `nereids-analysis` for dataset selection, fits, calibrations, maps and
reports. It supports both transmission and paired counts.

```sh
cargo add nereids-analysis
```

For direct access to a solver, choose the crate for the measured data.

```sh
cargo add nereids-transmission  # normalized transmission
cargo add nereids-counts        # sample and open-beam counts
```

Source builds use the toolchain in `rust-toolchain.toml`.

### Optional: HDF5 support

Enable the `hdf5` feature for NeXus input in the analysis layer or the
standalone I/O crate.

```sh
cargo add nereids-analysis --features hdf5
cargo add nereids-io --features hdf5
```

The workspace builds the HDF5 C library with static linking.

## Python Bindings

```bash
pip install nereids
```

**Requirements**: Python 3.10+ and NumPy.

Optional extras published by the `nereids` package:

```bash
pip install --only-binary :all: "nereids[mcp]"  # Avoid compiling caio on RHEL 8
pip install "nereids[gui]"  # pulls in the GUI wheel package when available
```

## MCP Server

The MCP server is installed as an optional Python extra:

```bash
pip install --only-binary :all: "nereids[mcp]"
nereids-mcp
```

See the [MCP server](./mcp-server.md) chapter for client configuration and
manifest-driven workflows.

## Desktop GUI

### Python Wheel

```bash
pip install "nereids[gui]"
nereids-gui
```

The `[gui]` extra installs the matching `nereids-gui` wheel, which provides
the executable on Linux x86_64 and macOS arm64. If the shell cannot find
`nereids-gui`, check the active environment and its executable search path.

```bash
command -v nereids-gui
python -m pip show nereids-gui
```

You can also install the GUI distribution directly:

```bash
pip install nereids-gui
nereids-gui
```

### macOS (Homebrew)

```bash
brew tap ornlneutronimaging/nereids
brew install --cask nereids
```

### From Source

```bash
git clone https://github.com/ornlneutronimaging/NEREIDS.git
cd NEREIDS
cargo run --release -p nereids-gui
```

Building from source requires CMake (for HDF5) and a Rust toolchain.

### Linux system dependencies

The Linux wheel is built for `manylinux_2_28`, so it runs on any
x86_64 distribution with glibc ≥ 2.28: RHEL/AlmaLinux/Rocky 8+,
Ubuntu 20.04+, Debian 10+, Fedora 29+, and newer.

File dialogs use a three-tier chain with **no hard system
dependencies**:

1. **XDG desktop portal** (`org.freedesktop.portal.FileChooser` over
   D-Bus) — native dialogs on any desktop session (GNOME, KDE, …).
   Preinstalled on every mainstream desktop, including RHEL 8's GNOME.
2. **zenity** — automatic fallback when no portal is reachable.
   Recommended for `ssh -X` sessions and containers:
   `sudo dnf install zenity` / `sudo apt-get install zenity`.
3. **Path field** — if neither is available, type or paste a file or
   folder path. Use a full path, `~` for home or a path relative to the
   folder shown. There are no folder listings, shortcuts or filters. To
   use the field while waiting for a native dialog, choose **Enter path**.

The rest of the UI is the standard egui/winit/GL stack. Desktop Linux
distros ship these; minimal / container / server installs may not:

**Debian / Ubuntu (apt):**

```bash
sudo apt-get install -y \
  libxcursor1 libx11-xcb1 libxi6 libxrandr2 \
  libxinerama1 libxxf86vm1 libxkbcommon-x11-0 libwayland-client0 \
  libgl1 libgl1-mesa-dri libegl1
```

`libgl1-mesa-dri` is needed even with `LIBGL_ALWAYS_SOFTWARE=1`
(below) because the software rasteriser is shipped as a Mesa DRI
driver.

**Fedora / RHEL (dnf):**

```bash
sudo dnf install -y \
  libXcursor libXi libXrandr libXinerama libxkbcommon-x11 \
  libwayland-client libwayland-cursor \
  mesa-libGL mesa-libEGL mesa-dri-drivers
```

No GTK packages and no development headers are required — neither at
runtime nor for building from source (the dialog stack has no
build-time system libraries; only CMake for HDF5, as noted above).

**Headless / Docker / VM fallback:**

If the GUI fails at startup with a GL initialisation error (common in
Docker without GPU passthrough, or over SSH-X without GLX), force
software rasterisation by setting `LIBGL_ALWAYS_SOFTWARE=1` before
launching the GUI:

```bash
export LIBGL_ALWAYS_SOFTWARE=1
cargo run --release -p nereids-gui   # from source
# or, if installed as a binary:
nereids-gui
```

## Development Setup

For contributors working on NEREIDS itself:

```bash
git clone https://github.com/ornlneutronimaging/NEREIDS.git
cd NEREIDS

# Build everything
cargo build --workspace

# Run tests
cargo test --workspace --exclude nereids-python

# Build Python bindings (requires pixi)
pixi run build
pixi run test-python
```

See [Contributing](./contributing.md) for the full development workflow.
