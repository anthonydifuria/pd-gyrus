# pd-gyrus

**Open source DSP framework for convolution and deconvolution in Pure Data and PlugData.**

## What is Gyrus?

Gyrus is a modular C++ framework for advanced audio convolution and deconvolution, designed as externals for Pure Data and PlugData.

The project provides:

- **Convolution engine** (`gyrus.conv~`) — real-time convolution with a kernel from a WAV file or from a live signal
- **Deconvolution engine** (`gyrus.deconv~`) — impulse response estimation and inverse filtering

## Key Features

- Multiple partitioning strategies (uniform, progressive, adaptive, experimental)
- Real-time kernel manipulation (position, speed, reverse, loop)
- Live kernel mode: rolling window (available), accumulation and block update (planned)
- Offline and real-time processing
- Modular architecture for research and experimentation

## Status

🚧 **Early development.** The convolution engines are implemented and tested, and `gyrus.conv~` is the only external:

- **File mode** (default): convolves with a fixed kernel. It starts with a built-in kernel (one second of synthetic reverb, built for the sample rate of the patch); a bang opens a file dialog to choose a WAV file instead.
- **Stream mode**: the kernel is the signal at the second inlet (its last stretch, as long as the window given as creation argument), and it changes at every block.

The other live kernel modes and `gyrus.deconv~` are not available yet; see [ROADMAP.md](ROADMAP.md).

## Building

```bash
git clone https://github.com/anthonydifuria/pd-gyrus.git
cd pd-gyrus
cmake -B build -S .
cmake --build build
ctest --test-dir build --output-on-failure
```

The build type defaults to `Release`; pass `-DCMAKE_BUILD_TYPE=Debug` when you need to debug. The Pure Data external is written to `build/lib/` (`gyrus.conv~.pd_linux`, `.pd_darwin` or `.dll`; Visual Studio adds a configuration folder, for example `build/lib/Release/`). `ctest --test-dir` needs CMake 3.20; with an older version, run `ctest` inside `build/`.

## Trying `gyrus.conv~` in Pd

Copy the external from `build/lib/` and `examples/test_gyrus_conv.pd` into the same folder and open the patch in Pd or PlugData. Click "DSP on", then the `1, 0 150` message: you hear a short beep followed by about a second of reverb. The Pd window reports the kernel that the object built, for example `file mode, built-in kernel of 1000 ms (48000 samples at 48000 Hz), block size 64`. Pd loads an external only once per session, so restart it after rebuilding.

`gyrus.conv~ [window_ms]` has two inlets: the signal to convolve (it also takes the messages below) and the live kernel. One outlet gives the convolved signal.

| Message (first inlet) | Effect |
| --- | --- |
| `bang` | Opens a file dialog; the first channel of the chosen WAV file becomes the kernel (resampled to the sample rate of the patch, at most 10 s) and file mode is selected |
| `file` | File mode, with the last file loaded (or the built-in kernel) |
| `stream` | Stream mode: the kernel is the last `window_ms` milliseconds (default 1000) of the signal at the second inlet |

Each message restarts the convolution from silence. The convolution of two audio signals is very loud, so keep the level of the kernel signal low in stream mode. The work per block grows in proportion to `window_ms`.

## Requirements

- CMake 3.15+
- C++17 compiler (GCC, Clang, or MSVC)

## License

TBD (to be decided before first public release)

## Contributing

Contributions welcome! See CONTRIBUTING.md (coming soon).