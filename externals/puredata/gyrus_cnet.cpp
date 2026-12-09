// gyrus.cnet~ - Pure Data external: a network of five convolutions with feedback, computed in the
// frequency domain (gyrus::NetworkConvolutionEngine).
//
//     A1  = IN + g1 * CONV1(IN,     A1)          B1 = KERNEL + g5 * CONV5(KERNEL, B1)
//     A2  = A1 + g2 * CONV2(IN,     WET)         B2 = B1     + g4 * CONV4(KERNEL, WET)
//     WET = CONV3(A2, B2)                        DRY = IN
//
// With g1 = g2 = g4 = g5 = 0 (the default) the network is an ordinary convolution: WET is IN
// convolved with the kernel. The loops add one block of delay (a convolution needs a whole block),
// and a convolution of two audio signals has a very large gain, so the four coefficients must be
// small (usually below 0.01).
//
// Inlets, left to right:
//   1. IN (signal). It also takes the messages below.
//   2. KERNEL (signal): the live kernel; only used in stream mode.
//   3. g1, 4. g2, 5. g4, 6. g5 (floats, start at 0).
//
// Outlets (signals), left to right:
//   DRY (= IN), CONV1, CONV2, WET (= CONV3), CONV4, CONV5. Each convolution output is taken
//   before its coefficient.
//
// Kernel: one of two sources is active at a time.
//   file   A fixed impulse response. It starts as the built-in synthetic reverb tail. A bang opens
//          a file dialog to choose a WAV file; the first channel of that file becomes the fixed
//          kernel, resampled to the sample rate of the patch, and file mode is selected.
//   stream The signal at the KERNEL inlet; the kernel is always its last stretch of audio, as
//          long as the window given when the object was created.
//
// Messages to the first inlet:
//   bang    open the file dialog, load the chosen WAV file and switch to file mode
//   file    switch to file mode, with the last file loaded (the built-in kernel if there is none)
//   stream  switch to stream mode
// Every one of them (and a change of block size or sample rate) starts the network from silence.
//
// Creation arguments (both optional): gyrus.cnet~ [window_ms] [fft_multiplier]
//   window_ms       length of the live kernel in stream mode, in milliseconds (default 1000)
//   fft_multiplier  FFT size / block size, from 2 to 64, rounded up to a power of two (default 8).
//                   The loops lengthen the signals by about one block per round trip, and what does
//                   not fit in the FFT wraps around, so a larger value is more exact but slower.

#include <m_pd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "gyrus/convolution/NetworkConvolutionEngine.h"
#include "gyrus/io/WavReader.h"
#include "gyrus/kernel/KernelUtils.h"
#include "gyrus/kernel/Resampler.h"
#include "gyrus/version.h"

// The engine processes single-precision samples, so Pd must be built with 32-bit signals.
static_assert(sizeof(t_sample) == sizeof(float),
              "gyrus.cnet~ supports single-precision Pd builds only");

namespace {

// Signal outlets: DRY followed by the five convolutions of the engine.
constexpr size_t kNumOutlets = 1 + gyrus::NetworkConvolutionEngine::kNumOutputs;

// Longest kernel read from a file, in seconds (a longer file is cut, with a warning), and the
// longest live kernel.
constexpr double kMaxKernelSeconds = 10.0;

constexpr double kDefaultWindowMs = 1000.0;
constexpr size_t kDefaultFftMultiplier = 8;

// A warning about an unstable network is printed at most this often, in seconds.
constexpr double kReportIntervalSeconds = 1.0;

/**
 * @brief C++ state of one gyrus.cnet~ object.
 *
 * It lives in its own heap-allocated struct instead of inside the Pd object, because Pd
 * allocates the object as plain zeroed memory and never runs C++ constructors or destructors.
 */
struct GyrusCnetState {
    gyrus::NetworkConvolutionEngine engine; // Does the actual work

    // Creation arguments.
    double windowMs = kDefaultWindowMs;
    size_t fftMultiplier = kDefaultFftMultiplier;

    // What the user selected.
    bool streamMode = false; // False: fixed kernel (file mode)
    bool hasFile = false;    // True: the fixed kernel is the file below, else the built-in one
    std::vector<float> fileSamples; // First channel of the file, at the sample rate of the file
    double fileRate = 0.0;
    std::string fileName;  // Name of the file without its folder, for messages
    std::string dialogDir; // Folder of the last file that was chosen

    // The DSP block the object was last asked to process, and what the engine was built for.
    size_t blockSize = 0;
    double sampleRate = 0.0; // 0 until Pd calls the dsp method for the first time
    bool ready = false;      // True while the engine matches the selection and the DSP block
    double builtRate = 0.0;  // Sample rate the engine was built for

    std::vector<float> dry; // Copy of the input block, for the DRY output

    // Warnings about a network that ran away (see gyrus_cnet_report()).
    size_t reportedResets = 0;
    double lastReportTime = 0.0;
    bool reportScheduled = false;
};

/** @brief What a rebuild of the engine achieved. */
enum class Rebuild {
    Deferred, // The DSP has not started yet, so the sample rate is not known: nothing was done
    Ready,    // The engine matches the selection
    Failed    // The engine could not be set up (the error was printed)
};

} // namespace

/** @brief Instance data of one gyrus.cnet~ object: a Pd object header plus a few pointers. */
struct t_gyrus_cnet {
    t_object x_obj;         // Pd object header; must be the first member
    t_float x_f;            // Receives plain floats sent to the signal inlet (required by Pd)
    t_float g1, g2, g4, g5; // The four coefficients, set by the float inlets
    t_glist *canvas;        // The patch the object is in (the dialog starts in its folder)
    t_symbol *bindName;     // Name the file dialog sends its answer to
    t_clock *clock;         // Prints the warning about an unstable network from the main thread
    GyrusCnetState *state;  // Owned: created in gyrus_cnet_new(), deleted in gyrus_cnet_free()
};

static t_class *gyrus_cnet_class;

/**
 * @brief Set the engine up for the current selection, block size and sample rate.
 *
 * It allocates, so it must not run on the audio thread (Pd runs the dsp method and the messages
 * outside of it). If it fails, the error is printed and the object is left not ready, which makes
 * it output silence (and DRY) until it is set up again.
 */
static Rebuild gyrus_cnet_rebuild(t_gyrus_cnet *x) {
    GyrusCnetState *state = x->state;
    if (state == nullptr)
        return Rebuild::Failed;

    state->ready = false;
    if (state->blockSize == 0 || state->sampleRate <= 0.0)
        return Rebuild::Deferred;

    const size_t blockSize = state->blockSize;
    const double sampleRate = state->sampleRate;
    try {
        std::vector<float> dry(blockSize, 0.0f);

        if (state->streamMode) {
            const double blocks =
                std::ceil(state->windowMs * 1e-3 * sampleRate / static_cast<double>(blockSize));
            const size_t windowBlocks = static_cast<size_t>(std::max(1.0, blocks));
            state->engine.initializeStream(blockSize, state->fftMultiplier, windowBlocks);
            logpost(x, PD_NORMAL,
                    "gyrus.cnet~: stream mode, live kernel of %.0f ms (%lu blocks of %lu samples "
                    "at %.0f Hz), FFT of %lu points",
                    1000.0 * static_cast<double>(windowBlocks * blockSize) / sampleRate,
                    static_cast<unsigned long>(windowBlocks), static_cast<unsigned long>(blockSize),
                    sampleRate, static_cast<unsigned long>(state->engine.getFftSize()));
        } else {
            // The built-in kernel is made for the sample rate of the patch; a kernel from a
            // file is converted to it. The engine copies the kernel, so it can go away.
            const std::vector<float> kernel =
                state->hasFile
                    ? gyrus::resampleKernel(state->fileSamples.data(), state->fileSamples.size(),
                                            state->fileRate, sampleRate)
                    : gyrus::makeDefaultKernel(sampleRate);
            state->engine.initializeFile(kernel.data(), kernel.size(), blockSize,
                                         state->fftMultiplier);
            logpost(x, PD_NORMAL,
                    "gyrus.cnet~: file mode, %s kernel of %.0f ms (%lu samples at %.0f Hz), FFT of "
                    "%lu points, block size %lu",
                    state->hasFile ? state->fileName.c_str() : "built-in",
                    1000.0 * static_cast<double>(kernel.size()) / sampleRate,
                    static_cast<unsigned long>(kernel.size()), sampleRate,
                    static_cast<unsigned long>(state->engine.getFftSize()),
                    static_cast<unsigned long>(blockSize));
        }

        state->dry = std::move(dry);
        state->builtRate = sampleRate;
        state->ready = true;
        return Rebuild::Ready;
    } catch (const std::exception &e) {
        pd_error(x, "gyrus.cnet~: cannot set up the convolution network: %s", e.what());
        return Rebuild::Failed;
    }
}

/**
 * @brief Change the selection (mode and file) and rebuild the engine; if that fails, go back to
 *        the selection that was in use.
 */
static void gyrus_cnet_select(t_gyrus_cnet *x, bool streamMode, bool hasFile,
                              std::vector<float> *fileSamples, double fileRate,
                              const std::string &fileName) {
    GyrusCnetState *state = x->state;
    if (state == nullptr)
        return;

    // Keep what is replaced, so that it can be put back.
    const bool oldStreamMode = state->streamMode;
    const bool oldHasFile = state->hasFile;
    const double oldFileRate = state->fileRate;
    const std::string oldFileName = state->fileName;
    std::vector<float> oldSamples;

    state->streamMode = streamMode;
    if (fileSamples != nullptr) {
        oldSamples = std::move(state->fileSamples);
        state->fileSamples = std::move(*fileSamples);
        state->hasFile = hasFile;
        state->fileRate = fileRate;
        state->fileName = fileName;
    }

    if (gyrus_cnet_rebuild(x) == Rebuild::Failed) {
        state->streamMode = oldStreamMode;
        if (fileSamples != nullptr) {
            state->fileSamples = std::move(oldSamples);
            state->hasFile = oldHasFile;
            state->fileRate = oldFileRate;
            state->fileName = oldFileName;
        }
        if (gyrus_cnet_rebuild(x) == Rebuild::Failed)
            pd_error(x, "gyrus.cnet~: the previous setup could not be restored either");
    }
}

/**
 * @brief Audio callback (Pd's "perform routine"): process one DSP block.
 *
 * It runs on the audio thread, so it never allocates and never lets an exception escape into
 * Pd's C code. When the engine is not ready, DRY passes the input and the other outputs are
 * silent.
 * @param w Argument array built by dsp_add(): w[1] is the object, w[2] the IN buffer, w[3] the
 *        KERNEL buffer, w[4] ... w[9] the six output buffers and w[10] the number of samples.
 * @return Pointer to the next entry of the DSP chain.
 */
static t_int *gyrus_cnet_perform(t_int *w) {
    t_gyrus_cnet *x = reinterpret_cast<t_gyrus_cnet *>(w[1]);
    const t_sample *in = reinterpret_cast<const t_sample *>(w[2]);
    const t_sample *kernelIn = reinterpret_cast<const t_sample *>(w[3]);
    t_sample *out[kNumOutlets];
    for (size_t k = 0; k < kNumOutlets; ++k)
        out[k] = reinterpret_cast<t_sample *>(w[4 + k]);
    const size_t n = static_cast<size_t>(w[4 + kNumOutlets]);
    t_int *next = w + 5 + kNumOutlets;

    GyrusCnetState *state = x->state;
    if (state != nullptr && state->ready && state->dry.size() == n) {
        try {
            // Pd may give an output the same buffer as an input, so the input is copied before
            // anything is written; the engine itself reads both inputs before it writes.
            std::memcpy(state->dry.data(), in, n * sizeof(t_sample));
            state->engine.setCoefficients(x->g1, x->g2, x->g4, x->g5);
            float *convolutions[gyrus::NetworkConvolutionEngine::kNumOutputs];
            for (size_t k = 0; k < gyrus::NetworkConvolutionEngine::kNumOutputs; ++k)
                convolutions[k] = out[1 + k];
            state->engine.process(in, kernelIn, convolutions, n);
            std::memcpy(out[0], state->dry.data(), n * sizeof(t_sample));

            // The warning is printed from the main thread (printing is not safe here).
            if (state->engine.getRunawayResets() != state->reportedResets &&
                !state->reportScheduled) {
                state->reportScheduled = true;
                clock_delay(x->clock, 0);
            }
            return next;
        } catch (...) {
            // process() only throws when it is misused (for example a block size that no
            // longer matches). Stop using the engine until dsp() sets it up again.
            state->ready = false;
        }
    }

    // Fallback: DRY passes the input and the rest is silent. DRY goes first because an output
    // may share its buffer with the input.
    if (out[0] != in)
        std::memcpy(out[0], in, n * sizeof(t_sample));
    for (size_t k = 1; k < kNumOutlets; ++k)
        std::memset(out[k], 0, n * sizeof(t_sample));
    return next;
}

/**
 * @brief Clock callback: print a warning if the network ran away (an output was not finite or
 *        larger than the limit, so the engine cleared itself), at most once a second.
 */
static void gyrus_cnet_report(t_gyrus_cnet *x) {
    GyrusCnetState *state = x->state;
    if (state == nullptr)
        return;

    const size_t resets = state->engine.getRunawayResets();
    if (resets == state->reportedResets) {
        state->reportScheduled = false;
        return;
    }

    const double now = sys_getrealtime();
    const double wait = state->lastReportTime + kReportIntervalSeconds - now;
    if (wait > 0.0) {
        clock_delay(x->clock, 1000.0 * wait + 1.0); // Too soon: try again when the interval is up
        return;
    }

    pd_error(x,
             "gyrus.cnet~: the output ran away (too much gain in the loops), the network was "
             "cleared %lu time(s) so far; use smaller g1, g2, g4 and g5",
             static_cast<unsigned long>(resets));
    state->reportedResets = resets;
    state->lastReportTime = now;
    state->reportScheduled = false;
}

/**
 * @brief DSP method: Pd calls it whenever it rebuilds the DSP chain (DSP switched on, or the
 *        block size or sample rate changed).
 *
 * It sets the engine up again when the block size or the sample rate is not the one it was built
 * for, then registers the perform routine. It runs outside the audio callback, so it may
 * allocate.
 * @param x The object.
 * @param sp Signal descriptors: sp[0] is IN, sp[1] is KERNEL and sp[2] ... sp[7] are the six
 *        outputs.
 */
static void gyrus_cnet_dsp(t_gyrus_cnet *x, t_signal **sp) {
    GyrusCnetState *state = x->state;
    if (state != nullptr) {
        const size_t blockSize = static_cast<size_t>(sp[0]->s_n);
        const double sampleRate = static_cast<double>(sp[0]->s_sr);
        state->blockSize = blockSize;
        state->sampleRate = sampleRate;

        if (!state->ready || state->engine.getBlockSize() != blockSize ||
            state->builtRate != sampleRate) {
            gyrus_cnet_rebuild(x);
        }
    }

    dsp_add(gyrus_cnet_perform, 4 + static_cast<int>(kNumOutlets), x, sp[0]->s_vec, sp[1]->s_vec,
            sp[2]->s_vec, sp[3]->s_vec, sp[4]->s_vec, sp[5]->s_vec, sp[6]->s_vec, sp[7]->s_vec,
            static_cast<t_int>(sp[0]->s_n));
}

/** @brief Message "stream": use the signal at the KERNEL inlet as the kernel. */
static void gyrus_cnet_stream(t_gyrus_cnet *x) {
    gyrus_cnet_select(x, true, false, nullptr, 0.0, std::string());
}

/** @brief Message "file": use the fixed kernel (the last file that was loaded, or the built-in). */
static void gyrus_cnet_file(t_gyrus_cnet *x) {
    gyrus_cnet_select(x, false, false, nullptr, 0.0, std::string());
}

/** @brief True if a folder name can be put between braces in a Tcl command as it is. */
static bool safeForTcl(const std::string &text) {
    return text.find_first_of("{}\\") == std::string::npos;
}

/** @brief Message "bang": open the dialog that chooses the WAV file; the answer is "callback". */
static void gyrus_cnet_bang(t_gyrus_cnet *x) {
    GyrusCnetState *state = x->state;
    if (state == nullptr)
        return;

    // The dialog starts in the folder of the last file, or else in the folder of the patch.
    std::string folder = state->dialogDir;
    if (folder.empty() && x->canvas != nullptr) {
        const t_symbol *patchFolder = canvas_getdir(x->canvas);
        if (patchFolder != nullptr && patchFolder->s_name != nullptr)
            folder = patchFolder->s_name;
    }
    if (!safeForTcl(folder))
        folder.clear(); // The dialog then starts in the folder it used last

    sys_vgui("pdtk_openpanel {%s} {%s}\n", x->bindName->s_name, folder.c_str());
}

/** @brief The folder part of a path (without the last separator), or "" if there is none. */
static std::string folderOf(const std::string &path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

/** @brief The last part of a path. */
static std::string nameOf(const std::string &path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

/**
 * @brief Message "callback <path>": the answer of the file dialog. Load the WAV file and use it as
 *        the fixed kernel.
 *
 * The file is read and resampled here, on the main thread. A file longer than kMaxKernelSeconds
 * is cut. If anything goes wrong the error is printed and the previous setup stays in use.
 */
static void gyrus_cnet_callback(t_gyrus_cnet *x, t_symbol *, int argc, t_atom *argv) {
    if (x->state == nullptr)
        return;
    if (argc != 1 || argv[0].a_type != A_SYMBOL) {
        pd_error(x, "gyrus.cnet~: the file dialog gave a file name that cannot be read");
        return;
    }

    const std::string path = argv[0].a_w.w_symbol->s_name;
    try {
        gyrus::WavData wav = gyrus::readWavFile(path, kMaxKernelSeconds);
        const std::string name = nameOf(path);

        logpost(
            x, PD_NORMAL,
            "gyrus.cnet~: read %s: %lu samples at %.0f Hz (%.2f s, %lu channel(s), first one used)",
            name.c_str(), static_cast<unsigned long>(wav.samples.size()), wav.sampleRate,
            static_cast<double>(wav.samples.size()) / wav.sampleRate,
            static_cast<unsigned long>(wav.channels));
        if (wav.truncated) {
            logpost(
                x, PD_NORMAL,
                "gyrus.cnet~: warning: %s is longer than %.0f s, only the first %.0f s are used",
                name.c_str(), kMaxKernelSeconds, kMaxKernelSeconds);
        }

        x->state->dialogDir = folderOf(path);
        gyrus_cnet_select(x, false, true, &wav.samples, wav.sampleRate, name);
    } catch (const std::exception &e) {
        pd_error(x, "gyrus.cnet~: cannot use '%s': %s", path.c_str(), e.what());
    }
}

/** @brief Read an optional creation argument; returns false (after an error) if it is invalid. */
static bool gyrus_cnet_number(t_gyrus_cnet *x, int argc, t_atom *argv, int index, const char *name,
                              double *value) {
    if (index >= argc)
        return true;
    if (argv[index].a_type != A_FLOAT) {
        pd_error(x, "gyrus.cnet~: %s must be a number", name);
        return false;
    }
    *value = static_cast<double>(argv[index].a_w.w_float);
    return true;
}

/**
 * @brief Constructor: create the object, its inlets, its outlets and its C++ state.
 *
 * The kernel is not built here, because the sample rate is only known once Pd calls the dsp
 * method.
 * @return The new object. It is returned even if the state could not be allocated, in which case
 *         it only passes DRY through.
 */
static void *gyrus_cnet_new(t_symbol *, int argc, t_atom *argv) {
    t_gyrus_cnet *x = reinterpret_cast<t_gyrus_cnet *>(pd_new(gyrus_cnet_class));
    x->x_f = 0;
    x->g1 = x->g2 = x->g4 = x->g5 = 0;
    x->canvas = canvas_getcurrent();
    x->bindName = nullptr;
    x->clock = nullptr;
    x->state = nullptr;

    // Inlets: IN is the main one (created by pd_new for CLASS_MAINSIGNALIN), then KERNEL as a
    // signal and the four coefficients as floats.
    inlet_new(&x->x_obj, &x->x_obj.ob_pd, &s_signal, &s_signal);
    floatinlet_new(&x->x_obj, &x->g1);
    floatinlet_new(&x->x_obj, &x->g2);
    floatinlet_new(&x->x_obj, &x->g4);
    floatinlet_new(&x->x_obj, &x->g5);
    for (size_t k = 0; k < kNumOutlets; ++k)
        outlet_new(&x->x_obj, &s_signal);

    // The file dialog answers to a symbol that is bound to this object.
    char name[64];
    std::snprintf(name, sizeof(name), "gyrus_cnet_%lx",
                  static_cast<unsigned long>(reinterpret_cast<std::uintptr_t>(x)));
    x->bindName = gensym(name);
    pd_bind(&x->x_obj.ob_pd, x->bindName);
    x->clock = clock_new(x, reinterpret_cast<t_method>(gyrus_cnet_report));

    try {
        x->state = new GyrusCnetState();
    } catch (const std::exception &e) {
        pd_error(x, "gyrus.cnet~: cannot allocate the object state: %s", e.what());
        return x;
    }

    // Creation arguments: window_ms and fft_multiplier. A wrong one is reported and replaced by
    // its default.
    if (argc > 2)
        pd_error(x, "gyrus.cnet~: only 2 arguments are used: [window_ms] [fft_multiplier]");
    double windowMs = kDefaultWindowMs;
    double multiplier = static_cast<double>(kDefaultFftMultiplier);
    gyrus_cnet_number(x, argc, argv, 0, "window_ms", &windowMs);
    gyrus_cnet_number(x, argc, argv, 1, "fft_multiplier", &multiplier);

    if (!(windowMs >= 1.0 && windowMs <= kMaxKernelSeconds * 1000.0)) {
        pd_error(x, "gyrus.cnet~: window_ms must be between 1 and %.0f, using %.0f",
                 kMaxKernelSeconds * 1000.0, kDefaultWindowMs);
        windowMs = kDefaultWindowMs;
    }
    const double minMultiplier =
        static_cast<double>(gyrus::NetworkConvolutionEngine::kMinFftMultiplier);
    const double maxMultiplier =
        static_cast<double>(gyrus::NetworkConvolutionEngine::kMaxFftMultiplier);
    if (!(multiplier >= minMultiplier && multiplier <= maxMultiplier) ||
        multiplier != std::floor(multiplier)) {
        pd_error(
            x,
            "gyrus.cnet~: fft_multiplier must be a whole number between %.0f and %.0f, using %lu",
            minMultiplier, maxMultiplier, static_cast<unsigned long>(kDefaultFftMultiplier));
        multiplier = static_cast<double>(kDefaultFftMultiplier);
    }
    x->state->windowMs = windowMs;
    x->state->fftMultiplier = static_cast<size_t>(multiplier);

    post("gyrus.cnet~ version %s", gyrus::version().c_str());
    return x;
}

/**
 * @brief Destructor: release the clock, the dialog binding and the C++ state of the object.
 * @param x The object being deleted.
 */
static void gyrus_cnet_free(t_gyrus_cnet *x) {
    if (x->clock != nullptr)
        clock_free(x->clock);
    x->clock = nullptr;
    if (x->bindName != nullptr)
        pd_unbind(&x->x_obj.ob_pd, x->bindName);
    x->bindName = nullptr;
    delete x->state;
    x->state = nullptr;
}

/**
 * @brief Entry point that Pd calls when it loads the external. The name is the Pd mangling of
 *        "gyrus.cnet~" ("." becomes "0x2e" and "~" becomes "_tilde").
 */
extern "C" void setup_gyrus0x2ecnet_tilde(void) {
    gyrus_cnet_class =
        class_new(gensym("gyrus.cnet~"), reinterpret_cast<t_newmethod>(gyrus_cnet_new),
                  reinterpret_cast<t_method>(gyrus_cnet_free), sizeof(t_gyrus_cnet), CLASS_DEFAULT,
                  A_GIMME, A_NULL);

    // Let the first inlet accept signals.
    CLASS_MAINSIGNALIN(gyrus_cnet_class, t_gyrus_cnet, x_f);

    // A_CANT marks the dsp method as callable by Pd only, never by a message from a patch.
    class_addmethod(gyrus_cnet_class, reinterpret_cast<t_method>(gyrus_cnet_dsp), gensym("dsp"),
                    A_CANT, A_NULL);

    class_addbang(gyrus_cnet_class, reinterpret_cast<t_method>(gyrus_cnet_bang));
    class_addmethod(gyrus_cnet_class, reinterpret_cast<t_method>(gyrus_cnet_stream),
                    gensym("stream"), A_NULL);
    class_addmethod(gyrus_cnet_class, reinterpret_cast<t_method>(gyrus_cnet_file), gensym("file"),
                    A_NULL);

    // The answer of the file dialog (see gyrus_cnet_bang()).
    class_addmethod(gyrus_cnet_class, reinterpret_cast<t_method>(gyrus_cnet_callback),
                    gensym("callback"), A_GIMME, A_NULL);
}
