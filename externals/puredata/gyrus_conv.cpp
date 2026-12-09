// gyrus.conv~ - Pure Data external that convolves its input signal with a kernel, using the
// Gyrus core library.
//
// Inlets, left to right:
//   1. IN (signal). It also takes the messages below.
//   2. KERNEL (signal): the live kernel; only used in stream mode.
//
// Outlet: the convolution of IN with the kernel (signal).
//
// Kernel: one of two sources is active at a time.
//   file   A fixed impulse response. It starts as the built-in synthetic reverb tail. A bang opens
//          a file dialog to choose a WAV file; the first channel of that file becomes the kernel,
//          resampled to the sample rate of the patch, and file mode is selected.
//   stream The signal at the KERNEL inlet. The kernel is always the last stretch of that signal,
//          as long as the window given when the object was created, and it changes at every
//          block. The convolution of two audio signals is very loud, so expect to turn it down.
//
// Messages to the first inlet:
//   bang    open the file dialog, load the chosen WAV file and switch to file mode
//   file    switch to file mode, with the last file loaded (the built-in kernel if there is none)
//   stream  switch to stream mode
// Every one of them (and a change of block size or sample rate) restarts the convolution from
// silence, so the tail of the previous kernel is cut.
//
// Creation argument (optional): gyrus.conv~ [window_ms]
//   window_ms  length of the live kernel in stream mode, in milliseconds (default 1000). The
//              work per block grows in proportion to it.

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

#include "gyrus/convolution/LiveKernelConvolutionEngine.h"
#include "gyrus/convolution/OverlapAddConvolutionEngine.h"
#include "gyrus/io/WavReader.h"
#include "gyrus/kernel/KernelUtils.h"
#include "gyrus/kernel/Resampler.h"
#include "gyrus/version.h"

// The engines process single-precision samples, so Pd must be built with 32-bit signals.
static_assert(sizeof(t_sample) == sizeof(float),
              "gyrus.conv~ supports single-precision Pd builds only");

namespace {

// Longest kernel read from a file, in seconds (a longer file is cut, with a warning), and the
// longest live kernel.
constexpr double kMaxKernelSeconds = 10.0;

constexpr double kDefaultWindowMs = 1000.0;

/**
 * @brief C++ state of one gyrus.conv~ object.
 *
 * It lives in its own heap-allocated struct instead of inside the Pd object, because Pd
 * allocates the object as plain zeroed memory and never runs C++ constructors or destructors.
 */
struct GyrusConvState {
    gyrus::OverlapAddConvolutionEngine fileEngine; // Used in file mode: a fixed kernel
    gyrus::LiveKernelConvolutionEngine liveEngine; // Used in stream mode: a kernel from a signal

    // Creation argument.
    double windowMs = kDefaultWindowMs;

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
    bool ready = false;      // True while the active engine matches the selection and the DSP block
    size_t builtBlockSize = 0; // Block size the active engine was built for
    double builtRate = 0.0;    // Sample rate the active engine was built for
    bool builtStream = false;  // Which engine is active
};

/** @brief What a rebuild of the engine achieved. */
enum class Rebuild {
    Deferred, // The DSP has not started yet, so the sample rate is not known: nothing was done
    Ready,    // The engine matches the selection
    Failed    // The engine could not be set up (the error was printed)
};

} // namespace

/** @brief Instance data of one gyrus.conv~ object: a Pd object header plus a few pointers. */
struct t_gyrus_conv {
    t_object x_obj;        // Pd object header; must be the first member
    t_float x_f;           // Receives plain floats sent to the signal inlet (required by Pd)
    t_glist *canvas;       // The patch the object is in (the dialog starts in its folder)
    t_symbol *bindName;    // Name the file dialog sends its answer to
    GyrusConvState *state; // Owned: created in gyrus_conv_new(), deleted in gyrus_conv_free()
};

static t_class *gyrus_conv_class;

/**
 * @brief Set the engine up for the current selection, block size and sample rate.
 *
 * It allocates, so it must not run on the audio thread (Pd runs the dsp method and the messages
 * outside of it). If it fails, the error is printed and the object is left not ready, which makes
 * it pass the input through until it is set up again.
 */
static Rebuild gyrus_conv_rebuild(t_gyrus_conv *x) {
    GyrusConvState *state = x->state;
    if (state == nullptr)
        return Rebuild::Failed;

    state->ready = false;
    if (state->blockSize == 0 || state->sampleRate <= 0.0)
        return Rebuild::Deferred;

    const size_t blockSize = state->blockSize;
    const double sampleRate = state->sampleRate;
    try {
        if (state->streamMode) {
            const double blocks =
                std::ceil(state->windowMs * 1e-3 * sampleRate / static_cast<double>(blockSize));
            const size_t windowBlocks = static_cast<size_t>(std::max(1.0, blocks));
            state->liveEngine.initialize(blockSize, windowBlocks);
            logpost(x, PD_NORMAL,
                    "gyrus.conv~: stream mode, live kernel of %.0f ms (%lu blocks of %lu samples "
                    "at %.0f Hz)",
                    1000.0 * static_cast<double>(windowBlocks * blockSize) / sampleRate,
                    static_cast<unsigned long>(windowBlocks), static_cast<unsigned long>(blockSize),
                    sampleRate);
        } else {
            // The built-in kernel is made for the sample rate of the patch; a kernel from a
            // file is converted to it. The engine copies the kernel, so it can go away.
            const std::vector<float> kernel =
                state->hasFile
                    ? gyrus::resampleKernel(state->fileSamples.data(), state->fileSamples.size(),
                                            state->fileRate, sampleRate)
                    : gyrus::makeDefaultKernel(sampleRate);
            state->fileEngine.initialize(kernel.data(), kernel.size(), blockSize);
            logpost(x, PD_NORMAL,
                    "gyrus.conv~: file mode, %s kernel of %.0f ms (%lu samples at %.0f Hz), block "
                    "size %lu",
                    state->hasFile ? state->fileName.c_str() : "built-in",
                    1000.0 * static_cast<double>(kernel.size()) / sampleRate,
                    static_cast<unsigned long>(kernel.size()), sampleRate,
                    static_cast<unsigned long>(blockSize));
        }

        state->builtBlockSize = blockSize;
        state->builtRate = sampleRate;
        state->builtStream = state->streamMode;
        state->ready = true;
        return Rebuild::Ready;
    } catch (const std::exception &e) {
        pd_error(x, "gyrus.conv~: cannot set up the convolution engine: %s", e.what());
        return Rebuild::Failed;
    }
}

/**
 * @brief Change the selection (mode and file) and rebuild the engine; if that fails, go back to
 *        the selection that was in use.
 * @param fileSamples If not null, a new file to use: the samples are moved out of it.
 */
static void gyrus_conv_select(t_gyrus_conv *x, bool streamMode, bool hasFile,
                              std::vector<float> *fileSamples, double fileRate,
                              const std::string &fileName) {
    GyrusConvState *state = x->state;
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

    if (gyrus_conv_rebuild(x) == Rebuild::Failed) {
        state->streamMode = oldStreamMode;
        if (fileSamples != nullptr) {
            state->fileSamples = std::move(oldSamples);
            state->hasFile = oldHasFile;
            state->fileRate = oldFileRate;
            state->fileName = oldFileName;
        }
        if (gyrus_conv_rebuild(x) == Rebuild::Failed)
            pd_error(x, "gyrus.conv~: the previous setup could not be restored either");
    }
}

/**
 * @brief Audio callback (Pd's "perform routine"): convolve one DSP block.
 *
 * It runs on the audio thread, so it never allocates and never lets an exception escape into
 * Pd's C code. When the engine is not ready, the input is passed through unchanged.
 * @param w Argument array built by dsp_add(): w[1] is the object, w[2] the IN buffer, w[3] the
 *        KERNEL buffer, w[4] the output buffer and w[5] the number of samples in the block.
 * @return Pointer to the next entry of the DSP chain.
 */
static t_int *gyrus_conv_perform(t_int *w) {
    t_gyrus_conv *x = reinterpret_cast<t_gyrus_conv *>(w[1]);
    const t_sample *in = reinterpret_cast<const t_sample *>(w[2]);
    const t_sample *kernelIn = reinterpret_cast<const t_sample *>(w[3]);
    t_sample *out = reinterpret_cast<t_sample *>(w[4]);
    const size_t n = static_cast<size_t>(w[5]);

    GyrusConvState *state = x->state;
    if (state != nullptr && state->ready) {
        try {
            if (state->builtStream)
                state->liveEngine.process(in, kernelIn, out, n);
            else
                state->fileEngine.process(in, out, n);
            return w + 6;
        } catch (...) {
            // process() only throws when it is misused (for example a block size that no
            // longer matches). Stop using the engine until dsp() sets it up again.
            state->ready = false;
        }
    }

    // Fallback: pass the signal through. Pd may use one buffer for both input and output.
    if (out != in) {
        std::memcpy(out, in, n * sizeof(t_sample));
    }
    return w + 6;
}

/**
 * @brief DSP method: Pd calls it whenever it rebuilds the DSP chain (DSP switched on, or the
 *        block size or sample rate changed).
 *
 * It sets the engine up again when the block size or the sample rate is not the one it was built
 * for, then registers the perform routine. It runs outside the audio callback, so it may
 * allocate.
 * @param x The object.
 * @param sp Signal descriptors: sp[0] is IN, sp[1] is KERNEL and sp[2] is the output.
 */
static void gyrus_conv_dsp(t_gyrus_conv *x, t_signal **sp) {
    GyrusConvState *state = x->state;
    if (state != nullptr) {
        const size_t blockSize = static_cast<size_t>(sp[0]->s_n);
        const double sampleRate = static_cast<double>(sp[0]->s_sr);
        state->blockSize = blockSize;
        state->sampleRate = sampleRate;

        if (!state->ready || state->builtBlockSize != blockSize || state->builtRate != sampleRate ||
            state->builtStream != state->streamMode) {
            gyrus_conv_rebuild(x);
        }
    }

    dsp_add(gyrus_conv_perform, 5, x, sp[0]->s_vec, sp[1]->s_vec, sp[2]->s_vec,
            static_cast<t_int>(sp[0]->s_n));
}

/** @brief Message "stream": use the signal at the KERNEL inlet as the kernel. */
static void gyrus_conv_stream(t_gyrus_conv *x) {
    gyrus_conv_select(x, true, false, nullptr, 0.0, std::string());
}

/** @brief Message "file": use the fixed kernel (the last file that was loaded, or the built-in). */
static void gyrus_conv_file(t_gyrus_conv *x) {
    gyrus_conv_select(x, false, false, nullptr, 0.0, std::string());
}

/** @brief True if a folder name can be put between braces in a Tcl command as it is. */
static bool safeForTcl(const std::string &text) {
    return text.find_first_of("{}\\") == std::string::npos;
}

/** @brief Message "bang": open the dialog that chooses the WAV file; the answer is "callback". */
static void gyrus_conv_bang(t_gyrus_conv *x) {
    GyrusConvState *state = x->state;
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
static void gyrus_conv_callback(t_gyrus_conv *x, t_symbol *, int argc, t_atom *argv) {
    if (x->state == nullptr)
        return;
    if (argc != 1 || argv[0].a_type != A_SYMBOL) {
        pd_error(x, "gyrus.conv~: the file dialog gave a file name that cannot be read");
        return;
    }

    const std::string path = argv[0].a_w.w_symbol->s_name;
    try {
        gyrus::WavData wav = gyrus::readWavFile(path, kMaxKernelSeconds);
        const std::string name = nameOf(path);

        logpost(
            x, PD_NORMAL,
            "gyrus.conv~: read %s: %lu samples at %.0f Hz (%.2f s, %lu channel(s), first one used)",
            name.c_str(), static_cast<unsigned long>(wav.samples.size()), wav.sampleRate,
            static_cast<double>(wav.samples.size()) / wav.sampleRate,
            static_cast<unsigned long>(wav.channels));
        if (wav.truncated) {
            logpost(
                x, PD_NORMAL,
                "gyrus.conv~: warning: %s is longer than %.0f s, only the first %.0f s are used",
                name.c_str(), kMaxKernelSeconds, kMaxKernelSeconds);
        }

        x->state->dialogDir = folderOf(path);
        gyrus_conv_select(x, false, true, &wav.samples, wav.sampleRate, name);
    } catch (const std::exception &e) {
        pd_error(x, "gyrus.conv~: cannot use '%s': %s", path.c_str(), e.what());
    }
}

/**
 * @brief Constructor: create the object, its KERNEL inlet, its signal outlet and its C++ state.
 *
 * The kernel is not built here, because the sample rate is only known once Pd calls the dsp
 * method.
 * @return The new object. It is returned even if the state could not be allocated, in which case
 *         it only passes the signal through.
 */
static void *gyrus_conv_new(t_symbol *, int argc, t_atom *argv) {
    t_gyrus_conv *x = reinterpret_cast<t_gyrus_conv *>(pd_new(gyrus_conv_class));
    x->x_f = 0;
    x->canvas = canvas_getcurrent();
    x->bindName = nullptr;
    x->state = nullptr;

    // Inlets: IN is the main one (created by pd_new for CLASS_MAINSIGNALIN), then KERNEL.
    inlet_new(&x->x_obj, &x->x_obj.ob_pd, &s_signal, &s_signal);
    outlet_new(&x->x_obj, &s_signal);

    // The file dialog answers to a symbol that is bound to this object.
    char name[64];
    std::snprintf(name, sizeof(name), "gyrus_conv_%lx",
                  static_cast<unsigned long>(reinterpret_cast<std::uintptr_t>(x)));
    x->bindName = gensym(name);
    pd_bind(&x->x_obj.ob_pd, x->bindName);

    try {
        x->state = new GyrusConvState();
    } catch (const std::exception &e) {
        pd_error(x, "gyrus.conv~: cannot allocate the object state: %s", e.what());
        return x;
    }

    // Creation argument: window_ms. A wrong one is reported and replaced by its default.
    if (argc > 1)
        pd_error(x, "gyrus.conv~: only 1 argument is used: [window_ms]");
    double windowMs = kDefaultWindowMs;
    if (argc >= 1) {
        if (argv[0].a_type == A_FLOAT) {
            windowMs = static_cast<double>(argv[0].a_w.w_float);
        } else {
            pd_error(x, "gyrus.conv~: window_ms must be a number, using %.0f", kDefaultWindowMs);
        }
    }
    if (!(windowMs >= 1.0 && windowMs <= kMaxKernelSeconds * 1000.0)) {
        pd_error(x, "gyrus.conv~: window_ms must be between 1 and %.0f, using %.0f",
                 kMaxKernelSeconds * 1000.0, kDefaultWindowMs);
        windowMs = kDefaultWindowMs;
    }
    x->state->windowMs = windowMs;

    post("gyrus.conv~ version %s", gyrus::version().c_str());
    return x;
}

/**
 * @brief Destructor: release the dialog binding and the C++ state of the object.
 * @param x The object being deleted.
 */
static void gyrus_conv_free(t_gyrus_conv *x) {
    if (x->bindName != nullptr)
        pd_unbind(&x->x_obj.ob_pd, x->bindName);
    x->bindName = nullptr;
    delete x->state;
    x->state = nullptr;
}

/**
 * @brief Entry point that Pd calls when it loads the external. The name is the Pd mangling of
 *        "gyrus.conv~" ("." becomes "0x2e" and "~" becomes "_tilde").
 */
extern "C" void setup_gyrus0x2econv_tilde(void) {
    gyrus_conv_class =
        class_new(gensym("gyrus.conv~"), reinterpret_cast<t_newmethod>(gyrus_conv_new),
                  reinterpret_cast<t_method>(gyrus_conv_free), sizeof(t_gyrus_conv), CLASS_DEFAULT,
                  A_GIMME, A_NULL);

    // Let the first inlet accept signals.
    CLASS_MAINSIGNALIN(gyrus_conv_class, t_gyrus_conv, x_f);

    // A_CANT marks the dsp method as callable by Pd only, never by a message from a patch.
    class_addmethod(gyrus_conv_class, reinterpret_cast<t_method>(gyrus_conv_dsp), gensym("dsp"),
                    A_CANT, A_NULL);

    class_addbang(gyrus_conv_class, reinterpret_cast<t_method>(gyrus_conv_bang));
    class_addmethod(gyrus_conv_class, reinterpret_cast<t_method>(gyrus_conv_stream),
                    gensym("stream"), A_NULL);
    class_addmethod(gyrus_conv_class, reinterpret_cast<t_method>(gyrus_conv_file), gensym("file"),
                    A_NULL);

    // The answer of the file dialog (see gyrus_conv_bang()).
    class_addmethod(gyrus_conv_class, reinterpret_cast<t_method>(gyrus_conv_callback),
                    gensym("callback"), A_GIMME, A_NULL);
}
