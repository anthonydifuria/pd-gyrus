// gyrus.conv~ - Pure Data external that convolves its input signal with a kernel, using the
// Gyrus core library.
//
// For now the kernel is a built-in synthetic reverb tail (gyrus::makeDefaultKernel()). It is
// built for the sample rate of the patch, so it always lasts at least half a second. Loading
// kernels from files or Pd arrays is on the roadmap.

#include <m_pd.h>

#include <cstddef>
#include <cstring>
#include <exception>
#include <vector>

#include "gyrus/convolution/OverlapAddConvolutionEngine.h"
#include "gyrus/kernel/KernelUtils.h"
#include "gyrus/version.h"

// The engine processes single-precision samples, so Pd must be built with 32-bit signals.
static_assert(sizeof(t_sample) == sizeof(float),
              "gyrus.conv~ supports single-precision Pd builds only");

namespace {

/**
 * @brief C++ state of one gyrus.conv~ object.
 *
 * It lives in its own heap-allocated struct instead of inside the Pd object, because Pd
 * allocates the object as plain zeroed memory and never runs C++ constructors or destructors.
 */
struct GyrusConvState {
    gyrus::OverlapAddConvolutionEngine engine; // Does the actual convolution
    double sampleRate = 0.0;                   // Sample rate the engine's kernel was built for
    bool ready = false; // True while the engine matches the DSP block size and sample rate
};

} // namespace

/** @brief Instance data of one gyrus.conv~ object: a Pd object header plus a state pointer. */
struct t_gyrus_conv {
    t_object x_obj;        // Pd object header; must be the first member
    t_float x_f;           // Receives plain floats sent to the signal inlet (required by Pd)
    GyrusConvState *state; // Owned: created in gyrus_conv_new(), deleted in gyrus_conv_free()
};

static t_class *gyrus_conv_class;

/**
 * @brief Audio callback (Pd's "perform routine"): convolve one DSP block.
 *
 * It runs on the audio thread, so it never allocates and never lets an exception escape into
 * Pd's C code. When the engine is not ready, the input is passed through unchanged.
 * @param w Argument array built by dsp_add(): w[1] is the object, w[2] the input buffer, w[3]
 *        the output buffer and w[4] the number of samples in the block.
 * @return Pointer to the next entry of the DSP chain.
 */
static t_int *gyrus_conv_perform(t_int *w) {
    t_gyrus_conv *x = reinterpret_cast<t_gyrus_conv *>(w[1]);
    const t_sample *in = reinterpret_cast<const t_sample *>(w[2]);
    t_sample *out = reinterpret_cast<t_sample *>(w[3]);
    const size_t n = static_cast<size_t>(w[4]);

    GyrusConvState *state = x->state;
    if (state != nullptr && state->ready) {
        try {
            state->engine.process(in, out, n);
            return w + 5;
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
    return w + 5;
}

/**
 * @brief DSP method: Pd calls it whenever it rebuilds the DSP chain (DSP switched on, or the
 *        block size or sample rate changed).
 *
 * It makes sure the engine matches the current DSP block size and sample rate, building the
 * kernel for that sample rate and re-initializing the engine when needed, then registers the
 * perform routine. It runs outside the audio callback, so it may allocate.
 * @param x The object.
 * @param sp Signal descriptors: sp[0] is the input signal and sp[1] the output signal.
 */
static void gyrus_conv_dsp(t_gyrus_conv *x, t_signal **sp) {
    GyrusConvState *state = x->state;
    const size_t blockSize = static_cast<size_t>(sp[0]->s_n);
    const double sampleRate = static_cast<double>(sp[0]->s_sr);

    // The kernel is built for one sample rate and the engine for one block size, so set the
    // engine up again whenever either of them has changed.
    if (state != nullptr && (!state->ready || state->engine.getBlockSize() != blockSize ||
                             state->sampleRate != sampleRate)) {
        state->ready = false;
        try {
            const std::vector<float> kernel = gyrus::makeDefaultKernel(sampleRate);
            state->engine.initialize(kernel.data(), kernel.size(), blockSize);
            state->sampleRate = sampleRate;
            state->ready = true;
            logpost(x, PD_NORMAL,
                    "gyrus.conv~: kernel of %.0f ms (%lu samples at %.0f Hz), block size %lu",
                    1000.0 * static_cast<double>(kernel.size()) / sampleRate,
                    static_cast<unsigned long>(kernel.size()), sampleRate,
                    static_cast<unsigned long>(blockSize));
        } catch (const std::exception &e) {
            pd_error(x, "gyrus.conv~: cannot set up the convolution engine: %s", e.what());
        }
    }

    dsp_add(gyrus_conv_perform, 4, x, sp[0]->s_vec, sp[1]->s_vec, static_cast<t_int>(sp[0]->s_n));
}

/**
 * @brief Constructor: create the object, its signal outlet and its C++ state.
 *
 * The kernel is not built here, because the sample rate is only known once Pd calls the dsp
 * method.
 * @return The new object. It is returned even if the state could not be allocated, in which case
 *         it only passes the signal through.
 */
static void *gyrus_conv_new() {
    t_gyrus_conv *x = reinterpret_cast<t_gyrus_conv *>(pd_new(gyrus_conv_class));
    outlet_new(&x->x_obj, &s_signal);
    x->x_f = 0;
    x->state = nullptr;

    try {
        x->state = new GyrusConvState();
    } catch (const std::exception &e) {
        pd_error(x, "gyrus.conv~: cannot allocate the object state: %s", e.what());
    }

    post("gyrus.conv~ version %s", gyrus::version().c_str());
    return x;
}

/**
 * @brief Destructor: release the C++ state of the object.
 * @param x The object being deleted.
 */
static void gyrus_conv_free(t_gyrus_conv *x) {
    delete x->state;
    x->state = nullptr;
}

/**
 * @brief Entry point that Pd calls when it loads the external. The name is the Pd mangling of
 *        "gyrus.conv~" ("." becomes "0x2e" and "~" becomes "_tilde").
 */
extern "C" void setup_gyrus0x2econv_tilde(void) {
    gyrus_conv_class = class_new(
        gensym("gyrus.conv~"), reinterpret_cast<t_newmethod>(gyrus_conv_new),
        reinterpret_cast<t_method>(gyrus_conv_free), sizeof(t_gyrus_conv), CLASS_DEFAULT, A_NULL);

    // Let the first inlet accept signals.
    CLASS_MAINSIGNALIN(gyrus_conv_class, t_gyrus_conv, x_f);

    // A_CANT marks the dsp method as callable by Pd only, never by a message from a patch.
    class_addmethod(gyrus_conv_class, reinterpret_cast<t_method>(gyrus_conv_dsp), gensym("dsp"),
                    A_CANT, A_NULL);
}
