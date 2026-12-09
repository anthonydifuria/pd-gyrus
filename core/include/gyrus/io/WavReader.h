#pragma once

#include <cstddef>
#include <istream>
#include <limits>
#include <string>
#include <vector>

namespace gyrus {

/** @brief Most frames a WAV read will ever return (64M, the same limit as the kernel generators).
 */
constexpr size_t kMaxWavFrames = size_t{1} << 26;

/** @brief The audio read from a WAV file. */
struct WavData {
    /** @brief The first channel, as floats (integer formats are scaled to [-1, 1)). */
    std::vector<float> samples;

    /** @brief Sample rate of the file in Hz (> 0). */
    double sampleRate = 0.0;

    /** @brief Number of channels in the file; only the first one is read. */
    size_t channels = 0;

    /** @brief True if the file holds more audio than was read (see the maxSeconds argument). */
    bool truncated = false;
};

/**
 * @brief Read a WAV file (RIFF/WAVE) from a stream.
 *
 * Supported: PCM with 8 (unsigned), 16, 24 and 32 bits, IEEE float with 32 and 64 bits, either as
 * plain formats or inside a WAVE_FORMAT_EXTENSIBLE header, with any number of channels. Only the
 * first channel is returned. Chunks other than "fmt " and "data" are skipped. A data chunk whose
 * size is 0 or 0xFFFFFFFF (written by programs that stream to a pipe) is read to the end of the
 * stream, and a data chunk that is cut short by the end of the file gives the whole frames that
 * are there. Float samples that are not finite are replaced by 0.
 *
 * Not supported: RF64 / BW64 (files above 4 GiB), RIFX (big-endian), compressed formats (such as
 * ADPCM or MP3 inside a WAV), and bit depths other than the ones listed.
 *
 * The stream is read once, from the current position to the end of the data chunk, and only the
 * part of the audio that is needed is kept in memory.
 * @param in A stream opened in binary mode, positioned at the "RIFF" header.
 * @param maxSeconds Longest audio to return, in seconds (> 0). Longer audio is cut and
 *        WavData::truncated is set. At most kMaxWavFrames frames are returned in any case.
 * @return The audio.
 * @throws std::invalid_argument if maxSeconds is not > 0.
 * @throws std::runtime_error with a message that says what is wrong if the data is not a
 *         supported WAV file or has no audio.
 */
WavData readWav(std::istream &in, double maxSeconds = std::numeric_limits<double>::infinity());

/**
 * @brief Read a WAV file from disk; see readWav().
 * @throws std::runtime_error if the file cannot be opened or is not a supported WAV file.
 */
WavData readWavFile(const std::string &path,
                    double maxSeconds = std::numeric_limits<double>::infinity());

} // namespace gyrus
