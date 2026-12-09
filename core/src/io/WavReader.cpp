#include "gyrus/io/WavReader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace gyrus {

namespace {

constexpr std::uint16_t kFormatPcm = 1;
constexpr std::uint16_t kFormatFloat = 3;
constexpr std::uint16_t kFormatExtensible = 0xFFFE;

// Size of the part of the "fmt " chunk that is parsed: the base format (16 bytes), the size of
// the extension (2), the valid bits (2), the channel mask (4) and the sub-format GUID (16).
constexpr size_t kFmtParsedSize = 40;

// The last 14 bytes of the GUID of every standard sub-format (the first two are the format tag).
constexpr unsigned char kGuidSuffix[14] = {0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80,
                                           0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};

// Bytes read from the file at a time while decoding.
constexpr size_t kReadChunkBytes = 65536;

enum class Encoding { Unsigned8, Signed16, Signed24, Signed32, Float32, Float64 };

struct Format {
    Encoding encoding = Encoding::Signed16;
    size_t channels = 0;
    double sampleRate = 0.0;
    size_t blockAlign = 0; // Bytes per frame (all channels)
};

std::uint16_t readU16(const unsigned char *p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

std::uint32_t readU32(const unsigned char *p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint64_t readU64(const unsigned char *p) {
    return static_cast<std::uint64_t>(readU32(p)) |
           (static_cast<std::uint64_t>(readU32(p + 4)) << 32);
}

[[noreturn]] void fail(const std::string &message) {
    throw std::runtime_error("WAV: " + message);
}

/** @brief Read exactly `count` bytes, or fail. */
void readExactly(std::istream &in, unsigned char *destination, size_t count, const char *what) {
    in.read(reinterpret_cast<char *>(destination), static_cast<std::streamsize>(count));
    if (static_cast<size_t>(in.gcount()) != count)
        fail(std::string("the file ends inside ") + what);
}

/** @brief Skip `count` bytes, or fail if the stream ends first. */
void skipBytes(std::istream &in, std::uint64_t count, const char *what) {
    while (count > 0) {
        const std::uint64_t step =
            std::min<std::uint64_t>(count, std::numeric_limits<std::streamsize>::max());
        in.ignore(static_cast<std::streamsize>(step));
        if (static_cast<std::uint64_t>(in.gcount()) != step)
            fail(std::string("the file ends inside ") + what);
        count -= step;
    }
}

/** @brief Parse the content of a "fmt " chunk (at least 16 bytes of it are in `bytes`). */
Format parseFormat(const unsigned char *bytes, size_t chunkSize) {
    std::uint16_t tag = readU16(bytes);
    const std::uint16_t channels = readU16(bytes + 2);
    const std::uint32_t sampleRate = readU32(bytes + 4);
    const std::uint16_t blockAlign = readU16(bytes + 12);
    const std::uint16_t bits = readU16(bytes + 14);

    if (tag == kFormatExtensible) {
        if (chunkSize < kFmtParsedSize)
            fail("the extensible \"fmt \" chunk is too short");
        if (std::memcmp(bytes + 26, kGuidSuffix, sizeof(kGuidSuffix)) != 0)
            fail("unsupported extensible sub-format");
        tag = readU16(bytes + 24);
    }

    Format format;
    if (tag == kFormatPcm) {
        switch (bits) {
            case 8:
                format.encoding = Encoding::Unsigned8;
                break;
            case 16:
                format.encoding = Encoding::Signed16;
                break;
            case 24:
                format.encoding = Encoding::Signed24;
                break;
            case 32:
                format.encoding = Encoding::Signed32;
                break;
            default:
                fail("unsupported PCM bit depth (" + std::to_string(bits) +
                     "); use 8, 16, 24 or 32 bits");
        }
    } else if (tag == kFormatFloat) {
        if (bits == 32)
            format.encoding = Encoding::Float32;
        else if (bits == 64)
            format.encoding = Encoding::Float64;
        else
            fail("unsupported float bit depth (" + std::to_string(bits) + ")");
    } else {
        fail("unsupported format (tag " + std::to_string(tag) +
             "); only PCM and float WAV files can be read");
    }

    if (channels == 0)
        fail("the file has no channels");
    if (sampleRate == 0)
        fail("the sample rate is 0");

    format.channels = channels;
    format.sampleRate = static_cast<double>(sampleRate);
    format.blockAlign = static_cast<size_t>(channels) * (bits / 8u);
    if (blockAlign != format.blockAlign)
        fail("the block alignment of the file does not match its format");
    return format;
}

/** @brief Convert the sample at the start of `p` to a float. */
float decodeSample(const unsigned char *p, Encoding encoding) {
    switch (encoding) {
        case Encoding::Unsigned8:
            return (static_cast<float>(p[0]) - 128.0f) / 128.0f;
        case Encoding::Signed16: {
            int value = readU16(p);
            if (value >= 32768)
                value -= 65536;
            return static_cast<float>(value) / 32768.0f;
        }
        case Encoding::Signed24: {
            int value = p[0] | (p[1] << 8) | (p[2] << 16);
            if (value >= 8388608)
                value -= 16777216;
            return static_cast<float>(value) / 8388608.0f;
        }
        case Encoding::Signed32: {
            std::int64_t value = readU32(p);
            if (value >= 2147483648LL)
                value -= 4294967296LL;
            return static_cast<float>(static_cast<double>(value) / 2147483648.0);
        }
        case Encoding::Float32: {
            const std::uint32_t bits = readU32(p);
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            return std::isfinite(value) ? value : 0.0f;
        }
        case Encoding::Float64: {
            const std::uint64_t bits = readU64(p);
            double value;
            std::memcpy(&value, &bits, sizeof(value));
            const float narrowed = static_cast<float>(value);
            return std::isfinite(narrowed) ? narrowed : 0.0f;
        }
    }
    return 0.0f;
}

} // namespace

WavData readWav(std::istream &in, double maxSeconds) {
    if (!(maxSeconds > 0.0))
        throw std::invalid_argument("maxSeconds must be > 0");

    // File header: "RIFF", the size of the rest (not used: many programs get it wrong), "WAVE".
    unsigned char header[12];
    readExactly(in, header, sizeof(header), "the file header");
    if (std::memcmp(header, "RIFF", 4) != 0) {
        if (std::memcmp(header, "RF64", 4) == 0 || std::memcmp(header, "BW64", 4) == 0)
            fail("RF64 / BW64 files are not supported");
        fail("this is not a WAV file (no RIFF header)");
    }
    if (std::memcmp(header + 8, "WAVE", 4) != 0)
        fail("this is not a WAV file (the RIFF file is not of type WAVE)");

    bool haveFormat = false;
    Format format;

    // Chunks: a 4-byte id, a 4-byte size, the content, and one padding byte if the size is odd.
    for (;;) {
        unsigned char chunkHeader[8];
        in.read(reinterpret_cast<char *>(chunkHeader), sizeof(chunkHeader));
        if (static_cast<size_t>(in.gcount()) != sizeof(chunkHeader)) {
            fail(haveFormat ? "the file has no audio data" : "the file has no \"fmt \" chunk");
        }
        const std::uint32_t chunkSize = readU32(chunkHeader + 4);

        if (std::memcmp(chunkHeader, "fmt ", 4) == 0) {
            if (chunkSize < 16)
                fail("the \"fmt \" chunk is too short");
            unsigned char bytes[kFmtParsedSize] = {};
            const size_t used = std::min<size_t>(chunkSize, kFmtParsedSize);
            readExactly(in, bytes, used, "the \"fmt \" chunk");
            format = parseFormat(bytes, chunkSize);
            haveFormat = true;
            skipBytes(in, (chunkSize - used) + (chunkSize & 1u), "the \"fmt \" chunk");
            continue;
        }

        if (std::memcmp(chunkHeader, "data", 4) == 0) {
            if (!haveFormat)
                fail("the \"data\" chunk comes before the \"fmt \" chunk");

            // The longest audio wanted, in frames.
            const double wanted = std::floor(maxSeconds * format.sampleRate);
            const size_t maxFrames = wanted >= static_cast<double>(kMaxWavFrames)
                                         ? kMaxWavFrames
                                         : std::max<size_t>(1, static_cast<size_t>(wanted));

            // A size of 0 or 0xFFFFFFFF means "until the end of the stream".
            const bool sizeKnown = chunkSize != 0 && chunkSize != 0xFFFFFFFFu;
            std::uint64_t bytesLeft =
                sizeKnown ? chunkSize : std::numeric_limits<std::uint64_t>::max();

            WavData result;
            result.sampleRate = format.sampleRate;
            result.channels = format.channels;

            std::vector<unsigned char> buffer;
            const size_t framesPerRead = std::max<size_t>(1, kReadChunkBytes / format.blockAlign);
            buffer.resize(framesPerRead * format.blockAlign);

            while (result.samples.size() < maxFrames && bytesLeft >= format.blockAlign) {
                size_t frames = std::min(framesPerRead, maxFrames - result.samples.size());
                if (sizeKnown)
                    frames = std::min<std::uint64_t>(frames, bytesLeft / format.blockAlign);

                in.read(reinterpret_cast<char *>(buffer.data()),
                        static_cast<std::streamsize>(frames * format.blockAlign));
                const size_t got = static_cast<size_t>(in.gcount()) / format.blockAlign;
                for (size_t f = 0; f < got; ++f) {
                    result.samples.push_back(
                        decodeSample(buffer.data() + f * format.blockAlign, format.encoding));
                }
                if (sizeKnown)
                    bytesLeft -= static_cast<std::uint64_t>(got) * format.blockAlign;
                if (got < frames)
                    break; // The file ends before the data chunk says it does.
            }

            if (result.samples.empty())
                fail("the file has no audio data");

            // More audio follows if the data chunk says so (or has no size) and the file goes on.
            if (result.samples.size() == maxFrames && bytesLeft >= format.blockAlign)
                result.truncated = in.peek() != std::char_traits<char>::eof();
            return result;
        }

        // Any other chunk (LIST, fact, cue, smpl, ...) is not needed.
        skipBytes(in, static_cast<std::uint64_t>(chunkSize) + (chunkSize & 1u), "a chunk");
    }
}

WavData readWavFile(const std::string &path, double maxSeconds) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("WAV: cannot open the file '" + path + "'");
    return readWav(file, maxSeconds);
}

} // namespace gyrus
