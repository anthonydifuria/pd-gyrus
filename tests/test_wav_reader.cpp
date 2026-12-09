#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gyrus/io/WavReader.h"

namespace {

using Bytes = std::vector<unsigned char>;
using Catch::Matchers::ContainsSubstring;

void put16(Bytes &out, std::uint32_t value) {
    out.push_back(static_cast<unsigned char>(value & 0xFF));
    out.push_back(static_cast<unsigned char>((value >> 8) & 0xFF));
}

void put32(Bytes &out, std::uint32_t value) {
    put16(out, value & 0xFFFF);
    put16(out, value >> 16);
}

void putText(Bytes &out, const char *text) {
    out.insert(out.end(), text, text + 4);
}

/**
 * @brief A chunk: id, size, body and the padding byte of an odd size.
 * @param declaredSize The size written in the header; -1 means the real size of the body.
 */
Bytes chunk(const char *id, const Bytes &body, std::int64_t declaredSize = -1, bool pad = true) {
    Bytes out;
    putText(out, id);
    put32(out, declaredSize < 0 ? static_cast<std::uint32_t>(body.size())
                                : static_cast<std::uint32_t>(declaredSize));
    out.insert(out.end(), body.begin(), body.end());
    if (pad && body.size() % 2 != 0)
        out.push_back(0);
    return out;
}

/** @brief The body of a "fmt " chunk of 16 bytes. */
Bytes fmtBody(std::uint32_t tag, std::uint32_t channels, std::uint32_t rate, std::uint32_t bits,
              std::uint32_t blockAlign = 0) {
    Bytes out;
    put16(out, tag);
    put16(out, channels);
    put32(out, rate);
    const std::uint32_t align = blockAlign != 0 ? blockAlign : channels * (bits / 8);
    put32(out, rate * align);
    put16(out, align);
    put16(out, bits);
    return out;
}

/** @brief The body of a WAVE_FORMAT_EXTENSIBLE "fmt " chunk of 40 bytes. */
Bytes extensibleBody(std::uint32_t subTag, std::uint32_t channels, std::uint32_t rate,
                     std::uint32_t bits, bool standardGuid = true) {
    Bytes out = fmtBody(0xFFFE, channels, rate, bits);
    put16(out, 22);   // Size of the extension
    put16(out, bits); // Valid bits
    put32(out, 0);    // Channel mask
    put16(out, subTag);
    const unsigned char suffix[14] = {0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80,
                                      0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
    for (unsigned char byte : suffix)
        out.push_back(standardGuid ? byte : static_cast<unsigned char>(byte ^ 0x55));
    return out;
}

/** @brief A file made of the given chunks, in order. */
Bytes riff(const std::vector<Bytes> &chunks, const char *type = "WAVE",
           const char *magic = "RIFF") {
    Bytes body;
    putText(body, type);
    for (const Bytes &c : chunks)
        body.insert(body.end(), c.begin(), c.end());
    Bytes out;
    putText(out, magic);
    put32(out, static_cast<std::uint32_t>(body.size()));
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

gyrus::WavData parse(const Bytes &file,
                     double maxSeconds = std::numeric_limits<double>::infinity()) {
    std::istringstream stream(std::string(file.begin(), file.end()));
    return gyrus::readWav(stream, maxSeconds);
}

Bytes samples16(const std::vector<int> &values) {
    Bytes out;
    for (int value : values)
        put16(out, static_cast<std::uint32_t>(value) & 0xFFFF);
    return out;
}

Bytes simple16(const std::vector<int> &values, std::uint32_t rate = 44100) {
    return riff({chunk("fmt ", fmtBody(1, 1, rate, 16)), chunk("data", samples16(values))});
}

Bytes floatBytes(const std::vector<float> &values) {
    Bytes out;
    for (float value : values) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        put32(out, bits);
    }
    return out;
}

Bytes doubleBytes(const std::vector<double> &values) {
    Bytes out;
    for (double value : values) {
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        put32(out, static_cast<std::uint32_t>(bits & 0xFFFFFFFFu));
        put32(out, static_cast<std::uint32_t>(bits >> 32));
    }
    return out;
}

} // namespace

TEST_CASE("PCM 16 bit mono is scaled to the range from -1 up to just below 1", "[wav]") {
    const gyrus::WavData wav = parse(simple16({0, 16384, -16384, 32767, -32768}, 48000));
    REQUIRE(wav.samples.size() == 5);
    CHECK(wav.sampleRate == 48000.0);
    CHECK(wav.channels == 1);
    CHECK_FALSE(wav.truncated);
    CHECK(wav.samples[0] == 0.0f);
    CHECK(wav.samples[1] == 0.5f);
    CHECK(wav.samples[2] == -0.5f);
    CHECK(wav.samples[3] == 32767.0f / 32768.0f);
    CHECK(wav.samples[4] == -1.0f);
}

TEST_CASE("PCM 8 bit is unsigned with 128 as zero", "[wav]") {
    const Bytes file =
        riff({chunk("fmt ", fmtBody(1, 1, 8000, 8)), chunk("data", {128, 255, 0, 192})});
    const gyrus::WavData wav = parse(file);
    REQUIRE(wav.samples.size() == 4);
    CHECK(wav.samples[0] == 0.0f);
    CHECK(wav.samples[1] == 127.0f / 128.0f);
    CHECK(wav.samples[2] == -1.0f);
    CHECK(wav.samples[3] == 0.5f);
}

TEST_CASE("PCM 24 bit is signed and sign-extended", "[wav]") {
    const std::vector<std::int32_t> values = {0, 4194304, -4194304, 8388607, -8388608, -1};
    Bytes data;
    for (std::int32_t value : values) {
        const std::uint32_t bits = static_cast<std::uint32_t>(value) & 0xFFFFFFu;
        data.push_back(static_cast<unsigned char>(bits & 0xFF));
        data.push_back(static_cast<unsigned char>((bits >> 8) & 0xFF));
        data.push_back(static_cast<unsigned char>((bits >> 16) & 0xFF));
    }
    const gyrus::WavData wav =
        parse(riff({chunk("fmt ", fmtBody(1, 1, 44100, 24)), chunk("data", data)}));
    REQUIRE(wav.samples.size() == values.size());
    CHECK(wav.samples[0] == 0.0f);
    CHECK(wav.samples[1] == 0.5f);
    CHECK(wav.samples[2] == -0.5f);
    CHECK(wav.samples[3] == 8388607.0f / 8388608.0f);
    CHECK(wav.samples[4] == -1.0f);
    CHECK(wav.samples[5] == -1.0f / 8388608.0f);
}

TEST_CASE("PCM 32 bit is signed", "[wav]") {
    const std::vector<std::int64_t> values = {0, 1073741824, -1073741824, 2147483647,
                                              -2147483648LL};
    Bytes data;
    for (std::int64_t value : values)
        put32(data, static_cast<std::uint32_t>(static_cast<std::uint64_t>(value) & 0xFFFFFFFFu));
    const gyrus::WavData wav =
        parse(riff({chunk("fmt ", fmtBody(1, 1, 44100, 32)), chunk("data", data)}));
    REQUIRE(wav.samples.size() == values.size());
    CHECK(wav.samples[0] == 0.0f);
    CHECK(wav.samples[1] == 0.5f);
    CHECK(wav.samples[2] == -0.5f);
    CHECK(wav.samples[3] == 1.0f); // 2147483647 / 2^31 rounds to 1 in single precision
    CHECK(wav.samples[4] == -1.0f);
}

TEST_CASE("Float 32 and 64 bit samples are kept as they are", "[wav]") {
    SECTION("32 bit") {
        const Bytes file = riff({chunk("fmt ", fmtBody(3, 1, 96000, 32)),
                                 chunk("data", floatBytes({0.25f, -1.5f, 3.0f}))});
        const gyrus::WavData wav = parse(file);
        REQUIRE(wav.samples.size() == 3);
        CHECK(wav.sampleRate == 96000.0);
        CHECK(wav.samples[0] == 0.25f);
        CHECK(wav.samples[1] == -1.5f);
        CHECK(wav.samples[2] == 3.0f);
    }
    SECTION("64 bit") {
        const Bytes file = riff({chunk("fmt ", fmtBody(3, 1, 44100, 64)),
                                 chunk("data", doubleBytes({0.125, -2.0, 0.1}))});
        const gyrus::WavData wav = parse(file);
        REQUIRE(wav.samples.size() == 3);
        CHECK(wav.samples[0] == 0.125f);
        CHECK(wav.samples[1] == -2.0f);
        CHECK(wav.samples[2] == 0.1f);
    }
}

TEST_CASE("Float samples that are not finite become zero", "[wav]") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const Bytes file32 = riff({chunk("fmt ", fmtBody(3, 1, 44100, 32)),
                               chunk("data", floatBytes({1.0f, nan, -inf, inf, 0.5f}))});
    const gyrus::WavData wav32 = parse(file32);
    REQUIRE(wav32.samples.size() == 5);
    CHECK(wav32.samples == std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f, 0.5f});

    // A double that is finite but does not fit a float is infinite as a float.
    const Bytes file64 = riff({chunk("fmt ", fmtBody(3, 1, 44100, 64)),
                               chunk("data", doubleBytes({1e300, std::nan(""), 0.5}))});
    const gyrus::WavData wav64 = parse(file64);
    REQUIRE(wav64.samples.size() == 3);
    CHECK(wav64.samples == std::vector<float>{0.0f, 0.0f, 0.5f});
}

TEST_CASE("Only the first channel is returned", "[wav]") {
    // Three channels, 16 bit: (1000, -1, 7) (2000, -2, 8) (-3000, -3, 9).
    const Bytes file = riff({chunk("fmt ", fmtBody(1, 3, 44100, 16)),
                             chunk("data", samples16({1000, -1, 7, 2000, -2, 8, -3000, -3, 9}))});
    const gyrus::WavData wav = parse(file);
    CHECK(wav.channels == 3);
    CHECK(wav.samples ==
          std::vector<float>{1000.0f / 32768.0f, 2000.0f / 32768.0f, -3000.0f / 32768.0f});
}

TEST_CASE("WAVE_FORMAT_EXTENSIBLE is read like the format it contains", "[wav]") {
    SECTION("PCM, 16 bit, stereo") {
        const Bytes file = riff({chunk("fmt ", extensibleBody(1, 2, 48000, 16)),
                                 chunk("data", samples16({16384, 5, -16384, 6}))});
        const gyrus::WavData wav = parse(file);
        CHECK(wav.channels == 2);
        CHECK(wav.sampleRate == 48000.0);
        CHECK(wav.samples == std::vector<float>{0.5f, -0.5f});
    }
    SECTION("float, 32 bit") {
        const Bytes file = riff({chunk("fmt ", extensibleBody(3, 1, 44100, 32)),
                                 chunk("data", floatBytes({0.75f, -0.25f}))});
        CHECK(parse(file).samples == std::vector<float>{0.75f, -0.25f});
    }
    SECTION("an unknown sub-format is refused") {
        const Bytes file = riff({chunk("fmt ", extensibleBody(1, 1, 44100, 16, false)),
                                 chunk("data", samples16({1, 2}))});
        REQUIRE_THROWS_WITH(parse(file), ContainsSubstring("sub-format"));
    }
    SECTION("a sub-format that is not PCM or float is refused") {
        const Bytes file = riff(
            {chunk("fmt ", extensibleBody(0x55, 1, 44100, 16)), chunk("data", samples16({1, 2}))});
        REQUIRE_THROWS_WITH(parse(file), ContainsSubstring("unsupported format"));
    }
    SECTION("a short extensible header is refused") {
        Bytes shortBody = fmtBody(0xFFFE, 1, 44100, 16);
        shortBody.push_back(0);
        shortBody.push_back(0);
        const Bytes file = riff({chunk("fmt ", shortBody), chunk("data", samples16({1, 2}))});
        REQUIRE_THROWS_WITH(parse(file), ContainsSubstring("too short"));
    }
}

TEST_CASE("Other chunks are skipped, also when their size is odd", "[wav]") {
    const Bytes odd = {1, 2, 3};
    const Bytes file = riff({chunk("LIST", odd), chunk("fmt ", fmtBody(1, 1, 44100, 16)),
                             chunk("fact", {4, 0, 0, 0}), chunk("junk", odd),
                             chunk("data", samples16({100, 200, 300})), chunk("LIST", odd)});
    const gyrus::WavData wav = parse(file);
    CHECK(wav.samples ==
          std::vector<float>{100.0f / 32768.0f, 200.0f / 32768.0f, 300.0f / 32768.0f});
    CHECK_FALSE(wav.truncated);
}

TEST_CASE("A fmt chunk that is longer than needed is skipped to its end", "[wav]") {
    Bytes body = fmtBody(1, 1, 44100, 16);
    put16(body, 0); // cbSize, as written by some programs for plain PCM
    for (int i = 0; i < 5; ++i)
        body.push_back(0xEE); // Extra bytes, odd total size
    const Bytes file = riff({chunk("fmt ", body), chunk("data", samples16({16384}))});
    CHECK(parse(file).samples == std::vector<float>{0.5f});
}

TEST_CASE("A data chunk without a usable size runs to the end of the file", "[wav]") {
    const Bytes audio = samples16({1, 2, 3, 4});
    for (std::int64_t size : {std::int64_t{0xFFFFFFFFLL}, std::int64_t{0}}) {
        CAPTURE(size);
        const Bytes file =
            riff({chunk("fmt ", fmtBody(1, 1, 44100, 16)), chunk("data", audio, size)});
        const gyrus::WavData wav = parse(file);
        CHECK(wav.samples.size() == 4);
        CHECK(wav.samples[3] == 4.0f / 32768.0f);
    }
}

TEST_CASE("A data chunk that is cut short gives the whole frames that are there", "[wav]") {
    Bytes audio = samples16({1, 2, 3, 4, 5});
    audio.push_back(0x77); // Half a frame at the end
    // The chunk says 100 bytes and the file ends after 11.
    const Bytes file =
        riff({chunk("fmt ", fmtBody(1, 1, 44100, 16)), chunk("data", audio, 100, false)});
    const gyrus::WavData wav = parse(file);
    REQUIRE(wav.samples.size() == 5);
    CHECK(wav.samples[4] == 5.0f / 32768.0f);
    CHECK_FALSE(wav.truncated);
}

TEST_CASE("The audio can be limited to a number of seconds", "[wav]") {
    // A rate of 1024 Hz makes every number of seconds below exact in binary floating point.
    std::vector<int> values(100);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<int>(i);
    const Bytes known = simple16(values, 1024);
    const Bytes unknown = riff(
        {chunk("fmt ", fmtBody(1, 1, 1024, 16)), chunk("data", samples16(values), 0xFFFFFFFFLL)});

    for (const Bytes *file : {&known, &unknown}) {
        SECTION(file == &known ? "size known" : "size unknown") {
            // 64 of the 100 frames.
            gyrus::WavData wav = parse(*file, 0.0625);
            REQUIRE(wav.samples.size() == 64);
            CHECK(wav.truncated);
            CHECK(wav.samples[63] == 63.0f / 32768.0f);

            // Exactly all of them: nothing is cut.
            wav = parse(*file, 100.0 / 1024.0);
            CHECK(wav.samples.size() == 100);
            CHECK_FALSE(wav.truncated);

            // More than there is.
            wav = parse(*file, 10.0);
            CHECK(wav.samples.size() == 100);
            CHECK_FALSE(wav.truncated);

            // Always at least one frame.
            wav = parse(*file, 1e-9);
            CHECK(wav.samples.size() == 1);
            CHECK(wav.truncated);
        }
    }
}

TEST_CASE("Large files are read in pieces", "[wav]") {
    // More than the 64 KiB that are read at a time, with a frame size that does not divide it.
    const size_t frames = 50000;
    Bytes data;
    for (size_t i = 0; i < frames; ++i) {
        const std::uint32_t value = static_cast<std::uint32_t>((i * 37) % 60000);
        data.push_back(static_cast<unsigned char>(value & 0xFF));
        data.push_back(static_cast<unsigned char>((value >> 8) & 0xFF));
        data.push_back(static_cast<unsigned char>(0xAB)); // Second channel
        data.push_back(static_cast<unsigned char>(0xCD));
        data.push_back(static_cast<unsigned char>(0xEF)); // Third channel
        data.push_back(static_cast<unsigned char>(0x01));
    }
    const gyrus::WavData wav =
        parse(riff({chunk("fmt ", fmtBody(1, 3, 44100, 16)), chunk("data", data)}));
    REQUIRE(wav.samples.size() == frames);
    const auto expectedAt = [](size_t i) {
        int value = static_cast<int>((i * 37) % 60000);
        if (value >= 32768)
            value -= 65536;
        return static_cast<float>(value) / 32768.0f;
    };
    for (size_t i = 0; i < frames; i += 997) {
        CAPTURE(i);
        CHECK(wav.samples[i] == expectedAt(i));
    }
    CHECK(wav.samples[frames - 1] == expectedAt(frames - 1));
}

TEST_CASE("Files that are not supported WAV files are refused with a clear message", "[wav]") {
    const Bytes goodFmt = fmtBody(1, 1, 44100, 16);
    const Bytes goodData = samples16({1, 2, 3});

    SECTION("empty input") {
        REQUIRE_THROWS_WITH(parse({}), ContainsSubstring("ends inside the file header"));
    }
    SECTION("not a RIFF file") {
        const Bytes text(40, 'x');
        REQUIRE_THROWS_WITH(parse(text), ContainsSubstring("no RIFF header"));
    }
    SECTION("RIFF but not WAVE") {
        REQUIRE_THROWS_WITH(parse(riff({chunk("fmt ", goodFmt), chunk("data", goodData)}, "AVI ")),
                            ContainsSubstring("not of type WAVE"));
    }
    SECTION("RF64 and BW64") {
        REQUIRE_THROWS_WITH(parse(riff({chunk("fmt ", goodFmt)}, "WAVE", "RF64")),
                            ContainsSubstring("RF64"));
        REQUIRE_THROWS_WITH(parse(riff({chunk("fmt ", goodFmt)}, "WAVE", "BW64")),
                            ContainsSubstring("RF64"));
    }
    SECTION("no fmt chunk") {
        REQUIRE_THROWS_WITH(parse(riff({chunk("LIST", {1, 2})})),
                            ContainsSubstring("no \"fmt \" chunk"));
    }
    SECTION("data before fmt") {
        REQUIRE_THROWS_WITH(parse(riff({chunk("data", goodData), chunk("fmt ", goodFmt)})),
                            ContainsSubstring("comes before"));
    }
    SECTION("no data chunk") {
        REQUIRE_THROWS_WITH(parse(riff({chunk("fmt ", goodFmt)})),
                            ContainsSubstring("no audio data"));
    }
    SECTION("an empty data chunk") {
        REQUIRE_THROWS_WITH(parse(riff({chunk("fmt ", goodFmt), chunk("data", {})})),
                            ContainsSubstring("no audio data"));
    }
    SECTION("a data chunk with less than one frame") {
        REQUIRE_THROWS_WITH(parse(riff({chunk("fmt ", goodFmt), chunk("data", {1})})),
                            ContainsSubstring("no audio data"));
    }
    SECTION("a fmt chunk that is too short") {
        Bytes shortFmt(goodFmt.begin(), goodFmt.begin() + 14);
        REQUIRE_THROWS_WITH(parse(riff({chunk("fmt ", shortFmt), chunk("data", goodData)})),
                            ContainsSubstring("too short"));
    }
    SECTION("a compressed format") {
        REQUIRE_THROWS_WITH(
            parse(riff({chunk("fmt ", fmtBody(0x55, 1, 44100, 16)), chunk("data", goodData)})),
            ContainsSubstring("unsupported format"));
    }
    SECTION("unsupported bit depths") {
        REQUIRE_THROWS_WITH(
            parse(riff({chunk("fmt ", fmtBody(1, 1, 44100, 12, 2)), chunk("data", goodData)})),
            ContainsSubstring("PCM bit depth"));
        REQUIRE_THROWS_WITH(
            parse(riff({chunk("fmt ", fmtBody(3, 1, 44100, 16)), chunk("data", goodData)})),
            ContainsSubstring("float bit depth"));
    }
    SECTION("no channels") {
        REQUIRE_THROWS_WITH(
            parse(riff({chunk("fmt ", fmtBody(1, 0, 44100, 16, 2)), chunk("data", goodData)})),
            ContainsSubstring("no channels"));
    }
    SECTION("sample rate 0") {
        REQUIRE_THROWS_WITH(
            parse(riff({chunk("fmt ", fmtBody(1, 1, 0, 16, 2)), chunk("data", goodData)})),
            ContainsSubstring("sample rate is 0"));
    }
    SECTION("a block alignment that does not match") {
        REQUIRE_THROWS_WITH(
            parse(riff({chunk("fmt ", fmtBody(1, 1, 44100, 16, 4)), chunk("data", goodData)})),
            ContainsSubstring("block alignment"));
    }
    SECTION("a chunk that is longer than the file") {
        Bytes file = riff({chunk("LIST", Bytes(10, 0), 1000)});
        REQUIRE_THROWS_WITH(parse(file), ContainsSubstring("ends inside a chunk"));
    }
    SECTION("a file that ends inside the fmt chunk") {
        Bytes file = riff({chunk("fmt ", goodFmt)});
        file.resize(file.size() - 5);
        REQUIRE_THROWS_WITH(parse(file), ContainsSubstring("ends inside the \"fmt \" chunk"));
    }
}

TEST_CASE("The limit in seconds must be positive", "[wav]") {
    const Bytes file = simple16({1, 2, 3});
    CHECK_THROWS_AS(parse(file, 0.0), std::invalid_argument);
    CHECK_THROWS_AS(parse(file, -1.0), std::invalid_argument);
    CHECK_THROWS_AS(parse(file, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST_CASE("A WAV file can be read from disk", "[wav]") {
    const std::string path =
        (std::filesystem::temp_directory_path() /
         ("gyrus_test_" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".wav"))
            .string();
    {
        const Bytes file = simple16({0, 16384, -16384}, 22050);
        std::ofstream out(path, std::ios::binary);
        REQUIRE(out.good());
        out.write(reinterpret_cast<const char *>(file.data()),
                  static_cast<std::streamsize>(file.size()));
    }

    const gyrus::WavData wav = gyrus::readWavFile(path);
    CHECK(wav.sampleRate == 22050.0);
    CHECK(wav.samples == std::vector<float>{0.0f, 0.5f, -0.5f});
    std::remove(path.c_str());

    REQUIRE_THROWS_WITH(gyrus::readWavFile(path), ContainsSubstring("cannot open"));
}
