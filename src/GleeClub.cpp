// Glee Club by ECHOSCAPE - an in-key harmonizer that grows into a choir, for MPC standalone.
//
// Inspired by single-voice "intelligent" harmonizers for guitar (one voice that follows every note, bend
// and vibrato) blended with choir generators (an arranged choir from one lead, each part its own singer,
// placed on a stage). Built to stay light enough for every standalone MPC:
//
//   input -> pitch tracker (YIN on a 4x decimated copy, updated every 256 samples)
//         -> HARMONY: one delay-line pitch shifter, shifted by an in-key interval (Key / Scale / Interval);
//            bends and vibrato carry through because the shift is a whole number of semitones per note
//         -> CHOIR: up to 6 singers, each a pitch shifter on its own interval from the Style's voicing,
//            with its own detune, timing drift, vibrato, brightness and stage position (Width / Depth);
//            a shared vowel formant filter (Oo-Ah-Ee) and breath noise make the stack sound sung;
//            HOLD freezes what the choir sings into a seamless loop (an instant pad)
//         -> SPACE: small stereo FDN reverb with an octave-up shimmer feed
//   Blend morphs harmony <-> choir, Mix sets the wet level, Dry Level the untouched signal.
//
// No sample data, no FFTs, no allocation on the audio thread.
// SPDX-License-Identifier: MIT

#include "mpc_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace
{
constexpr float kPi = 3.14159265358979f;

enum ParamIndex
{
    kMix = 0, kKey, kScale, kInterval, kBlend, kStyle, kVoices, kWidth, kDepth, kDetune, kDrift, kVibrato,
    kVowel, kFormant, kBreath, kHold, kSpace, kShimmer, kGlide, kTracking, kFallback, kHarmPan,
    kHarmLevel, kChoirLevel, kDryLevel, kOutput,
    kNoteIn, kNoteHarm, kSinging,           // display-only
    kNumParams
};

const char* const kKeys[] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };

struct ScaleDef { const char* name; int n; int steps[7]; };
const ScaleDef kScales[] = {
    { "Major",      7, { 0, 2, 4, 5, 7, 9, 11 } },
    { "Minor",      7, { 0, 2, 3, 5, 7, 8, 10 } },
    { "Dorian",     7, { 0, 2, 3, 5, 7, 9, 10 } },
    { "Mixolydian", 7, { 0, 2, 4, 5, 7, 9, 10 } },
    { "Lydian",     7, { 0, 2, 4, 6, 7, 9, 11 } },
    { "Phrygian",   7, { 0, 1, 3, 5, 7, 8, 10 } },
    { "Harm Minor", 7, { 0, 2, 3, 5, 7, 8, 11 } },
    { "Major Pent", 5, { 0, 2, 4, 7, 9 } },
    { "Minor Pent", 5, { 0, 3, 5, 7, 10 } },
    { "Chromatic",  0, {} },
};
constexpr int kNumScales = (int)(sizeof(kScales) / sizeof(kScales[0]));

// diatonic steps (7-note scales) and the plain semitone shift used for chromatic mode and chords
struct IntervalDef { const char* name; int steps; int semis; };
const IntervalDef kIntervals[] = {
    { "Oct Down", -7, -12 }, { "6th Down", -5, -9 }, { "5th Down", -4, -7 }, { "4th Down", -3, -5 }, { "3rd Down", -2, -4 },
    { "Unison", 0, 0 }, { "2nd Up", 1, 2 }, { "3rd Up", 2, 4 }, { "4th Up", 3, 5 }, { "5th Up", 4, 7 }, { "6th Up", 5, 9 },
    { "7th Up", 6, 11 }, { "Oct Up", 7, 12 }, { "10th Up", 9, 16 },
};
constexpr int kNumIntervals = (int)(sizeof(kIntervals) / sizeof(kIntervals[0]));

// choir voicings: diatonic steps for singers 1..6 (the first N are used) and their semitone fallbacks
struct StyleDef { const char* name; int steps[6]; int semis[6]; };
const StyleDef kStyles[] = {
    { "Pop Backing", { 2, 4, 7, 0, 9, -3 },      { 4, 7, 12, 0, 16, -5 } },
    { "Gospel",      { 2, 4, 6, 9, -3, 7 },      { 4, 7, 11, 16, -5, 12 } },
    { "Cathedral",   { -7, 4, 7, 2, -3, 11 },    { -12, 7, 12, 4, -5, 19 } },
    { "Unison",      { 0, 0, 7, -7, 0, 7 },      { 0, 0, 12, -12, 0, 12 } },
    { "Angels",      { 7, 9, 11, 14, 4, 7 },     { 12, 16, 19, 24, 7, 12 } },
    { "Power 5ths",  { 4, -3, 7, -7, 11, 0 },    { 7, -5, 12, -12, 19, 0 } },
    { "Thirds",      { 2, -2, 9, 5, -5, 7 },     { 4, -4, 16, 9, -9, 12 } },
    { "Monks",       { -7, -3, -14, -10, 0, -7 }, { -12, -5, -24, -17, 0, -12 } },
};
constexpr int kNumStyles = (int)(sizeof(kStyles) / sizeof(kStyles[0]));

inline float dbToGain(float dB) { return std::pow(10.0f, dB / 20.0f); }

struct Rng
{
    uint32_t s = 0x1234567u;
    float uni() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (float)(s & 0xFFFFFF) / 16777216.0f; }
    float bi() { return uni() * 2.0f - 1.0f; }
};

// ------------------------------------------------------------------ building blocks
constexpr int kBufBits = 14, kBufSize = 1 << kBufBits, kBufMask = kBufSize - 1;   // 16384 samples
constexpr int kWinTable = 1024;
float gWin[kWinTable + 1];                                                          // sin^2 window

struct Ring
{
    std::vector<float> d = std::vector<float>(kBufSize, 0.0f);
    int w = 0;
    void push(float x) { d[(size_t)w] = x; w = (w + 1) & kBufMask; }
    float read(float delay) const          // linear interpolation, delay in samples
    {
        float pos = (float)w - delay;
        while (pos < 0.0f) pos += (float)kBufSize;
        const int i = (int)pos;
        const float f = pos - (float)i;
        const float a = d[(size_t)(i & kBufMask)], b = d[(size_t)((i + 1) & kBufMask)];
        return a + (b - a) * f;
    }
    void clear() { std::fill(d.begin(), d.end(), 0.0f); }
};

// Two-tap delay-line pitch shifter with a sin^2 crossfade (taps half a grain apart).
struct Shifter
{
    float phase = 0.0f, grain = 1600.0f;
    float process(const Ring& r, float ratio, float extraDelay)
    {
        phase += (1.0f - ratio) / grain;
        phase -= std::floor(phase);
        float p2 = phase + 0.5f; if (p2 >= 1.0f) p2 -= 1.0f;
        const float g1 = gWin[(int)(phase * kWinTable)], g2 = gWin[(int)(p2 * kWinTable)];
        return r.read(2.0f + extraDelay + phase * grain) * g1 + r.read(2.0f + extraDelay + p2 * grain) * g2;
    }
};

struct Svf   // TPT state-variable filter, bandpass output
{
    float g = 0.1f, k = 1.0f, ic1 = 0.0f, ic2 = 0.0f;
    void set(float hz, float q, float sr) { g = std::tan(kPi * mpc::clamp(hz, 20.0f, 0.45f * sr) / sr); k = 1.0f / q; }
    float bp(float x)
    {
        const float a1 = 1.0f / (1.0f + g * (g + k)), a2 = g * a1;
        const float v3 = x - ic2, v1 = a1 * ic1 + a2 * v3, v2 = ic2 + g * v1;
        ic1 = 2.0f * v1 - ic1; ic2 = 2.0f * v2 - ic2;
        return v1;
    }
    void reset() { ic1 = ic2 = 0.0f; }
};

// YIN pitch tracker on a 4x decimated signal
struct PitchTracker
{
    static constexpr int kDec = 4, kWin = 384, kMaxTau = 220, kHop = 64;   // decimated samples
    float buf[2048] = {};
    int w = 0, hopCount = 0, decCount = 0;
    float decAcc = 0.0f, lp1 = 0.0f, lp2 = 0.0f, env = 0.0f, lpCoef = 0.2f, envDecay = 0.9995f;
    float srDec = 11025.0f;
    float hz = 0.0f, conf = 0.0f;
    float diff[kMaxTau + 2] = {};
    int minTau = 10;
    void prepare(float sr)
    {
        srDec = sr / kDec; minTau = std::max(2, (int)(srDec / 1200.0f));
        lpCoef = 1.0f - std::exp(-2.0f * kPi * 1600.0f / sr);
        envDecay = std::exp(-1.0f / (0.05f * sr));
        std::memset(buf, 0, sizeof(buf)); hz = 0.0f; conf = 0.0f; env = 0.0f;
    }
    bool push(float x)            // returns true when a new estimate is ready
    {
        lp1 += lpCoef * (x - lp1); lp2 += lpCoef * (lp1 - lp2);
        env = std::max(std::fabs(x), env * envDecay);
        decAcc += lp2;
        if (++decCount < kDec) return false;
        decCount = 0;
        buf[w & 2047] = decAcc * 0.25f; ++w; decAcc = 0.0f;
        if (++hopCount < kHop) return false;
        hopCount = 0;
        analyse();
        return true;
    }
    void analyse()
    {
        if (env < 0.003f) { conf = 0.0f; return; }                       // about -50 dBFS gate
        const int start = w - kWin - kMaxTau;
        float running = 0.0f;
        diff[0] = 1.0f;
        for (int tau = 1; tau <= kMaxTau; ++tau)
        {
            float s = 0.0f;
            for (int j = 0; j < kWin; ++j)
            {
                const float d = buf[(start + j) & 2047] - buf[(start + j + tau) & 2047];
                s += d * d;
            }
            running += s;
            diff[tau] = running > 0.0f ? s * (float)tau / running : 1.0f;
        }
        int best = -1;
        for (int tau = minTau; tau < kMaxTau; ++tau)
            if (diff[tau] < 0.18f && diff[tau] <= diff[tau + 1]) { best = tau; break; }
        if (best < 0)
        {
            float m = 1.0f;
            for (int tau = minTau; tau < kMaxTau; ++tau) if (diff[tau] < m) { m = diff[tau]; best = tau; }
            if (m > 0.45f || best < 1) { conf = 0.0f; return; }
        }
        const float a = diff[best - 1], b = diff[best], c = diff[best + 1];
        const float den = a - 2.0f * b + c;
        const float t = (float)best + (std::fabs(den) > 1e-9f ? 0.5f * (a - c) / den : 0.0f);
        hz = srDec / std::max(1.0f, t);
        conf = mpc::clamp(1.0f - b, 0.0f, 1.0f);
    }
};

// compact stereo FDN reverb (4 lines, Hadamard mix) with damping
struct Reverb
{
    std::vector<float> lines[4];
    int len[4] = { 1, 1, 1, 1 }, pos[4] = {};
    float lp[4] = {};
    void prepare(float sr)
    {
        const float ms[4] = { 37.1f, 41.3f, 47.9f, 53.7f };
        for (int i = 0; i < 4; ++i) { len[i] = (int)(ms[i] * 0.001f * sr * 1.6f); lines[i].assign((size_t)len[i] + 1, 0.0f); pos[i] = 0; lp[i] = 0.0f; }
    }
    void process(float inL, float inR, float decay, float damp, float& outL, float& outR)
    {
        float o[4];
        for (int i = 0; i < 4; ++i) o[i] = lines[i][(size_t)pos[i]];
        const float a = o[0] + o[1], b = o[0] - o[1], c = o[2] + o[3], d = o[2] - o[3];
        const float m[4] = { (a + c) * 0.5f, (b + d) * 0.5f, (a - c) * 0.5f, (b - d) * 0.5f };
        const float in[4] = { inL, inR, inL * 0.7f, inR * 0.7f };
        for (int i = 0; i < 4; ++i)
        {
            lp[i] += damp * (m[i] * decay - lp[i]);
            lines[i][(size_t)pos[i]] = in[i] + lp[i];
            if (++pos[i] >= len[i]) pos[i] = 0;
        }
        outL = o[0] + o[2] * 0.6f;
        outR = o[1] + o[3] * 0.6f;
    }
    void clear() { for (auto& l : lines) std::fill(l.begin(), l.end(), 0.0f); for (float& v : lp) v = 0.0f; }
};

struct Singer
{
    Shifter sh;
    float detune = 0.0f, lfoPhase = 0.0f, lfoRate = 5.0f, delayMs = 10.0f, wander = 0.0f, wanderTarget = 0.0f;
    float pan = 0.0f, bright = 0.0f, level = 1.0f, tone = 0.0f, semis = 0.0f;
};
} // namespace

class GleeClub : public mpc::Plugin
{
public:
    GleeClub() : mpc::Plugin(makeInfo())
    {
        for (int i = 0; i <= kWinTable; ++i) { const float s = std::sin(kPi * (float)i / kWinTable); gWin[i] = s * s; }
        std::vector<std::string> keys(kKeys, kKeys + 12), scales, intervals, styles;
        for (const auto& s : kScales) scales.push_back(s.name);
        for (const auto& s : kIntervals) intervals.push_back(s.name);
        for (const auto& s : kStyles) styles.push_back(s.name);

        addParam(mpc::floatParam("mix", "Mix", 0.0f, 100.0f, 100.0f, "%", 0));
        addParam(mpc::choiceParam("key", "Key", keys, 0));
        addParam(mpc::choiceParam("scale", "Scale", scales, 0));
        addParam(mpc::choiceParam("interval", "Interval", intervals, 7));
        addParam(mpc::floatParam("blend", "Blend", 0.0f, 100.0f, 35.0f, "%", 0));
        addParam(mpc::choiceParam("style", "Style", styles, 0));
        addParam(mpc::intParam("voices", "Singers", 1, 6, 4));
        addParam(mpc::floatParam("width", "Width", 0.0f, 100.0f, 70.0f, "%", 0));
        addParam(mpc::floatParam("depth", "Depth", 0.0f, 100.0f, 40.0f, "%", 0));
        addParam(mpc::floatParam("detune", "Detune", 0.0f, 100.0f, 35.0f, "%", 0));
        addParam(mpc::floatParam("drift", "Drift", 0.0f, 100.0f, 40.0f, "%", 0));
        addParam(mpc::floatParam("vibrato", "Vibrato", 0.0f, 100.0f, 25.0f, "%", 0));
        addParam(mpc::floatParam("vowel", "Vowel", 0.0f, 100.0f, 50.0f, "", 0));
        addParam(mpc::floatParam("formant", "Formant", 0.0f, 100.0f, 45.0f, "%", 0));
        addParam(mpc::floatParam("breath", "Breath", 0.0f, 100.0f, 15.0f, "%", 0));
        addParam(mpc::boolParam("hold", "Hold", false));
        addParam(mpc::floatParam("space", "Space", 0.0f, 100.0f, 35.0f, "%", 0));
        addParam(mpc::floatParam("shimmer", "Shimmer", 0.0f, 100.0f, 0.0f, "%", 0));
        addParam(mpc::floatParam("glide", "Glide", 0.0f, 100.0f, 20.0f, "%", 0));
        addParam(mpc::floatParam("tracking", "Tracking", 0.0f, 100.0f, 60.0f, "%", 0));
        addParam(mpc::choiceParam("fallback", "Chords", { "Hold Note", "Fixed Shift" }, 1));
        addParam(mpc::floatParam("harm_pan", "Harm Pan", -100.0f, 100.0f, 0.0f, "", 0));
        addParam(mpc::floatParam("harm_level", "Harm Level", -24.0f, 6.0f, 0.0f, "dB", 1));
        addParam(mpc::floatParam("choir_level", "Choir Level", -24.0f, 6.0f, 0.0f, "dB", 1));
        addParam(mpc::floatParam("dry_level", "Dry Level", -60.0f, 6.0f, 0.0f, "dB", 1));
        addParam(mpc::floatParam("output", "Output", -24.0f, 12.0f, 0.0f, "dB", 1));
        auto display = [this](mpc::Param p) { p.automatable = false; addParam(p); };
        display(mpc::intParam("note_in", "Note In", 0, 12, 12));
        display(mpc::intParam("note_harm", "Harmony Note", 0, 12, 12));
        display(mpc::intParam("singing", "Singing", 0, 6, 0));

        addPresets();
        for (int i = 0; i < 3; ++i) shown_[i] = getInt(kNoteIn + i);
    }

    void prepare(double sampleRate, int maxBlockSize) override
    {
        (void)maxBlockSize;
        sr_ = (float)sampleRate;
        tracker_.prepare(sr_);
        reverb_.prepare(sr_);
        loop_.assign((size_t)(sr_ * 1.2f), 0.0f);
        Rng r;
        for (int v = 0; v < kMaxSingers; ++v)
        {
            Singer& s = singers_[v];
            s.detune = r.bi();
            s.lfoRate = 4.4f + r.uni() * 1.8f;
            s.lfoPhase = r.uni();
            s.delayMs = 4.0f + r.uni() * 1.0f;
            s.bright = r.bi();
            s.level = 0.8f + 0.2f * r.uni();
            s.sh.grain = sr_ * (0.028f + 0.004f * (float)v);
            s.sh.phase = r.uni();
        }
        harm_.grain = sr_ * 0.030f;
        shimmerSh_.grain = sr_ * 0.045f;
        reset();
    }

    void reset() override
    {
        live_.clear(); choirIn_.clear(); revIn_.clear(); reverb_.clear();
        for (auto& f : formL_) f.reset();
        for (auto& f : formR_) f.reset();
        for (auto& s : singers_) { s.tone = 0.0f; s.semis = 0.0f; }
        holdActive_ = false;
        harmSemis_ = 0.0f;
        noteIn_ = -1;
        for (int i = 0; i < 3; ++i) shown_[i] = getInt(kNoteIn + i);
    }

    void process(mpc::ProcessContext& ctx) override
    {
        const int n = ctx.numFrames;
        if (n <= 0 || ctx.numOutputs < 2) return;
        const float* inL = (ctx.inputs && ctx.numInputs > 0) ? ctx.inputs[0] : nullptr;
        const float* inR = (ctx.inputs && ctx.numInputs > 1) ? ctx.inputs[1] : inL;

        // ---- per block
        const int key = mpc::clamp(getInt(kKey), 0, 11), scale = mpc::clamp(getInt(kScale), 0, kNumScales - 1);
        const int interval = mpc::clamp(getInt(kInterval), 0, kNumIntervals - 1), style = mpc::clamp(getInt(kStyle), 0, kNumStyles - 1);
        const int voices = mpc::clamp(getInt(kVoices), 1, kMaxSingers);
        const float blend = get(kBlend) * 0.01f, wet = get(kMix) * 0.01f;
        const float width = get(kWidth) * 0.01f, depth = get(kDepth) * 0.01f;
        const float detune = get(kDetune) * 0.01f, drift = get(kDrift) * 0.01f, vib = get(kVibrato) * 0.01f;
        const float formant = get(kFormant) * 0.01f, breath = get(kBreath) * 0.01f;
        const float space = get(kSpace) * 0.01f, shimmer = get(kShimmer) * 0.01f;
        const float glideCoef = 1.0f - std::exp(-1.0f / (sr_ * (0.002f + 0.2f * get(kGlide) * 0.01f)));
        const float confNeeded = 0.92f - 0.37f * get(kTracking) * 0.01f;
        const bool fixedFallback = getInt(kFallback) == 1;
        const float harmPan = get(kHarmPan) * 0.01f;
        const float gHarm = dbToGain(get(kHarmLevel)) * std::cos(blend * 0.5f * kPi) * 1.2f;
        const float gChoir = dbToGain(get(kChoirLevel)) * std::sin(blend * 0.5f * kPi) * 1.3f / std::sqrt((float)voices);
        const float gDry = get(kDryLevel) <= -59.5f ? 0.0f : dbToGain(get(kDryLevel));
        const float gOut = dbToGain(get(kOutput));
        const float rDecay = 0.55f + 0.4f * space, rDamp = 0.35f - 0.2f * depth, rSend = 0.25f + 0.55f * depth;
        const float hl = std::sqrt(0.5f * (1.0f - harmPan)), hr = std::sqrt(0.5f * (1.0f + harmPan));

        {   // vowel formants (Oo -> Ah -> Ee)
            const float v = get(kVowel) * 0.01f;
            static const float F[3][3] = { { 320, 800, 2240 }, { 730, 1090, 2440 }, { 280, 2250, 2900 } };
            const float t = v * 2.0f; const int i0 = t < 1.0f ? 0 : 1; const float fr = t - (float)i0;
            for (int f = 0; f < 3; ++f)
            {
                const float hz = F[i0][f] + (F[i0 + 1][f] - F[i0][f]) * fr;
                const float q = f == 0 ? 4.0f : 6.0f;
                formL_[f].set(hz, q, sr_); formR_[f].set(hz * 1.02f, q, sr_);
            }
        }
        for (int v = 0; v < voices; ++v)       // stage positions: spread, neighbours on opposite sides
        {
            const float pos = voices == 1 ? 0.0f : ((float)v / (float)(voices - 1)) * 2.0f - 1.0f;
            SingerX& s = singers_[v];
            s.pan = mpc::clamp(pos * ((v & 1) ? -1.0f : 1.0f) * width, -1.0f, 1.0f);
            s.pl = std::sqrt(0.5f * (1.0f - s.pan)); s.pr = std::sqrt(0.5f * (1.0f + s.pan));
            s.toneCoef = mpc::clamp(0.35f + 0.25f * s.bright - 0.25f * depth, 0.05f, 0.95f);
            s.baseDelay = (s.delayMs + drift * (8.0f + 22.0f * (float)v / 5.0f) + depth * 12.0f) * 0.001f * sr_;
            s.cents = s.detune * detune * 18.0f;
        }

        const bool hold = getBool(kHold);
        if (hold && !holdActive_) captureLoop();
        holdActive_ = hold;

        for (int i = 0; i < n; ++i)
        {
            const float l = inL ? inL[i] : 0.0f, r = inR ? inR[i] : 0.0f;
            const float mono = 0.5f * (l + r);
            if (tracker_.push(mono)) updateTargets(key, scale, interval, style, voices, confNeeded, fixedFallback);

            live_.push(mono);
            float choirSrc = mono;
            if (holdActive_) { choirSrc = loop_[(size_t)loopPos_]; if (++loopPos_ >= loopLen_) loopPos_ = 0; }
            choirIn_.push(choirSrc);

            // harmony voice
            harmSemis_ += glideCoef * ((float)harmTarget_ - harmSemis_);
            const float h = harm_.process(live_, std::exp2(harmSemis_ * (1.0f / 12.0f)), 0.0f);

            // choir
            float cL = 0.0f, cR = 0.0f;
            for (int v = 0; v < voices; ++v)
            {
                SingerX& s = singers_[v];
                s.semis += glideCoef * ((float)choirTarget_[v] - s.semis);
                s.lfoPhase += s.lfoRate / sr_; if (s.lfoPhase >= 1.0f) s.lfoPhase -= 1.0f;
                const float vibC = vib * 22.0f * (2.0f * gWin[(int)(s.lfoPhase * kWinTable)] - 1.0f);   // +-22 cents
                if (((sampleCount_ + (uint32_t)i + (uint32_t)v * 977u) & 8191u) == 0) s.wanderTarget = rng_.bi();
                s.wander += 0.00005f * (s.wanderTarget - s.wander);
                const float cents = s.cents + vibC + s.wander * drift * 8.0f;
                const float ratio = std::exp2((s.semis + cents * 0.01f) * (1.0f / 12.0f));
                const float dly = s.baseDelay * (1.0f + 0.3f * s.wander);
                float x = s.sh.process(choirIn_, ratio, dly) * s.level;
                s.tone += s.toneCoef * (x - s.tone);                       // each singer's own brightness
                cL += s.tone * s.pl; cR += s.tone * s.pr;
            }
            // sung colour: vowel formants + breath
            breathEnv_ += 0.002f * ((std::fabs(cL) + std::fabs(cR)) - breathEnv_);
            const float nz = rng_.bi() * breathEnv_ * breath * 0.35f;
            const float fL = formL_[0].bp(cL) * 1.2f + formL_[1].bp(cL) * 0.9f + formL_[2].bp(cL) * 0.6f;
            const float fR = formR_[0].bp(cR) * 1.2f + formR_[1].bp(cR) * 0.9f + formR_[2].bp(cR) * 0.6f;
            cL = cL + (fL * 2.2f - cL) * formant + nz;
            cR = cR + (fR * 2.2f - cR) * formant - nz;

            float wL = h * hl * gHarm + cL * gChoir, wR = h * hr * gHarm + cR * gChoir;

            // space + shimmer (octave up into the reverb)
            if (space > 0.001f || shimmer > 0.001f)
            {
                revIn_.push(0.5f * (wL + wR));
                const float sh = shimmer > 0.001f ? shimmerSh_.process(revIn_, 2.0f, 0.0f) * shimmer : 0.0f;
                float rl = 0.0f, rr = 0.0f;
                reverb_.process((wL + sh) * rSend, (wR + sh) * rSend, rDecay, rDamp, rl, rr);
                const float rg = space * 0.9f + shimmer * 0.6f;
                wL += rl * rg; wR += rr * rg;
            }
            ctx.outputs[0][i] = softClip((l * gDry + wL * wet) * gOut);
            ctx.outputs[1][i] = softClip((r * gDry + wR * wet) * gOut);
        }
        sampleCount_ += (uint32_t)n;
        lastBlock_ = n;
        showDisplays(voices);
    }

    bool formatValue(int index, float plain, std::string& out) override
    {
        const int v = (int)std::lround(plain);
        if (index == kNoteIn || index == kNoteHarm)
        {
            out = (v < 0 || v > 11) ? std::string("-") : std::string(kKeys[v]);
            return true;
        }
        if (index == kSinging) { out = v == 0 ? "quiet" : std::to_string(v) + " singing"; return true; }
        if (index == kVowel)
        {
            out = plain < 20.0f ? "Oo" : plain < 40.0f ? "Oo-Ah" : plain < 60.0f ? "Ah" : plain < 80.0f ? "Ah-Ee" : "Ee";
            return true;
        }
        if (index == kHarmPan)
        {
            out = std::fabs(plain) < 0.5f ? std::string("C") : std::string(plain < 0 ? "L" : "R") + std::to_string((int)std::lround(std::fabs(plain)));
            return true;
        }
        if (index == kDryLevel && plain <= -59.5f) { out = "Off"; return true; }
        return false;
    }

    // a tiny tag, so a state load lets the saved display values stand until what they show changes
    void saveExtraState(std::vector<uint8_t>& out) override { out.assign({ 'G', 'L', 'C', '1' }); }
    void loadExtraState(const uint8_t* data, size_t size) override { (void)data; (void)size; adoptFor_ = (int)(sr_ * 0.3f); }

private:
    static constexpr int kMaxSingers = 6;

    static float softClip(float x) { return x > 1.5f ? 1.0f : x < -1.5f ? -1.0f : x - (4.0f / 27.0f) * x * x * x; }

    // in-key shift (semitones) from note n by `steps` scale degrees
    static int scaleShift(int n, int key, int scale, int steps, int semisFallback)
    {
        const ScaleDef& sc = kScales[scale];
        if (sc.n == 0) return semisFallback;
        const int rel = ((n - key) % 12 + 12) % 12;
        int deg = 0, best = 99;
        for (int i = 0; i < sc.n; ++i) { const int d = std::abs(sc.steps[i] - rel); if (d < best) { best = d; deg = i; } }
        if (sc.n == 5) steps = (int)std::lround((float)steps * 5.0f / 7.0f);   // pentatonic: scale the step count
        const int target = deg + steps;
        const int oct = (int)std::floor((float)target / (float)sc.n);
        const int idx = target - oct * sc.n;
        return sc.steps[idx] + oct * 12 - sc.steps[deg];
    }

    void updateTargets(int key, int scale, int interval, int style, int voices, float confNeeded, bool fixedFallback)
    {
        const bool ok = tracker_.conf >= confNeeded && tracker_.hz > 40.0f && tracker_.hz < 1500.0f;
        if (ok)
        {
            const int note = (int)std::lround(69.0f + 12.0f * std::log2(tracker_.hz / 440.0f));
            noteIn_ = note;
            harmTarget_ = scaleShift(note, key, scale, kIntervals[interval].steps, kIntervals[interval].semis);
            for (int v = 0; v < voices; ++v) choirTarget_[v] = scaleShift(note, key, scale, kStyles[style].steps[v], kStyles[style].semis[v]);
        }
        else
        {
            if (tracker_.env < 0.003f) noteIn_ = -1;
            if (fixedFallback)      // chords / noise: plain semitone shifts that sound right in any key
            {
                harmTarget_ = kIntervals[interval].semis;
                for (int v = 0; v < voices; ++v) choirTarget_[v] = kStyles[style].semis[v];
            }
        }
    }

    void captureLoop()
    {
        // a loop of whole pitch periods from the last ~0.6 s, with a crossfaded seam
        const float period = tracker_.hz > 40.0f ? sr_ / tracker_.hz : sr_ * 0.01f;
        int len = (int)(std::round((sr_ * 0.6f) / period) * period);
        const int fade = (int)(sr_ * 0.04f);
        len = mpc::clamp(len, (int)(sr_ * 0.2f), (int)loop_.size() - 1);
        for (int i = 0; i < len; ++i) loop_[(size_t)i] = live_.read((float)(len - i));
        for (int i = 0; i < fade; ++i)
        {
            const float t = (float)i / (float)fade;
            const float before = live_.read((float)(len + fade - i));      // audio just before the loop start
            loop_[(size_t)(len - fade + i)] = loop_[(size_t)(len - fade + i)] * (1.0f - t) + before * t;
        }
        loopLen_ = len; loopPos_ = 0;
    }

    void showDisplays(int voices)
    {
        const int ni = noteIn_ < 0 ? 12 : ((noteIn_ % 12) + 12) % 12;                  // pitch class, 12 = none
        const int nh = noteIn_ < 0 ? 12 : (((noteIn_ + harmTarget_) % 12) + 12) % 12;
        const int sg = (tracker_.env < 0.003f && !holdActive_) ? 0 : voices;
        const int vals[3] = { ni, nh, sg };
        if (adoptFor_ > 0) { adoptFor_ -= lastBlock_; for (int i = 0; i < 3; ++i) shown_[i] = vals[i]; return; }
        for (int i = 0; i < 3; ++i)
            if (vals[i] != shown_[i]) { shown_[i] = vals[i]; set(kNoteIn + i, (float)vals[i]); }
    }

    static mpc::PluginInfo makeInfo()
    {
        mpc::PluginInfo info;
        info.name = "Glee Club";
        info.vendor = "ECHOSCAPE";
        info.uniqueId = MPC_FOURCC('E', 'G', 'l', 'c');
        info.version = 1000;
        info.isInstrument = false;
        info.numInputs = 2;
        info.numOutputs = 2;
        info.tailSamples = 48000 * 4;
        return info;
    }

    // ---------------------------------------------------------------- presets
    void addPresets()
    {
        auto prog = [this](const char* name, std::initializer_list<std::pair<int, float>> s)
        {
            std::vector<float> v((size_t)kNumParams);
            for (int i = 0; i < kNumParams; ++i) v[(size_t)i] = param(i).def;
            for (const auto& kv : s) v[(size_t)kv.first] = kv.second;
            addProgram(name, v);
        };
        // interval: 0 OctDn 1 6thDn 2 5thDn 3 4thDn 4 3rdDn 5 Uni 6 2nd 7 3rd 8 4th 9 5th 10 6th 11 7th 12 Oct 13 10th
        // style: 0 Pop 1 Gospel 2 Cathedral 3 Unison 4 Angels 5 Power 6 Thirds 7 Monks
        prog("Nashville Thirds",      { { kInterval, 7 }, { kBlend, 0 }, { kHarmPan, 25 }, { kSpace, 20 }, { kGlide, 10 } });
        prog("Dual Lead Fifths",      { { kInterval, 9 }, { kBlend, 0 }, { kHarmPan, -30 }, { kSpace, 25 }, { kScale, 1 } });
        prog("Sixths Below",          { { kInterval, 1 }, { kBlend, 0 }, { kHarmPan, 20 }, { kSpace, 30 } });
        prog("Octave Up Shimmer",     { { kInterval, 12 }, { kBlend, 10 }, { kShimmer, 45 }, { kSpace, 60 }, { kStyle, 4 }, { kVoices, 2 } });
        prog("Pop Backing Vox",       { { kInterval, 7 }, { kBlend, 60 }, { kStyle, 0 }, { kVoices, 4 }, { kFormant, 55 }, { kVowel, 45 } });
        prog("Gospel Stack",          { { kInterval, 7 }, { kBlend, 75 }, { kStyle, 1 }, { kVoices, 6 }, { kFormant, 60 }, { kVowel, 55 }, { kWidth, 85 }, { kSpace, 40 } });
        prog("Cathedral Choir",       { { kInterval, 9 }, { kBlend, 90 }, { kStyle, 2 }, { kVoices, 6 }, { kVowel, 25 }, { kFormant, 70 }, { kDepth, 80 }, { kSpace, 80 }, { kDrift, 60 } });
        prog("Angel Ooh",             { { kInterval, 12 }, { kBlend, 85 }, { kStyle, 4 }, { kVoices, 5 }, { kVowel, 5 }, { kFormant, 75 }, { kShimmer, 30 }, { kSpace, 65 }, { kBreath, 30 } });
        prog("Monk Drone",            { { kInterval, 0 }, { kBlend, 90 }, { kStyle, 7 }, { kVoices, 5 }, { kVowel, 30 }, { kFormant, 70 }, { kDepth, 70 }, { kSpace, 70 } });
        prog("Unison Doubler",        { { kInterval, 5 }, { kBlend, 100 }, { kStyle, 3 }, { kVoices, 3 }, { kDetune, 55 }, { kDrift, 50 }, { kFormant, 0 }, { kSpace, 10 }, { kWidth, 100 } });
        prog("Power Fifth Wall",      { { kInterval, 9 }, { kBlend, 70 }, { kStyle, 5 }, { kVoices, 4 }, { kFormant, 15 }, { kSpace, 30 } });
        prog("Slushwave Choir Pad",   { { kInterval, 7 }, { kBlend, 85 }, { kStyle, 6 }, { kVoices, 6 }, { kVibrato, 50 }, { kDrift, 75 }, { kVowel, 35 }, { kFormant, 65 }, { kSpace, 85 }, { kShimmer, 25 }, { kDepth, 70 }, { kGlide, 60 } });
        prog("Hyperpop Helium Stack", { { kInterval, 12 }, { kBlend, 70 }, { kStyle, 4 }, { kVoices, 4 }, { kVibrato, 5 }, { kDetune, 20 }, { kFormant, 20 }, { kVowel, 85 }, { kSpace, 20 }, { kGlide, 0 } });
        prog("PlugnB Air Stack",      { { kInterval, 7 }, { kBlend, 65 }, { kStyle, 0 }, { kVoices, 3 }, { kBreath, 45 }, { kVowel, 40 }, { kFormant, 50 }, { kSpace, 45 }, { kScale, 1 } });
        prog("K-pop Group Unison",    { { kInterval, 12 }, { kBlend, 80 }, { kStyle, 3 }, { kVoices, 6 }, { kDetune, 40 }, { kDrift, 30 }, { kWidth, 90 }, { kFormant, 35 }, { kSpace, 25 } });
        prog("Hold Pad (tap HOLD)",   { { kInterval, 9 }, { kBlend, 100 }, { kStyle, 2 }, { kVoices, 6 }, { kVowel, 30 }, { kFormant, 70 }, { kSpace, 75 }, { kShimmer, 20 }, { kDepth, 60 } });
    }

    float sr_ = 44100.0f;
    PitchTracker tracker_;
    Ring live_, choirIn_, revIn_;
    Shifter harm_, shimmerSh_;
    struct SingerX : Singer { float pl = 0.7f, pr = 0.7f, toneCoef = 0.4f, baseDelay = 400.0f, cents = 0.0f; };
    SingerX singers_[kMaxSingers];
    Svf formL_[3], formR_[3];
    Reverb reverb_;
    Rng rng_;
    std::vector<float> loop_;
    int loopLen_ = 1, loopPos_ = 0;
    bool holdActive_ = false;
    float harmSemis_ = 0.0f, breathEnv_ = 0.0f;
    int harmTarget_ = 0, choirTarget_[kMaxSingers] = {};
    int noteIn_ = -1;
    int shown_[3] = { -1, -1, -1 };
    uint32_t sampleCount_ = 0;
    int adoptFor_ = 0, lastBlock_ = 0;
};

MPC_PLUGIN_ENTRY(GleeClub)
