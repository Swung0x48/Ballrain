#pragma once

// Little-endian section writer for the agent-mode messages (docs/agent-protocol.md section 2.1 / 3).
// Copy of BallrainIO/src/Wire.h (same byte layout); kept separate so the headless patch set does not
// reach into the mod's tree.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <immintrin.h>
inline void br_cpu_pause() { _mm_pause(); }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__i386__) || defined(__x86_64__))
inline void br_cpu_pause() { __builtin_ia32_pause(); }
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
inline void br_cpu_pause() { __asm__ __volatile__("yield"); }
#else
inline void br_cpu_pause() {}
#endif

// Zero-copy shared-memory slot ABI (BALLRAIN_SOCK=shm:<map_name>[:<slot_idx>]).
// Matches native/core byte-for-byte.
constexpr uint32_t BR_SHM_MAGIC = 0x4D485342u;   // 'BSHM'
constexpr uint32_t BR_SHM_VERSION = 1u;
constexpr uint32_t BR_SHM_HOST_CLOSED = 1u << 0;
constexpr uint32_t BR_SHM_AGENT_CLOSED = 1u << 0;

struct alignas(64) BrShmFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_slots;
    uint32_t slot_stride;
    uint32_t header_bytes;
    uint32_t reserved[11];
};
static_assert(sizeof(BrShmFileHeader) == 64, "BrShmFileHeader must be 64 bytes");

struct alignas(64) BrShmSlotHeader {
    // Cache line 0: Host -> Agent (0..63)
    std::atomic<uint32_t> req_seq;
    std::atomic<uint32_t> req_waiters;
    uint32_t req_type;
    uint32_t req_len;
    uint32_t act_offset;
    uint32_t act_cap;
    uint32_t obs_offset;
    uint32_t obs_cap;
    std::atomic<uint32_t> host_flags;
    std::atomic<uint32_t> resp_ack_seq;
    uint32_t reserved0[6];

    // Cache line 1: Agent -> Host (64..127)
    std::atomic<uint32_t> resp_seq;
    std::atomic<uint32_t> resp_waiters;
    uint32_t resp_type;
    uint32_t resp_len;
    uint32_t mod_state;
    uint32_t end_reason;
    uint32_t frames_done;
    uint32_t last_error;
    uint64_t mod_seq;
    std::atomic<uint32_t> agent_flags;
    uint32_t reserved1[5];
};
static_assert(sizeof(BrShmSlotHeader) == 128, "BrShmSlotHeader must be 128 bytes");
static_assert(sizeof(std::atomic<uint32_t>) == 4, "atomic<uint32_t> must be 4 bytes");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "atomic<uint32_t> must be lock-free");
static_assert(offsetof(BrShmSlotHeader, resp_seq) == 64, "resp_seq must align on cache line 1");
static_assert(offsetof(BrShmSlotHeader, mod_seq) == 96, "mod_seq must be 8-byte aligned");

class Wire {
public:
    Wire(uint8_t *buf, size_t cap) : m_Buf(buf), m_Cap(cap) {}
    explicit Wire(std::vector<uint8_t> *grow) : m_Grow(grow) { m_Grow->clear(); }

    size_t Size() const { return m_Len; }
    uint8_t *Data() { return m_Grow ? m_Grow->data() : m_Buf; }
    uint32_t Sections() const { return m_Sections; }
    bool Dropped() const { return m_Dropped; }

    void Raw(const void *data, size_t n) {
        uint8_t *dst = Reserve(n);
        if (dst && n)
            std::memcpy(dst, data, n);
    }
    void Zeros(size_t n) {
        uint8_t *dst = Reserve(n);
        if (dst && n)
            std::memset(dst, 0, n);
    }
    template <typename T>
    void Put(T v) {
        Raw(&v, sizeof(T));
    }
    void U8(uint32_t v) { Put<uint8_t>((uint8_t) v); }
    void U16(uint32_t v) { Put<uint16_t>((uint16_t) v); }
    void U32(uint32_t v) { Put<uint32_t>(v); }
    void I32(int32_t v) { Put<int32_t>(v); }
    void F32(float v) { Put<float>(v); }
    void F64(double v) { Put<double>(v); }

    void PatchU16(size_t at, uint16_t v) {
        if (at + 2 <= m_Len)
            std::memcpy(Data() + at, &v, 2);
    }
    void PatchU32(size_t at, uint32_t v) {
        if (at + 4 <= m_Len)
            std::memcpy(Data() + at, &v, 4);
    }

    void Begin(const char tag[4], uint16_t version) {
        m_SecStart = m_Len;
        m_Overflow = false;
        Raw(tag, 4);
        U16(version);
        U16(0);
        U32(0);
    }
    void SetSectionFlags(uint16_t flags) { PatchU16(m_SecStart + 6, flags); }
    bool End() {
        if (m_Overflow) {
            m_Len = m_SecStart;
            m_Overflow = false;
            m_Dropped = true;
            return false;
        }
        const size_t payload = m_Len - (m_SecStart + 12);
        PatchU32(m_SecStart + 8, (uint32_t) payload);
        while (m_Len & 3)
            U8(0);
        if (m_Overflow) {
            m_Len = m_SecStart;
            m_Overflow = false;
            m_Dropped = true;
            return false;
        }
        ++m_Sections;
        return true;
    }

private:
    uint8_t *Reserve(size_t n) {
        if (m_Grow) {
            m_Grow->resize(m_Len + n);
            uint8_t *p = m_Grow->data() + m_Len;
            m_Len += n;
            return p;
        }
        if (m_Overflow || m_Len + n > m_Cap) {
            m_Overflow = true;
            return nullptr;
        }
        uint8_t *p = m_Buf + m_Len;
        m_Len += n;
        return p;
    }

    uint8_t *m_Buf = nullptr;
    size_t m_Cap = 0;
    std::vector<uint8_t> *m_Grow = nullptr;
    size_t m_Len = 0;
    size_t m_SecStart = 0;
    uint32_t m_Sections = 0;
    bool m_Overflow = false;
    bool m_Dropped = false;
};
