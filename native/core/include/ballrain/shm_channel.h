// Shared-memory Slot IPC matching headless/src/ballrain_wire.h + ballrain_agent.cpp (#234/#236).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "ballrain/session.h"

namespace ballrain {

namespace platform {
class SharedMemory;
class NamedEvent;
}  // namespace platform

constexpr uint32_t BR_SHM_MAGIC = 0x4D485342u;  // 'BSHM'
constexpr uint32_t BR_SHM_VERSION = 1u;
constexpr uint32_t BR_SHM_HOST_CLOSED = 1u << 0;
constexpr uint32_t BR_SHM_AGENT_CLOSED = 1u << 0;
constexpr uint32_t BR_SHM_DEFAULT_ACT_CAP = 65536u;
constexpr uint32_t BR_SHM_DEFAULT_SLOT_STRIDE = 524288u;  // 512 KiB per slot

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
static_assert(offsetof(BrShmSlotHeader, resp_seq) == 64, "resp_seq must start at cache line 1");

class ShmMapping {
public:
    ShmMapping(std::string map_name, uint32_t num_slots, uint32_t slot_stride = BR_SHM_DEFAULT_SLOT_STRIDE);
    ~ShmMapping();

    static std::shared_ptr<ShmMapping> create(const std::string &map_name, uint32_t num_slots,
                                              uint32_t slot_stride = BR_SHM_DEFAULT_SLOT_STRIDE);

    const std::string &name() const { return name_; }
    uint32_t num_slots() const { return num_slots_; }
    uint32_t slot_stride() const { return slot_stride_; }
    std::string slot_sock_name(uint32_t slot_idx) const;
    BrShmSlotHeader *slot_header(uint32_t slot_idx) const;
    char *slot_base(uint32_t slot_idx) const;
    platform::NamedEvent *req_event(uint32_t slot_idx) const;
    platform::NamedEvent *resp_event(uint32_t slot_idx) const;
    void reset_slot(uint32_t slot_idx);

private:
    std::string name_;
    uint32_t num_slots_;
    uint32_t slot_stride_;
    std::unique_ptr<platform::SharedMemory> shm_;
    std::vector<std::unique_ptr<platform::NamedEvent>> req_events_;
    std::vector<std::unique_ptr<platform::NamedEvent>> resp_events_;
};

// Host-side slot channel matching SocketChannel's interface (plus zero-copy obs view).
class ShmSlotChannel {
public:
    ShmSlotChannel(std::shared_ptr<ShmMapping> map, uint32_t slot_idx);
    ~ShmSlotChannel();

    std::string name() const;
    const ChanHeader &header() const { return hdr_; }
    ChanHeader wait_hello(double timeout_s, const std::function<bool()> &alive = nullptr);
    std::optional<Bytes> wait_obs(double timeout_s, const std::function<bool()> &alive = nullptr);
    // Zero-copy view into obs_buf (24B ObsHdr + OBS1); caller MUST call ack_obs() after parsing.
    bool wait_obs_view(double timeout_s, const char *&ptr_out, size_t &len_out,
                       const std::function<bool()> &alive = nullptr);
    void ack_obs();
    Bytes send_action(const Action &a);
    void close();

private:
    bool wait_resp(double deadline, const std::function<bool()> &alive, uint32_t &seq_out);
    void notify_req();

    std::shared_ptr<ShmMapping> map_;
    uint32_t slot_idx_;
    BrShmSlotHeader *slot_;
    char *base_;
    ChanHeader hdr_;
    uint32_t last_resp_seq_ = 0;
    uint32_t py_seq_ = 0;
    bool closed_ = false;
    bool pending_ack_ = false;
    uint32_t pending_ack_seq_ = 0;
};

}  // namespace ballrain
