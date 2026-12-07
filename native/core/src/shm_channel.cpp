#include "ballrain/shm_channel.h"

#include <algorithm>
#include <cstring>

#include "platform.h"

namespace ballrain {

static constexpr uint32_t BR_PING = 0x100, BR_PONG = 0x101, BR_STATE = 0x102, BR_OBS = 0x103, BR_ACT = 0x104;
static constexpr int SPIN_ITERS = 2000;

ShmMapping::ShmMapping(std::string map_name, uint32_t num_slots, uint32_t slot_stride)
    : name_(std::move(map_name)), num_slots_(num_slots), slot_stride_(slot_stride) {
    if (num_slots_ == 0) throw Error("ShmMapping: num_slots must be >= 1");
    if (slot_stride_ < 128 + BR_SHM_DEFAULT_ACT_CAP + 4096 || (slot_stride_ % 64) != 0)
        throw Error("ShmMapping: invalid slot_stride");
    size_t total_bytes = sizeof(BrShmFileHeader) + size_t(num_slots_) * size_t(slot_stride_);
    shm_ = platform::SharedMemory::create(name_, total_bytes);
    std::memset(shm_->data(), 0, total_bytes);
    auto *fh = reinterpret_cast<BrShmFileHeader *>(shm_->data());
    fh->magic = BR_SHM_MAGIC;
    fh->version = BR_SHM_VERSION;
    fh->num_slots = num_slots_;
    fh->slot_stride = slot_stride_;
    fh->header_bytes = sizeof(BrShmFileHeader);

    req_events_.reserve(num_slots_);
    resp_events_.reserve(num_slots_);
    for (uint32_t i = 0; i < num_slots_; ++i) {
        req_events_.push_back(platform::NamedEvent::create(name_ + "_req_" + std::to_string(i)));
        resp_events_.push_back(platform::NamedEvent::create(name_ + "_resp_" + std::to_string(i)));
        reset_slot(i);
    }
}

ShmMapping::~ShmMapping() {
    for (uint32_t i = 0; i < num_slots_; ++i) {
        if (auto *s = slot_header(i)) {
            s->host_flags.fetch_or(BR_SHM_HOST_CLOSED, std::memory_order_release);
            if (s->req_waiters.load(std::memory_order_seq_cst) != 0 && req_events_[i]) req_events_[i]->set();
        }
    }
}

std::shared_ptr<ShmMapping> ShmMapping::create(const std::string &map_name, uint32_t num_slots,
                                               uint32_t slot_stride) {
    return std::make_shared<ShmMapping>(map_name, num_slots, slot_stride);
}

std::string ShmMapping::slot_sock_name(uint32_t slot_idx) const {
    return "shm:" + name_ + ":" + std::to_string(slot_idx);
}

char *ShmMapping::slot_base(uint32_t slot_idx) const {
    if (!shm_ || slot_idx >= num_slots_) return nullptr;
    return static_cast<char *>(shm_->data()) + sizeof(BrShmFileHeader) + size_t(slot_idx) * size_t(slot_stride_);
}

BrShmSlotHeader *ShmMapping::slot_header(uint32_t slot_idx) const {
    return reinterpret_cast<BrShmSlotHeader *>(slot_base(slot_idx));
}

platform::NamedEvent *ShmMapping::req_event(uint32_t slot_idx) const {
    return slot_idx < req_events_.size() ? req_events_[slot_idx].get() : nullptr;
}

platform::NamedEvent *ShmMapping::resp_event(uint32_t slot_idx) const {
    return slot_idx < resp_events_.size() ? resp_events_[slot_idx].get() : nullptr;
}

void ShmMapping::reset_slot(uint32_t slot_idx) {
    char *b = slot_base(slot_idx);
    if (!b) return;
    std::memset(b, 0, sizeof(BrShmSlotHeader));
    auto *s = reinterpret_cast<BrShmSlotHeader *>(b);
    s->req_seq.store(0, std::memory_order_relaxed);
    s->req_waiters.store(0, std::memory_order_relaxed);
    s->act_offset = 128;
    s->act_cap = BR_SHM_DEFAULT_ACT_CAP;
    s->obs_offset = 128 + BR_SHM_DEFAULT_ACT_CAP;
    s->obs_cap = slot_stride_ - s->obs_offset;
    s->host_flags.store(0, std::memory_order_relaxed);
    s->resp_ack_seq.store(0, std::memory_order_relaxed);
    s->resp_seq.store(0, std::memory_order_relaxed);
    s->resp_waiters.store(0, std::memory_order_relaxed);
    s->agent_flags.store(0, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------------------------- ShmSlotChannel

ShmSlotChannel::ShmSlotChannel(std::shared_ptr<ShmMapping> map, uint32_t slot_idx)
    : map_(std::move(map)), slot_idx_(slot_idx) {
    if (!map_) throw Error("ShmSlotChannel: null mapping");
    slot_ = map_->slot_header(slot_idx_);
    base_ = map_->slot_base(slot_idx_);
    if (!slot_ || !base_) throw Error("ShmSlotChannel: slot index out of range");
    map_->reset_slot(slot_idx_);
}

ShmSlotChannel::~ShmSlotChannel() { close(); }

std::string ShmSlotChannel::name() const { return map_->slot_sock_name(slot_idx_); }

void ShmSlotChannel::notify_req() {
    if (slot_->req_waiters.load(std::memory_order_seq_cst) != 0) {
        if (auto *ev = map_->req_event(slot_idx_)) ev->set();
        platform::futex_wake(&slot_->req_seq, 1);
    }
}

bool ShmSlotChannel::wait_resp(double deadline, const std::function<bool()> &alive, uint32_t &seq_out) {
    for (;;) {
        uint32_t s = slot_->resp_seq.load(std::memory_order_acquire);
        if (s != last_resp_seq_) {
            seq_out = s;
            return true;
        }
        if (slot_->agent_flags.load(std::memory_order_acquire) & BR_SHM_AGENT_CLOSED) return false;
        if (alive && !alive()) {
            // Re-check once after process exit in case final obs landed right before exit
            s = slot_->resp_seq.load(std::memory_order_acquire);
            if (s != last_resp_seq_) {
                seq_out = s;
                return true;
            }
            return false;
        }
        for (int i = 0; i < SPIN_ITERS; ++i) {
            platform::cpu_pause();
            s = slot_->resp_seq.load(std::memory_order_acquire);
            if (s != last_resp_seq_) {
                seq_out = s;
                return true;
            }
            if (slot_->agent_flags.load(std::memory_order_acquire) & BR_SHM_AGENT_CLOSED) return false;
        }
        if (deadline > 0 && platform::monotonic_s() >= deadline) throw Timeout("no message from the game (shm)");
        slot_->resp_waiters.store(1, std::memory_order_seq_cst);
        s = slot_->resp_seq.load(std::memory_order_acquire);
        if (s != last_resp_seq_) {
            slot_->resp_waiters.store(0, std::memory_order_relaxed);
            seq_out = s;
            return true;
        }
        if (slot_->agent_flags.load(std::memory_order_acquire) & BR_SHM_AGENT_CLOSED) {
            slot_->resp_waiters.store(0, std::memory_order_relaxed);
            return false;
        }
        double left = deadline > 0 ? std::max(0.001, std::min(0.25, deadline - platform::monotonic_s())) : 0.25;
#ifdef _WIN32
        if (auto *ev = map_->resp_event(slot_idx_)) ev->wait(left);
#else
        platform::futex_wait(&slot_->resp_seq, last_resp_seq_, left);
#endif
        slot_->resp_waiters.store(0, std::memory_order_relaxed);
    }
}

void ShmSlotChannel::ack_obs() {
    if (pending_ack_) {
        slot_->resp_ack_seq.store(pending_ack_seq_, std::memory_order_release);
        pending_ack_ = false;
    }
}

ChanHeader ShmSlotChannel::wait_hello(double timeout_s, const std::function<bool()> &alive) {
    double deadline = platform::monotonic_s() + timeout_s;
    slot_->req_type = BR_PING;
    slot_->req_len = 0;
    uint32_t next_req = slot_->req_seq.load(std::memory_order_relaxed) + 1;
    slot_->req_seq.store(next_req, std::memory_order_release);
    notify_req();

    for (;;) {
        uint32_t seq = 0;
        if (!wait_resp(deadline, alive, seq)) throw PeerGone("game process exited before hello (shm)");
        last_resp_seq_ = seq;
        uint32_t rtype = slot_->resp_type;
        uint32_t rlen = slot_->resp_len;
        const char *obs_p = base_ + slot_->obs_offset;
        if (rlen > slot_->obs_cap) throw ProtocolError("shm resp_len exceeds obs_cap");
        if (rtype == BR_STATE) {
            if (rlen >= 16) {
                Reader r(obs_p, rlen);
                hdr_.mod_state = r.u32(), hdr_.end_reason = r.u32(), hdr_.frames_done = r.u32(), hdr_.last_error = r.u32();
            } else {
                hdr_.mod_state = slot_->mod_state, hdr_.end_reason = slot_->end_reason;
                hdr_.frames_done = slot_->frames_done, hdr_.last_error = slot_->last_error;
            }
            slot_->resp_ack_seq.store(seq, std::memory_order_release);
            if (hdr_.mod_state == ModState::ERROR)
                throw Error("game refused to run (last_error " + std::to_string(hdr_.last_error) + ", see its log)");
        } else if (rtype == BR_PONG) {
            if (rlen < 192) throw ProtocolError("shm BR_PONG short payload");
            Reader r(obs_p, rlen);
            hdr_.mod_pid = r.u32(), hdr_.obs_versions = r.u32(), hdr_.mod_state = r.u32();
            Bytes v = r.raw(180);
            hdr_.mod_version = v.substr(0, v.find('\0'));
            slot_->resp_ack_seq.store(seq, std::memory_order_release);
            return hdr_;
        } else {
            slot_->resp_ack_seq.store(seq, std::memory_order_release);
        }
    }
}

bool ShmSlotChannel::wait_obs_view(double timeout_s, const char *&ptr_out, size_t &len_out,
                                   const std::function<bool()> &alive) {
    ack_obs();
    double deadline = timeout_s > 0 ? platform::monotonic_s() + timeout_s : 0.0;
    for (;;) {
        uint32_t seq = 0;
        if (!wait_resp(deadline, alive, seq)) {
            hdr_.mod_state = slot_->mod_state;
            hdr_.end_reason = slot_->end_reason;
            hdr_.frames_done = slot_->frames_done;
            hdr_.last_error = slot_->last_error;
            if (hdr_.mod_state == ModState::ENDED || hdr_.mod_state == ModState::ERROR) return false;
            throw PeerGone("game process closed shm slot");
        }
        last_resp_seq_ = seq;
        uint32_t rtype = slot_->resp_type;
        uint32_t rlen = slot_->resp_len;
        const char *obs_p = base_ + slot_->obs_offset;
        if (rlen > slot_->obs_cap) throw ProtocolError("shm resp_len exceeds obs_cap");
        if (rtype == BR_STATE) {
            if (rlen >= 16) {
                Reader r(obs_p, rlen);
                hdr_.mod_state = r.u32(), hdr_.end_reason = r.u32(), hdr_.frames_done = r.u32(), hdr_.last_error = r.u32();
            } else {
                hdr_.mod_state = slot_->mod_state, hdr_.end_reason = slot_->end_reason;
                hdr_.frames_done = slot_->frames_done, hdr_.last_error = slot_->last_error;
            }
            slot_->resp_ack_seq.store(seq, std::memory_order_release);
            if (hdr_.mod_state == ModState::ENDED || hdr_.mod_state == ModState::ERROR) return false;
        } else if (rtype == BR_OBS) {
            if (rlen < 24) throw ProtocolError("shm BR_OBS short payload");
            Reader r(obs_p, 24);
            hdr_.mod_state = r.u32(), hdr_.end_reason = r.u32(), hdr_.frames_done = r.u32(), hdr_.last_error = r.u32();
            hdr_.mod_seq = r.u64();
            ptr_out = obs_p;
            len_out = size_t(rlen);
            pending_ack_ = true;
            pending_ack_seq_ = seq;
            return true;
        } else {
            slot_->resp_ack_seq.store(seq, std::memory_order_release);
        }
    }
}

std::optional<Bytes> ShmSlotChannel::wait_obs(double timeout_s, const std::function<bool()> &alive) {
    const char *p = nullptr;
    size_t n = 0;
    if (!wait_obs_view(timeout_s, p, n, alive)) return std::nullopt;
    Bytes out(p, n);
    ack_obs();
    return out;
}

Bytes ShmSlotChannel::send_action(const Action &a) {
    ack_obs();
    ++py_seq_;
    Bytes b = encode_action(a, py_seq_);
    if (b.size() > slot_->act_cap) throw Error("shm ACT1 exceeds act_cap");
    std::memcpy(base_ + slot_->act_offset, b.data(), b.size());
    slot_->req_type = BR_ACT;
    slot_->req_len = uint32_t(b.size());
    uint32_t next_req = slot_->req_seq.load(std::memory_order_relaxed) + 1;
    slot_->req_seq.store(next_req, std::memory_order_release);
    notify_req();
    return b;
}

void ShmSlotChannel::close() {
    if (closed_) return;
    closed_ = true;
    ack_obs();
    if (slot_) {
        slot_->host_flags.fetch_or(BR_SHM_HOST_CLOSED, std::memory_order_release);
        notify_req();
    }
}

}  // namespace ballrain
