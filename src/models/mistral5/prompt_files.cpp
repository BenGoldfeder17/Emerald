// src/models/mistral5/prompt_files.cpp - the prompt path's experts that only the pack holds: read into page-locked banks
// (core::BankReads) and copied from there into the staging (prompt.hpp).
#include "basalt/core/bank_reads.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {

// At begin(): which of the staged experts a bank carries, the banks, and the file's own handle at the first use.
bool PromptPath::open_files(std::string& err) {
    const int NL = m_.geo().n_moe;
    file_of_.assign((size_t) NL, {});
    file_waves_.assign((size_t) NL, 0);
    bool any = false;
    for (int l = 0; l < NL; ++l) {
        const auto& staged = ram_[(size_t) l];
        auto& mine = file_of_[(size_t) l];
        for (int i = 0; i < (int) staged.size(); ++i)
            if (staged[(size_t) i].host && !staged[(size_t) i].batch) mine.push_back(i);
        std::sort(mine.begin(), mine.end(), [&](int a, int b) { return staged[(size_t) a].host < staged[(size_t) b].host; });
        any = any || !mine.empty();
    }
    if (!any) return true;
    if (!ids_ev_ && cudaEventCreateWithFlags(&ids_ev_, cudaEventDisableTiming) != cudaSuccess) {
        ids_ev_ = nullptr;
        err = "cannot create the prompt's events";
        return false;
    }
    for (cudaEvent_t& e : file_ev_)
        if (!e && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            e = nullptr;
            err = "cannot create the prompt's events";
            return false;
        }
    for (cudaEvent_t* e : {&take_ids_ev_[0], &take_ids_ev_[1], &take_from_[0], &take_from_[1]})
        if (!*e && cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            *e = nullptr;
            err = "cannot create the prompt's events";
            return false;
        }
    if (!take_ && cudaStreamCreateWithFlags(&take_, cudaStreamNonBlocking) != cudaSuccess) {
        take_ = nullptr;
        err = "cannot create the prompt's streams";
        return false;
    }
    if (!take_ids_ && cudaHostAlloc((void**) &take_ids_, (size_t) 2 * kHomeChunk * m_.geo().n_used * 4, cudaHostAllocDefault) != cudaSuccess) {
        take_ids_ = nullptr;
        err = "cannot pin the prompt's expert choices";
        return false;
    }
    if (!ids_h_ && cudaHostAlloc((void**) &ids_h_, (size_t) kMaxChunk * m_.geo().n_used * 4, cudaHostAllocDefault) != cudaSuccess) {
        ids_h_ = nullptr;
        err = "cannot pin the prompt's expert choices";
        return false;
    }
    if (!reads_) {
        auto r = std::make_unique<core::BankReads>();
        if (!r->open(m_.pack().experts_range.path, m_.fd(), err)) return false;
        reads_ = std::move(r);
    }
    constexpr uint64_t kAlign = platform::DirectFile::alignment();
    for (int wave = kFileWave; wave > 0 && !file_host_; wave /= 2) {
        file_bank_bytes_ = ((uint64_t) wave * m_.stage_slot() + kAlign - 1) / kAlign * kAlign + kAlign;   // blobs may start inside a block
        if (cudaHostAlloc((void**) &file_host_, (size_t) (kFileBanks * file_bank_bytes_), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            file_host_ = nullptr;
        }
    }
    if (!file_host_) {
        err = "cannot pin the banks of the experts read from the pack";
        return false;
    }
    reads_->set_banks(file_host_, kFileBanks, file_bank_bytes_, [this](int bank, bool wait) {
        if (!wait) return cudaEventQuery(file_ev_[(size_t) bank]) != cudaErrorNotReady;
        (void) cudaEventSynchronize(file_ev_[(size_t) bank]);   // an error shows on the session's stream
        return true;
    });
    return true;
}

void PromptPath::free_file_banks() {
    files_open_ = false;
    by_use_ = false;
    waiting_ = {};
    if (!file_host_) return;
    cudaStreamSynchronize(copy_);
    reads_->cancel();
    reads_->set_banks(nullptr, 0, 0, {});
    cudaFreeHost(file_host_);
    file_host_ = nullptr;
}

void PromptPath::close_files() {
    reads_.reset();
    for (cudaEvent_t& e : file_ev_)
        if (e) cudaEventDestroy(e), e = nullptr;
    if (ids_ev_) cudaEventDestroy(ids_ev_), ids_ev_ = nullptr;
    for (cudaEvent_t* e : {&take_ids_ev_[0], &take_ids_ev_[1], &take_from_[0], &take_from_[1]})
        if (*e) cudaEventDestroy(*e), *e = nullptr;
    if (take_) cudaStreamDestroy(take_), take_ = nullptr;
    if (take_ids_) cudaFreeHost(take_ids_), take_ids_ = nullptr;
    if (ids_h_) cudaFreeHost(ids_h_), ids_h_ = nullptr;
}

// The place of a staged expert's bytes: the pack, or RAM that is not page-locked.
static core::BankReads::Blob blob_of(const core::ExpertTier& tier, const uint8_t* host, uint64_t bytes, int id) {
    core::BankReads::Blob b;
    b.bytes = bytes;
    b.id = id;
    const uint8_t* view = tier.file_view();
    if (view && host >= view && host < view + tier.file_view_bytes()) b.off = (uint64_t) (host - view);
    else b.ram = host;
    return b;
}

// At a pass's start: every layer's experts queued, or the likeliest of the first when the pass reads by use.
void PromptPath::start_files(int chunks) {
    if (!file_host_) return;
    if (files_open_) {   // the pass before stopped on its way
        cudaStreamSynchronize(copy_);
        reads_->cancel();
    }
    files_open_ = true;
    waiting_ = {};
    files_t0_ = platform::now_us();
    files_read0_ = reads_->bytes_read();
    by_use_ = chunks == 1;
    if (by_use_) {
        queue_likely(0);
        return;
    }
    std::vector<core::BankReads::Blob> blobs;
    for (int l = 0; l < m_.geo().n_moe; ++l) {
        blobs.clear();
        for (const int i : file_of_[(size_t) l]) {
            const Staged& x = ram_[(size_t) l][(size_t) i];
            blobs.push_back(blob_of(*m_.tier(), x.host, x.bytes, i));
        }
        file_waves_[(size_t) l] = reads_->push(blobs);
        if (!blobs.empty() && file_waves_[(size_t) l] == 0) throw std::runtime_error("an expert is larger than a read of the prompt path");
    }
}

// The pass's last layer has its experts.
void PromptPath::end_files() {
    if (files_open_)
        basalt::log::info("basalt mistral5", "prompt pass: %.1f GiB of experts read from the SSD in %.1f s%s",
                          (double) (reads_->bytes_read() - files_read0_) / 1073741824.0, (platform::now_us() - files_t0_) / 1e6,
                          by_use_ ? " (those its rows chose)" : "");
    files_open_ = false;
}

// The experts of layer `l` that text chooses most, by the profile: one wave each eight, so that the rest of them can be
// dropped once the layer's choices are known.
void PromptPath::queue_likely(int l) {
    if (l >= m_.geo().n_moe || file_of_[(size_t) l].empty()) return;
    const core::ExpertTier& tier = *m_.tier();
    const auto& staged = ram_[(size_t) l];
    std::vector<int> of((size_t) m_.geo().n_expert, -1);
    for (const int i : file_of_[(size_t) l]) of[(size_t) staged[(size_t) i].e] = i;
    std::vector<core::BankReads::Blob> wave;
    int queued = 0;
    const auto put = [&] {
        std::sort(wave.begin(), wave.end(), [](const auto& a, const auto& b) { return a.off < b.off; });
        reads_->push(wave);
        wave.clear();
    };
    for (int r = 0; r < m_.geo().n_expert && queued < kLikely; ++r) {
        const int i = of[(size_t) tier.ranked(l, r)];
        if (i < 0) continue;
        const Staged& x = staged[(size_t) i];
        wave.push_back(blob_of(tier, x.host, x.bytes, i));
        ++queued;
        if ((int) wave.size() == kFileWave) put();
    }
    if (!wave.empty()) put();
}

// The next `waves` waves, layer l's, into its half of the staging. `only` [staged expert]: the ones wanted, cleared as they go out.
void PromptPath::stage_file_waves(int l, int waves, std::vector<char>* only) {
    std::vector<core::BankReads::Landed> landed;
    std::string err;
    for (int w = 0; w < waves; ++w) {
        const int bank = reads_->take(landed, err);
        if (bank < 0) throw std::runtime_error(err);
        for (const core::BankReads::Landed& x : landed) {
            if (only) {
                if (!(*only)[(size_t) x.id]) continue;
                (*only)[(size_t) x.id] = 0;
            }
            batch_dst_.push_back(staged_at(l % banks_, ram_[(size_t) l][(size_t) x.id]));
            batch_src_.push_back(x.at);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        cudaEventRecord(file_ev_[(size_t) bank], copy_);
        reads_->release(bank);
    }
}

// A chunk's choices of a layer to ids_h_; the host waits for the layer's router.
bool PromptPath::read_choices(const int32_t* ids, int rows, cudaStream_t st) {
    cudaMemcpyAsync(ids_h_, ids, (size_t) rows * m_.geo().n_used * 4, cudaMemcpyDeviceToHost, st);
    cudaEventRecord(ids_ev_, st);
    return cudaEventSynchronize(ids_ev_) == cudaSuccess;
}

void PromptPath::take_waiting() {
    const auto [l, rows] = waiting_;
    if (l < 0) return;
    waiting_ = {};
    if (cudaEventSynchronize(take_ids_ev_[l & 1]) != cudaSuccess) throw std::runtime_error("the prompt's stream failed");
    take_experts(l, take_ids_ + (size_t) (l & 1) * kHomeChunk * m_.geo().n_used, rows);
}

bool PromptPath::settle_experts(std::string& err) {
    if (landing_.empty()) return true;
    const cudaError_t e = cudaStreamSynchronize(take_);
    if (e != cudaSuccess) {
        for (const auto& [l, x] : landing_) m_.tier()->void_place(l, x);
        err = std::string("the prompt's experts did not reach RAM: ") + cudaGetErrorString(e);
    }
    landing_.clear();
    return e == cudaSuccess;
}

// Behind layer `l`'s products of a pass's last chunk (take_from_), whose choices are `ids`: the staged experts that take RAM places
// are copied there, before the staging takes the next layer's (done_).
void PromptPath::take_experts(int l, const int32_t* ids, int rows) {
    core::ExpertTier& tier = *m_.tier();
    const int NE = m_.geo().n_expert, bank = l % banks_;
    std::vector<int32_t> count((size_t) NE, 0);
    for (size_t i = 0, n = (size_t) rows * m_.geo().n_used; i < n; ++i)
        if (ids[i] >= 0 && ids[i] < NE) ++count[(size_t) ids[i]];
    std::vector<core::ExpertTier::Taken> to;
    tier.take_places(l, count.data(), to);
    if (to.empty()) return;
    taken_ = true;
    std::vector<const Staged*> of((size_t) NE, nullptr);
    for (const Staged& x : ram_[(size_t) l]) of[(size_t) x.e] = &x;
    cudaStreamWaitEvent(take_, take_from_[l & 1], 0);
    bool ok = true;
    for (const core::ExpertTier::Taken& t : to) {
        const Staged* x = of[(size_t) t.expert];
        if (x && cudaMemcpyAsync(t.to, staged_at(bank, *x), x->bytes, cudaMemcpyDeviceToHost, take_) == cudaSuccess) {
            landing_.push_back({l, t.expert});
            continue;
        }
        tier.void_place(l, t.expert);
        ok = false;
    }
    cudaEventRecord(done_[bank], take_);
    if (!ok) throw std::runtime_error("cannot copy the prompt's experts to RAM");
}

// The experts of layer `l` that its rows chose (`ids`, on the card): those the likeliest brought, then the others.
void PromptPath::stage_used(int l, const int32_t* ids, int rows, cudaStream_t st) {
    const auto& mine = file_of_[(size_t) l];
    if (mine.empty()) return;
    const auto& staged = ram_[(size_t) l];
    const size_t n = (size_t) rows * m_.geo().n_used;
    if (!read_choices(ids, rows, st)) throw std::runtime_error("the prompt's stream failed");
    std::vector<char> used((size_t) m_.geo().n_expert, 0), want(staged.size(), 0);
    for (size_t i = 0; i < n; ++i)
        if (ids_h_[i] >= 0) used[(size_t) ids_h_[i]] = 1;
    for (const int i : mine) want[(size_t) i] = used[(size_t) staged[(size_t) i].e];
    stage_file_waves(l, reads_->drop_unread(), &want);
    std::vector<core::BankReads::Blob> blobs;
    for (const int i : mine)
        if (want[(size_t) i]) blobs.push_back(blob_of(*m_.tier(), staged[(size_t) i].host, staged[(size_t) i].bytes, i));
    const int waves = reads_->push(blobs);
    if (!blobs.empty() && waves == 0) throw std::runtime_error("an expert is larger than a read of the prompt path");
    if (waves > 0 && meanwhile) meanwhile();
    stage_file_waves(l, waves);
    cudaEventRecord(copied_[l % banks_], copy_);
}

}  // namespace basalt::models::mistral5
