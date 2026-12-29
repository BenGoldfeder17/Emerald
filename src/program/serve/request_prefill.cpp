// src/program/serve/request_prefill.cpp - request read_prompt operations.
#include "prompt_parts.hpp"
#include "request.hpp"

namespace basalt::program::serve {

Flow Request::read_prompt() {
    yielded_at = -1;   // BYIELD: the read stopped here and its slot holds it
    yielded_slot = -1;

    if (!prompt_begin()) {
        std::printf("ERR an adaptive refill failed\n");
        return Flow::error;
    }

    req_sp.greedy = req_temperature <= 0.0f;
    req_sp.temperature = req_temperature;
    // Per-phase sampling: the serve API's thinking_temperature applies until the `</think>` tag, then
    // `temperature`.  The serve sends the tag's token, or its ordinary spelling, with the temperature.
    req_sp.think_temperature = req_think_close >= 0 ? req_think_temperature : -1.0f;
    req_sp.think_close_id = req_think_close;
    req_sp.think_close_seq_n = req_think_close_seq_n;
    for (int i = 0; i < 4; ++i) req_sp.think_close_seq[i] = req_think_close_seq[i];
    req_sp.top_p = req_top_p;
    req_sp.top_k = req_top_k;
    req_sp.seed = req_seed_given ? req_seed
                                 : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
    req_sp.draw_drafts = !req_seed_given;   // a given seed fixes the reply at any window (sampler.hpp)
    req_sp.min_p = req_min_p;
    req_sp.penalty_last_n = req_penalty_last_n;   // 0..kPenaltyWindowCap: request_parse refuses a wider window
    req_sp.penalty_repeat = req_penalty_repeat;
    req_sp.penalty_freq = req_penalty_freq;
    req_sp.penalty_present = req_penalty_present;
    req_sp.tfs_z = req_tfs;
    req_sp.typical_p = req_typical;
    req_sp.top_a = req_top_a;
    req_sp.xtc_prob = req_xtc_prob;
    req_sp.xtc_thresh = req_xtc_thresh;
    req_sp.dyna_low = req_dyna_low;
    req_sp.dyna_high = req_dyna_high;
    req_sp.dyna_exp = req_dyna_exp;
    req_sp.smooth_factor = req_smooth_factor;
    req_sp.smooth_curve = req_smooth_curve;
    req_sp.counter = 0;
    if (const Flow flow = set_sampling(); flow != Flow::proceed) return flow;
    cancelled = false;
    // The prompt is read in two parts when it has a turn boundary past `resume` (turn_boundary): up to the conversation
    // so far, a checkpoint there, then the rest - the new turn's header (the last <|im_start|>), or a session model's last
    // token where the template writes no header.  The next request of the same chat renders the same history - but not
    // always the same header or the thinking of this reply - so that checkpoint is the one it reuses.
    // The ids past `reply=N` are the reply this request continues (a thinking budget closed, the reply goes on): no turn
    // begins in them, and a checkpoint there would push out the turn boundary the next turn of the chat needs.
    const int64_t turn_end = req_reply > 0 && req_reply < n ? req_reply : n;
    turn_at = runtime_.o.prompt_cache > 0 ? turn_boundary(ids, turn_end, resume, runtime_.o.turn_token, runtime_.o.reply_role_token,
                                                          turn_checkpoint_at_last_token())
                                          : -1;
    // (opt-in) a short turn of --tail-role-token's role right before the new assistant turn (the server's
    // trailing reasoning-effort turn) stays out of the checkpoint, so the next request - another effort, or the
    // next turn of the chat - finds the conversation without it
    turn_at = tail_role_boundary(ids, turn_at, resume, runtime_.o.turn_token, runtime_.o.reply_role_token,
                                 runtime_.o.tail_role_token);
    // A prompt read from token 0 also stops at its first turn boundary: the end of the system prompt (with the
    // tools), which every new chat of the same client shares.  That checkpoint becomes the chain's root, which
    // the retention policy pins (conv_cache.hpp), so the next new chat reads only what comes after it.  Only
    // for a system prompt of --prompt-cache-root tokens or more: a small one is cheaper to read again than the
    // extra part costs.
    const auto system_root = [&](int64_t below) {
        return root_boundary(ids, below, runtime_.o.turn_token, runtime_.o.reply_role_token, runtime_.o.prompt_cache_root,
                             runtime_.o.system_role_token);
    };
    root_at = runtime_.o.prompt_cache > 0 && read_began() == 0 ? system_root(turn_at) : -1;
    // Resumed at a stride, the chain may lack the boundaries from there on: a system prompt that changed inside is still to
    // end, and a stride where a boundary lies now stands for it.
    const auto& held = runtime_.checks;
    const bool resumed_stride = resume > 0 && std::any_of(held.begin(), held.end(), [&](const ConvCheckpoint& c) {
        return is_stride(c) && (int64_t) c.ids.size() == resume;
    });
    if (resumed_stride) {
        const int64_t root = system_root(turn_at > 0 ? turn_at : resume + 1);
        if (root > resume) root_at = root;
        if (root == resume) runtime_.touch_check(resume, ConvCheckpoint::kRoot);
        else if (turn_boundary(ids, turn_end, resume - 1, runtime_.o.turn_token, runtime_.o.reply_role_token,
                               turn_checkpoint_at_last_token()) == resume)
            runtime_.touch_check(resume, ConvCheckpoint::kTurnEnd);
    }
    // Keep the pinned root and the normal turn checkpoint. The extra stop uses an ordinary slot.  Not where the read keeps
    // tail checkpoints: another question resumes from the deepest of them, and a stop costs a model whose passes read the
    // SSD one more of them.
    document_at = -1;
    if (!from_live && !resumed_partial && runtime_.o.batch == 1 &&
        (runtime_.o.prompt_cache_tail <= 0 || runtime_.o.late_edit_checkpoint) &&
        runtime_.o.prompt_cache >= 4 && runtime_.check_pool >= 4 &&
        runtime_.o.prompt_cache_root > 0 && runtime_.o.prompt_cache_root <= 256 &&
        !runtime_.o.reproducible && !geni && !ppl && req_score < 0 && !reply_drawn() && !req_bias_present &&
        runtime_.req_imgs.empty() && runtime_.live_imgs.empty() && runtime_.slot_session(0).document_checkpoints()) {
        // Recompute the end of an edited document so a later question can reuse the revised text.
        const bool edited = runtime_.o.late_edit_checkpoint && resumed_stride && read_from == resume;
        if ((read_from == 0 || edited) && runtime_.o.reply_role_token < 0)
            document_at = document_question(ids32, turn_at, runtime_.o.turn_token,
                                            [this](int32_t id) { return runtime_.token_bytes(id); }, read_from);
        else if (read_from >= 256 && read_from == system_root(turn_at))
            document_at = repeated_document_boundary(runtime_.live, ids32, read_from, turn_at);
    }
    // A changed history: the state at the change, for a client that changes the message after it next
    edited_at = -1;
    if (parted_at > 0 && turn_at > 0 && document_at < 0 && !ppl && !runtime_.o.reproducible)
        if (const int64_t grid = tail_grid(turn_at - read_from); grid > 0 || keeps_inside())
            edited_at = edited_point(parted_at, std::max(read_began(), root_at), turn_at, grid);
    // A prompt with pictures also stops right after the last picture's rows before the new turn: another question
    // about the same pictures (a new chat, or the turn asked again) then finds them read, in a checkpoint that
    // ends where the question begins.
    media_at = -1;
    media_prefix_at = -1;
    pictures_end = 0;
    const auto is_pad = [&](int64_t id) {
        return id == runtime_.o.image_pad_id || (runtime_.o.video_pad_id >= 0 && id == runtime_.o.video_pad_id);
    };
    if (runtime_.o.prompt_cache > 0 && !runtime_.req_imgs.empty()) {
        int64_t end = runtime_.req_imgs.back().start;
        while (end < n && is_pad(ids[(size_t) end])) ++end;
        pictures_end = end;
        const int64_t last = turn_at > 0 ? turn_at : n - 1;
        media_prefix_at = media_prefix_boundary(runtime_.req_imgs, std::max(resume, root_at), last);
        // exactly where the picture's rows end: a model that reads a picture as one block of rows can stop a read only
        // at a picture's edge
        if (end > std::max(resume, root_at) && end < last) media_at = end;
    }
    // Where other held prompts part from this one: they copy the start from a checkpoint there
    shared_at = runtime_.shared_prompt_cuts(ids32);
    // A checkpoint cannot split projected rows. Keep its boundary before that block.
    for (int64_t& cut : shared_at) {
        for (const auto& image : runtime_.req_imgs) {
            int64_t end = image.start;
            while (end < n && is_pad(ids[(size_t) end])) ++end;
            if (cut > image.start && cut < end) cut = image.start;
        }
    }
    std::sort(shared_at.begin(), shared_at.end());
    shared_at.erase(std::unique(shared_at.begin(), shared_at.end()), shared_at.end());
    shares_start = !shared_at.empty();
    // A model whose read costs more when it stops keeps the states there on its way; of the shared starts the deepest it has
    // room for, and it does not stop at the others either
    keep_at.clear();
    if (turn_at > 0) {
        keep_at = kept_inside({root_at, runtime_.o.late_edit_checkpoint ? -1 : document_at, media_prefix_at, media_at},
                              read_from, turn_at, keep_rows());
        std::vector<int64_t> more = kept_inside(shared_at, read_from, turn_at, keep_rows());
        std::erase_if(shared_at, [&](int64_t s) { return std::binary_search(more.begin(), more.end(), s); });
        std::erase_if(more, [&](int64_t s) { return std::binary_search(keep_at.begin(), keep_at.end(), s); });
        constexpr size_t kMost = basalt::model::ModelSession::kMaxKeep;
        const size_t room = kMost - std::min(kMost, keep_at.size());
        keep_at.insert(keep_at.end(), more.end() - (std::ptrdiff_t) std::min(more.size(), room), more.end());
        if (edited_at > 0 && keeps_inside() && keep_at.size() < kMost) keep_at.push_back(edited_at);   // (the read is never cut there)
        else if (keeps_inside()) edited_at = -1;
        std::sort(keep_at.begin(), keep_at.end());
    }
    // A long read of fresh text also stops at the last grid points of the model's prompt chunk before the turn checkpoint
    // (--prompt-cache-tail): a new chat with the same document and another question parts inside the turn, before the
    // turn checkpoint, and resumes from the deepest of them it reaches.
    tail_at.clear();
    if (const int64_t from = std::max<int64_t>({read_began(), root_at, 0});
        runtime_.o.prompt_cache > 0 && runtime_.o.prompt_cache_tail > 0 && turn_at > 0)
        tail_at = tail_boundaries(from, turn_at, tail_grid(turn_at - from), runtime_.o.prompt_cache_tail,
                                  [&](int64_t g) { return is_pad(ids[(size_t) g - 1]) && is_pad(ids[(size_t) g]); });
    std::erase_if(tail_at, [&](int64_t p) { return p <= read_from; });   // (kept before the read gave way)
    if (!tail_at.empty())
        basalt::log::info("basalt serve", "prompt tail checkpoints at %lld%s (turn at %lld)", (long long) tail_at.front(),
                          tail_at.size() > 1 ? (" .. " + std::to_string((long long) tail_at.back())).c_str() : "",
                          (long long) turn_at);
    limit_parts();
    at = read_from;
    // A long message also stops inside its text (stride_stops), so the same message with another ending resumes at the
    // stop before the change instead of at the turn boundary before all of it. Only past the last picture, and never in
    // a scored prompt, whose parts are its window's.
    stride_at.clear();
    if (runtime_.o.prompt_cache > 0 && ppl == nullptr) {
        const int64_t last = turn_at > 0 ? turn_at : n - 1;
        const int64_t pictures = media_end_boundary(runtime_.req_imgs, ids, runtime_.o.image_pad_id, runtime_.o.video_pad_id);
        const int64_t from = std::max(at, pictures);
        stride_at = stride_stops(from, last, root_at, prompt_checkpoint_rows(), basalt::program::conv_cache::kStrides);
    }
    std::vector<int64_t> stops{root_at, document_at, edited_at, media_prefix_at, media_at, turn_at, n - 1};
    stops.insert(stops.end(), stride_at.begin(), stride_at.end());
    stops.insert(stops.end(), shared_at.begin(), shared_at.end());
    stops.insert(stops.end(), tail_at.begin(), tail_at.end());   // (they may fall on either side of a picture's)
    std::erase_if(stops, [&](int64_t s) { return std::binary_search(keep_at.begin(), keep_at.end(), s); });
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    // the last window of the last windowed part carries the last prompt token too: the first generated
    // token is sampled from it, and the draft layer takes its rows like any accepted window
    fold_p0 = n - 1;
    defer_read = -1;
    prompt_parts_begin();
    for (const int64_t to : stops) {
        if (to <= at) continue;
        if (!stride_checkpoint(at)) {
            part_from = at;
            part_end = *std::find_if(stops.begin(), stops.end(), [&](int64_t s) { return s > at && !stride_checkpoint(s); });
        }
        const bool time_media = first_token_timing && !runtime_.req_imgs.empty();
        const auto start = time_media ? Clock::now() : Clock::time_point{};
        const int64_t begin = at;
        const Flow flow = read_to(to);
        if (time_media && flow == Flow::proceed && at > begin) {
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            const auto pads = std::count_if(ids.begin() + begin, ids.begin() + at, is_pad);
            if (pads) basalt::log::info("basalt serve", "prompt part: %lld media rows in %lld tokens, read %.1f ms",
                                       (long long) pads, (long long) (at - begin), ms);
        }
        if (flow == Flow::quit) break;   // stopped while reading: the rest of the request runs, and ends as cancelled
        if (flow != Flow::proceed) return flow;
    }
    mark_first_phase(FirstTokenTiming::Other);
    if (const Flow flow = prompt_end(); flow != Flow::proceed) return flow;
    mark_first_phase(FirstTokenTiming::PromptEnd);
    if (!cancelled && req_decode_only) {
        if (runtime_.o.prompt_cache > 0 && n > 1) {
            runtime_.ckd_finish();
            const ConvCheckpoint* existing = nullptr;
            for (const ConvCheckpoint& c : runtime_.checks)
                if ((int64_t) c.ids.size() == n - 1 && starts_with(c.ids, c.imgs)) { existing = &c; break; }
            if (existing != nullptr) {
                neutral_snap = *existing;
            } else {
                ConvCheckpoint snap;
                if (capture_neutral_snap(n - 1, snap)) neutral_snap = std::move(snap);
            }
        }
        set_adapter(req_adapter);
        decode_adapter_on = true;
    }
    const auto t_end = Clock::now();
    prompt_ms = std::chrono::duration<double, std::milli>(t_end - r0).count();
    read_ms = std::chrono::duration<double, std::milli>(t_end - read_t0).count();   // the net read: RESUME to here
    std::printf("REUSED %lld\n", (long long) resume);   // the prompt is read; the first window comes next
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace basalt::program::serve
