// engine/src/nemochonk/nc_http_batch.hpp - Async multi-client 4-way continuous-batching HTTP+SSE scheduler
// with shared 1M Paged KV Pool and sequential SSD spill for paused requests & multi-turn prefix checkpoints.
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>
#ifndef _WIN32
#  include <poll.h>
#endif

namespace strata::nemochonk::http_detail {

struct BatchOutToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct BatchReq {
    enum class Phase { QUEUED, PREFILL, DECODE, PAUSED_SSD, DONE };

    nc_sock_t cli = NC_INVALID_SOCK;
    uint64_t req_id = 0;
    std::string comp_id;
    std::string model_id;
    std::string cors_hdrs;
    int64_t created_ts = 0;

    bool stream = false;
    bool client_alive = true;
    bool sse_hdr_sent = false;
    bool sse_started = false;
    std::chrono::steady_clock::time_point last_sse_ka{};

    std::vector<int> prompt_ids;
    int prompt_off = 0;
    int cache_n = 0;
    int split_pos = 0;
    bool split_ckpt_saved = false;

    int max_tokens = 2048;
    float temp = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    std::mt19937_64 rng;
    int req_mtp_depth = 3;
    std::vector<std::string> stop_seqs;

    Phase phase = Phase::QUEUED;
    Phase paused_phase = Phase::DECODE;
    int slot_id = -1;
    int paused_pos = 0;
    std::string spill_path;
    int next_token = -1;
    int gen_cnt = 0;

    std::chrono::steady_clock::time_point t_pp0, t_tg0;
    double pp_ms = 0.0;

    // Mistral v15 think / tool-call / stop-seq output state
    bool in_think = false;
    bool in_tool_call = false;
    bool in_tool_args = false;
    std::string cur_call_name;
    std::string cur_call_args;
    std::vector<BatchOutToolCall> tool_calls_acc;
    std::string utf8_pending;
    std::string stop_pending;
    std::string reasoning_acc;
    std::string content_acc;
    const char* finish_reason = "length";
    bool hit_stop_seq = false;

    bool check_socket_alive() {
        if (!client_alive || cli == NC_INVALID_SOCK) return false;
#ifndef _WIN32
        struct pollfd pfd{};
        pfd.fd = cli;
        pfd.events = POLLHUP | POLLERR;
        if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLHUP | POLLERR | POLLNVAL))) {
            client_alive = false;
            return false;
        }
#endif
        return true;
    }

    bool send_sse_headers() {
        if (!stream || sse_hdr_sent) return client_alive;
        sse_hdr_sent = true;
        last_sse_ka = std::chrono::steady_clock::now();
        std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n" +
            cors_hdrs +
            "Connection: close\r\n\r\n: ok\n\n";
        client_alive = send_str(cli, sse_hdr);
        return client_alive;
    }

    bool maybe_send_sse_keepalive() {
        if (!stream || !client_alive || !sse_hdr_sent) return client_alive;
        auto now = std::chrono::steady_clock::now();
        if (now - last_sse_ka >= std::chrono::seconds(8)) {
            last_sse_ka = now;
            if (!send_str(cli, ": keepalive\n\n")) {
                client_alive = false;
                return false;
            }
        }
        return true;
    }

    bool start_sse() {
        if (!stream || sse_started) return client_alive;
        if (!send_sse_headers()) return false;
        sse_started = true;
        last_sse_ka = std::chrono::steady_clock::now();
        std::ostringstream c0;
        c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
           << created_ts << ",\"model\":\"" << json_escape(model_id)
           << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
        client_alive = send_str(cli, c0.str());
        return client_alive;
    }

    bool flush_current_tool_call() {
        if (!in_tool_call) return true;
        in_tool_call = false;
        in_tool_args = false;
        if (cur_call_name.empty()) {
            cur_call_args.clear();
            return true;
        }
        BatchOutToolCall tc;
        const size_t idx = tool_calls_acc.size();
        tc.id = "call_nc_" + std::to_string(req_id) + "_" + std::to_string(idx);
        tc.name = std::move(cur_call_name);
        tc.arguments = cur_call_args.empty() ? "{}" : std::move(cur_call_args);
        cur_call_name.clear();
        cur_call_args.clear();
        tool_calls_acc.push_back(tc);
        if (!stream) return true;
        std::ostringstream ev;
        ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
           << created_ts << ",\"model\":\"" << json_escape(model_id)
           << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
           << ",\"id\":\"" << tc.id << "\",\"type\":\"function\",\"function\":{\"name\":\""
           << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments)
           << "\"}}]},\"finish_reason\":null}]}\n\n";
        return send_str(cli, ev.str());
    }

    bool emit_piece(const std::string& piece, bool is_reasoning) {
        if (piece.empty()) return true;
        if (is_reasoning) reasoning_acc += piece;
        else content_acc += piece;
        if (!stream) return true;
        std::ostringstream ev;
        ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
           << created_ts << ",\"model\":\"" << json_escape(model_id)
           << "\",\"choices\":[{\"index\":0,\"delta\":{\""
           << (is_reasoning ? "reasoning_content" : "content") << "\":\""
           << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
        return send_str(cli, ev.str());
    }

    bool feed_visible_piece(const std::string& piece) {
        if (piece.empty()) return true;
        if (stop_seqs.empty()) {
            if (!emit_piece(piece, false)) { client_alive = false; return false; }
            return true;
        }
        stop_pending += piece;
        size_t earliest = std::string::npos;
        for (const auto& s : stop_seqs) {
            if (s.empty()) continue;
            size_t p = stop_pending.find(s);
            if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) earliest = p;
        }
        if (earliest != std::string::npos) {
            if (earliest > 0 && !emit_piece(stop_pending.substr(0, earliest), false)) client_alive = false;
            stop_pending.clear();
            finish_reason = "stop";
            hit_stop_seq = true;
            return false;
        }
        size_t hold = 0;
        for (const auto& s : stop_seqs) {
            if (s.size() <= 1) continue;
            const size_t max_k = std::min(stop_pending.size(), s.size() - 1);
            for (size_t k = max_k; k > hold; --k) {
                if (stop_pending.compare(stop_pending.size() - k, k, s, 0, k) == 0) { hold = k; break; }
            }
        }
        size_t emit_len = stop_pending.size() - hold;
        while (emit_len > 0 && (((unsigned char)stop_pending[emit_len] & 0xC0u) == 0x80u)) --emit_len;
        if (emit_len > 0) {
            std::string safe_out = stop_pending.substr(0, emit_len);
            stop_pending.erase(0, emit_len);
            if (!emit_piece(safe_out, false)) { client_alive = false; return false; }
        }
        return true;
    }

    bool flush_stop_pending() {
        if (stop_pending.empty()) return true;
        std::string rem = std::move(stop_pending);
        stop_pending.clear();
        if (!emit_piece(rem, false)) { client_alive = false; return false; }
        return true;
    }

    // Returns true if request should keep generating, false if finished (EOS, stop, max_tokens, or disconnect).
    bool consume_token(int tid, const TekkenTokenizer& tok) {
        if (tid == TekkenTokenizer::ID_EOS) {
            finish_reason = "stop";
            return false;
        }
        ++gen_cnt;
        if (tid == TekkenTokenizer::ID_THINK) {
            if (!utf8_pending.empty()) {
                bool ok_p = in_think ? emit_piece(utf8_pending, true) : feed_visible_piece(utf8_pending);
                utf8_pending.clear();
                if (!ok_p) { if (!hit_stop_seq) client_alive = false; return false; }
            }
            if (!in_think && !flush_stop_pending()) return false;
            in_think = true;
            return gen_cnt < max_tokens;
        }
        if (tid == TekkenTokenizer::ID_THINK_END) {
            if (!utf8_pending.empty()) {
                if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                utf8_pending.clear();
            }
            in_think = false;
            return gen_cnt < max_tokens;
        }
        if (!in_think && tid == TekkenTokenizer::ID_TOOL_CALLS) {
            if (!utf8_pending.empty()) {
                if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += utf8_pending;
                else if (!feed_visible_piece(utf8_pending)) return false;
                utf8_pending.clear();
            }
            if (!in_tool_call && !flush_stop_pending()) return false;
            if (!flush_current_tool_call()) { client_alive = false; return false; }
            in_tool_call = true;
            in_tool_args = false;
            return gen_cnt < max_tokens;
        }
        if (!in_think && in_tool_call && tid == TekkenTokenizer::ID_ARGS) {
            if (!utf8_pending.empty()) {
                cur_call_name += utf8_pending;
                utf8_pending.clear();
            }
            in_tool_args = true;
            return gen_cnt < max_tokens;
        }
        utf8_pending += tok.decode_token(tid, false);
        std::string ready = flush_complete_utf8(utf8_pending);
        if (!ready.empty()) {
            if (in_think) {
                if (!emit_piece(ready, true)) { client_alive = false; return false; }
            } else if (in_tool_call) {
                (in_tool_args ? cur_call_args : cur_call_name) += ready;
            } else {
                if (!feed_visible_piece(ready)) return false;
            }
        }
        return gen_cnt < max_tokens;
    }

    void finalize_and_close(const NcStats& st, int slot_used) {
        if (client_alive && !hit_stop_seq) {
            if (!utf8_pending.empty()) {
                const std::string rep = "\xEF\xBF\xBD";
                if (in_think) emit_piece(rep, true);
                else if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += rep;
                else feed_visible_piece(rep);
                utf8_pending.clear();
            }
            if (in_tool_call && !flush_current_tool_call()) client_alive = false;
            if (client_alive && !hit_stop_seq) flush_stop_pending();
        }
        if (!tool_calls_acc.empty() && std::string(finish_reason) == "stop") {
            finish_reason = "tool_calls";
        }
        auto t_tg1 = std::chrono::steady_clock::now();
        double tg_ms = (gen_cnt > 0) ? std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count() : 0.0;
        const int pp_total_n = (int)prompt_ids.size();
        const int pp_n = std::max(0, pp_total_n - cache_n);
        const int pred_n = std::max(0, gen_cnt - 1);
        const double pp_tps = (double)pp_n / std::max(pp_ms / 1000.0, 1e-9);
        const double tg_tps = (double)pred_n / std::max(tg_ms / 1000.0, 1e-9);
        const double hit_pct = st.total_expert_lookups > 0
            ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
        const double mtp_pct = st.mtp_drafted > 0
            ? (100.0 * (double)st.mtp_accepted / (double)st.mtp_drafted) : 0.0;

        std::ostringstream tail;
        tail << "\"usage\":{\"prompt_tokens\":" << pp_total_n
             << ",\"completion_tokens\":" << gen_cnt
             << ",\"total_tokens\":" << (pp_total_n + gen_cnt)
             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}}"
             << ",\"timings\":{\"cache_n\":" << cache_n << ",\"prompt_n\":" << pp_n
             << ",\"prompt_ms\":" << pp_ms
             << ",\"prompt_per_second\":" << pp_tps
             << ",\"predicted_n\":" << pred_n
             << ",\"predicted_ms\":" << tg_ms
             << ",\"predicted_per_second\":" << tg_tps
             << ",\"vram_hit_pct\":" << hit_pct
             << ",\"mtp_accept_pct\":" << mtp_pct << "}";

        if (stream) {
            if (client_alive) {
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created_ts << ",\"model\":\"" << json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                    << tail.str() << "}\n\ndata: [DONE]\n\n";
                send_str(cli, fin.str());
            }
        } else if (client_alive) {
            std::ostringstream body;
            body << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":"
                 << created_ts << ",\"model\":\"" << json_escape(model_id)
                 << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            if (content_acc.empty() && !tool_calls_acc.empty()) body << "null";
            else body << "\"" << json_escape(content_acc) << "\"";
            if (!reasoning_acc.empty()) body << ",\"reasoning_content\":\"" << json_escape(reasoning_acc) << "\"";
            if (!tool_calls_acc.empty()) {
                body << ",\"tool_calls\":[";
                for (size_t i = 0; i < tool_calls_acc.size(); ++i) {
                    if (i > 0) body << ',';
                    body << "{\"id\":\"" << json_escape(tool_calls_acc[i].id)
                         << "\",\"type\":\"function\",\"function\":{\"name\":\""
                         << json_escape(tool_calls_acc[i].name) << "\",\"arguments\":\""
                         << json_escape(tool_calls_acc[i].arguments) << "\"}}";
                }
                body << "]";
            }
            body << "},\"finish_reason\":\"" << finish_reason << "\"}]," << tail.str() << "}";
            send_json_response(cli, 200, "OK", body.str(), cors_hdrs);
        }

        std::fprintf(stderr,
            "[nc-http] #%llu (slot=%d) %s pp=%d (cached=%d, %.1f tok/s) tg=%d (%.2f tok/s) hit=%.1f%% mtp=%.1f%% finish=%s\n",
            (unsigned long long)req_id, slot_used, stream ? "SSE" : "JSON",
            pp_n, cache_n, pp_tps, gen_cnt, tg_tps, hit_pct, mtp_pct, finish_reason);
        std::fflush(stderr);
        if (cli != NC_INVALID_SOCK) { nc_close_sock(cli); cli = NC_INVALID_SOCK; }
    }
};

inline int run_batched_http_server(nc_sock_t srv,
                                   NcEngine& eng,
                                   const TekkenTokenizer& tok,
                                   const NcEngineOpts& opts,
                                   const NcHttpServerConfig& scfg,
                                   const std::string& model_id,
                                   bool bind_loopback,
                                   volatile sig_atomic_t* stop_sig) {
    const int max_slots = eng.max_batch_slots();
    std::fprintf(stderr,
        "[nc-batch] Continuous-batching scheduler ACTIVE: max_batch=%d, max_ctx=%d (%d pages x %d tok), ssd_spill=%s\n",
        max_slots, opts.max_ctx, eng.kv_total_pages(), eng.kv_page_tokens(),
        eng.ssd_cache_enabled() ? opts.ssd_cache_dir.c_str() : "off");
    std::fflush(stderr);

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<BatchReq>> incoming_q;
    std::atomic<bool> worker_stop{false};
    std::atomic<uint64_t> req_counter{0};
    std::atomic<int> stat_active{0};
    std::atomic<int> stat_queued{0};
    std::atomic<int> stat_paused{0};
    std::atomic<uint64_t> stat_spills{0};
    std::atomic<uint64_t> stat_restores{0};
    std::atomic<uint64_t> stat_ssd_prefix_hits{0};

    // Dedicated GPU/CPU continuous-batching scheduler thread
    std::thread sched_thread([&]() {
        std::deque<std::shared_ptr<BatchReq>> pending_q;
        std::deque<std::shared_ptr<BatchReq>> paused_q;
        std::shared_ptr<BatchReq> active[4] = {};
        uint64_t spill_seq = 0;
        NcPipeState pipe_st;

        auto count_active = [&]() {
            int c = 0;
            for (int s = 0; s < max_slots; ++s) if (active[s]) ++c;
            return c;
        };
        auto find_free_slot = [&]() {
            for (int s = 0; s < max_slots; ++s) if (!active[s]) return s;
            return -1;
        };
        auto finish_slot = [&](int s, bool save_ckpt) {
            auto req = active[s];
            if (!req) return;
            active[s].reset();
            std::string ck_err;
            if (save_ckpt && eng.ssd_cache_enabled() && eng.slot_pos(s) >= 64 && req->gen_cnt > 0) {
                if (!eng.save_slot_ssd_checkpoint(s, ck_err)) {
                    std::fprintf(stderr, "[nc-ssd] checkpoint save skipped (#%llu): %s\n",
                                 (unsigned long long)req->req_id, ck_err.c_str());
                }
            }
            req->finalize_and_close(eng.stats(), s);
            eng.slot_reset(s);
        };
        auto consume_pipe_outputs = [&](const std::vector<NcBatchSegment>& done_segs) {
            for (const auto& sg : done_segs) {
                const int s = sg.slot_id;
                if (s < 0 || s >= max_slots) continue;
                auto& req = active[s];
                if (!req) continue;
                req->next_token = sg.out_next_token;
                if (!req->consume_token(req->next_token, tok) || !req->client_alive ||
                    req->gen_cnt >= req->max_tokens || eng.slot_pos(s) >= opts.max_ctx - 1) {
                    finish_slot(s, true);
                }
            }
        };
        auto drain_pipe = [&]() {
            if (!pipe_st.valid) return;
            std::vector<NcBatchSegment> done_segs;
            std::string perr;
            if (!eng.forward_batch_pipe_step(nullptr, pipe_st, &done_segs, perr)) {
                std::fprintf(stderr, "[nc-batch] pipe drain ERROR: %s\n", perr.c_str());
                for (int s = 0; s < max_slots; ++s) {
                    if (active[s]) finish_slot(s, false);
                }
                pipe_st.clear();
                return;
            }
            consume_pipe_outputs(done_segs);
        };

        auto pages_for = [&](int toks) -> int {
            const int pt = eng.kv_page_tokens();
            return (std::max(0, toks) + pt - 1) / pt;
        };
        auto active_extra_headroom = [&]() -> int {
            int extra = 0;
            for (int s = 0; s < max_slots; ++s) {
                if (!active[s]) continue;
                int target = eng.slot_pos(s) + 1024; // >= 4 decode pages of breathing room per active slot
                if (active[s]->phase == BatchReq::Phase::PREFILL) {
                    target = std::max(target, (int)active[s]->prompt_ids.size() + 256);
                }
                target = std::min(target, opts.max_ctx);
                int want_p = pages_for(target);
                int have_p = eng.slot_page_count(s);
                if (want_p > have_p) extra += (want_p - have_p);
            }
            return extra;
        };
        auto paused_fits_now = [&](const std::shared_ptr<BatchReq>& preq) -> bool {
            const int n_cur = count_active();
            if (n_cur == 0) {
                return eng.kv_free_pages() >= std::max(1, pages_for(preq->paused_pos + 1));
            }
            int target = (preq->paused_phase == BatchReq::Phase::PREFILL)
                ? std::max(preq->paused_pos + 256, (int)preq->prompt_ids.size() + 256)
                : (preq->paused_pos + 1024);
            target = std::min(target, opts.max_ctx);
            const int need_p = std::max(1, pages_for(target));
            return eng.kv_free_pages() >= need_p + active_extra_headroom();
        };
        auto pending_fits_now = [&](const std::shared_ptr<BatchReq>& req) -> bool {
            const int n_cur = count_active();
            if (n_cur == 0) return eng.kv_free_pages() >= 1;
            int target = std::min(opts.max_ctx, (int)req->prompt_ids.size() + 256);
            const int need_p = std::max(1, pages_for(target));
            return eng.kv_free_pages() >= need_p + active_extra_headroom();
        };

        for (;;) {
            // 1. Drain newly arrived HTTP requests from accept thread
            {
                std::unique_lock<std::mutex> lk(q_mu);
                if (incoming_q.empty() && pending_q.empty() && paused_q.empty() && count_active() == 0) {
                    if (worker_stop.load()) break;
                    q_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                        return !incoming_q.empty() || worker_stop.load();
                    });
                }
                while (!incoming_q.empty()) {
                    auto r = std::move(incoming_q.front());
                    incoming_q.pop_front();
                    // Send SSE response headers immediately so clients never time out waiting for headers
                    // during long prefills or while queued behind another long-context request.
                    if (r->stream && !r->send_sse_headers()) {
                        if (r->cli != NC_INVALID_SOCK) { nc_close_sock(r->cli); r->cli = NC_INVALID_SOCK; }
                        continue;
                    }
                    pending_q.push_back(std::move(r));
                }
            }
            if (worker_stop.load()) {
                drain_pipe();
                if (count_active() == 0 && pending_q.empty() && paused_q.empty()) break;
            }

            // Reap disconnected queued/paused clients & send SSE keepalives so waiting clients never time out
            for (auto it = paused_q.begin(); it != paused_q.end();) {
                auto& r = *it;
                if (!r->check_socket_alive() || !r->maybe_send_sse_keepalive()) {
                    std::fprintf(stderr, "[nc-batch] Paused client #%llu disconnected, removing SSD spill.\n",
                                 (unsigned long long)r->req_id);
                    if (!r->spill_path.empty()) {
                        std::error_code ec;
                        std::filesystem::remove(r->spill_path, ec);
                    }
                    if (r->cli != NC_INVALID_SOCK) { nc_close_sock(r->cli); r->cli = NC_INVALID_SOCK; }
                    it = paused_q.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = pending_q.begin(); it != pending_q.end();) {
                auto& r = *it;
                if (!r->check_socket_alive() || !r->maybe_send_sse_keepalive()) {
                    std::fprintf(stderr, "[nc-batch] Queued client #%llu disconnected before admission.\n",
                                 (unsigned long long)r->req_id);
                    if (r->cli != NC_INVALID_SOCK) { nc_close_sock(r->cli); r->cli = NC_INVALID_SOCK; }
                    it = pending_q.erase(it);
                } else {
                    ++it;
                }
            }

            const bool can_admit_now = (find_free_slot() >= 0) &&
                ((!paused_q.empty() && paused_fits_now(paused_q.front())) ||
                 (paused_q.empty() && !pending_q.empty() && pending_fits_now(pending_q.front())));
            if (pipe_st.valid && can_admit_now) {
                drain_pipe();
            }

            // 2. Resume PAUSED_SSD requests first once enough VRAM pages + active headroom are free (zero spill thrashing!)
            while (!paused_q.empty()) {
                int s = find_free_slot();
                if (s < 0) break;
                auto& preq = paused_q.front();
                if (!paused_fits_now(preq)) break;
                auto req = std::move(preq);
                paused_q.pop_front();
                std::string rerr;
                if (!eng.restore_slot_from_ssd(s, req->spill_path, rerr)) {
                    std::fprintf(stderr, "[nc-batch] ERROR restoring #%llu from SSD: %s\n",
                                 (unsigned long long)req->req_id, rerr.c_str());
                    if (!req->sse_hdr_sent && req->cli != NC_INVALID_SOCK) {
                        send_json_response(req->cli, 500, "Internal Server Error",
                            "{\"error\":{\"message\":\"SSD restore failed\",\"type\":\"server_error\"}}", req->cors_hdrs);
                    }
                    if (req->cli != NC_INVALID_SOCK) nc_close_sock(req->cli);
                    continue;
                }
                req->slot_id = s;
                req->phase = req->paused_phase;
                req->spill_path.clear();
                active[s] = req;
                stat_restores.fetch_add(1);
                std::fprintf(stderr, "[nc-batch] Resumed #%llu from SSD -> slot=%d (pos=%d, free_pages=%d)\n",
                             (unsigned long long)req->req_id, s, eng.slot_pos(s), eng.kv_free_pages());
                std::fflush(stderr);
            }

            // 3. Admit new queued requests into free slots ONLY when no paused request is waiting and KV headroom suffices
            while (paused_q.empty() && !pending_q.empty()) {
                int s = find_free_slot();
                if (s < 0) break;
                if (!pending_fits_now(pending_q.front())) break;
                auto req = std::move(pending_q.front());
                pending_q.pop_front();
                eng.slot_reset(s);
                req->slot_id = s;
                req->t_pp0 = std::chrono::steady_clock::now();
                req->phase = BatchReq::Phase::PREFILL;
                req->split_pos = nc_prefix_split_pos(
                    req->prompt_ids.data(), (int)req->prompt_ids.size(), 0,
                    TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END);
                if (eng.ssd_cache_enabled() && (int)req->prompt_ids.size() >= 64) {
                    std::string cerr;
                    int hit = eng.restore_slot_prefix_from_ssd(
                        s, req->prompt_ids.data(), (int)req->prompt_ids.size(), 32, cerr);
                    if (hit > 0) {
                        req->cache_n = hit;
                        req->prompt_off = hit;
                        stat_ssd_prefix_hits.fetch_add(1);
                        std::fprintf(stderr, "[nc-ssd] Prefix checkpoint HIT #%llu (slot=%d): reused %d/%zu tok from SSD!\n",
                                     (unsigned long long)req->req_id, s, hit, req->prompt_ids.size());
                        std::fflush(stderr);
                    }
                }
                active[s] = req;
                if (count_active() == 1) eng.reset_stats();
            }

            stat_active.store(count_active());
            stat_queued.store((int)pending_q.size());
            stat_paused.store((int)paused_q.size());

            // 4. Reap disconnected clients & send SSE keepalives during long prefills before running GPU work
            for (int s = 0; s < max_slots; ++s) {
                if (!active[s]) continue;
                bool ok_sock = active[s]->check_socket_alive();
                if (ok_sock && active[s]->phase == BatchReq::Phase::PREFILL) {
                    ok_sock = active[s]->maybe_send_sse_keepalive();
                }
                if (!ok_sock) {
                    if (pipe_st.contains_slot(s)) drain_pipe();
                    if (active[s]) {
                        std::fprintf(stderr, "[nc-batch] Client #%llu disconnected (slot=%d), freeing KV pages.\n",
                                     (unsigned long long)active[s]->req_id, s);
                        finish_slot(s, false);
                    }
                }
            }

            int n_act = count_active();
            if (n_act == 0) { drain_pipe(); continue; }

            // 5. Check KV page headroom; if tight with >=2 active slots and SSD spill enabled, pause a victim slot to SSD!
            int min_pages_needed = 0;
            for (int s = 0; s < max_slots; ++s) {
                if (!active[s]) continue;
                int want_toks = eng.slot_pos(s) + 1;
                if (active[s]->phase == BatchReq::Phase::PREFILL) {
                    int rem = (int)active[s]->prompt_ids.size() - active[s]->prompt_off;
                    want_toks = eng.slot_pos(s) + std::min(rem, 16);
                }
                int want_p = (want_toks + eng.kv_page_tokens() - 1) / eng.kv_page_tokens();
                int have_p = eng.slot_page_count(s);
                if (want_p > have_p) min_pages_needed += (want_p - have_p);
            }
            if (min_pages_needed > eng.kv_free_pages() && n_act >= 2 && eng.ssd_cache_enabled()) {
                drain_pipe();
                // Pick highest-index active slot that owns >= 1 KV page (newest request yields to older ones)
                int victim = -1;
                for (int s = max_slots - 1; s >= 0; --s) {
                    if (active[s] && eng.slot_page_count(s) > 0) { victim = s; break; }
                }
                if (victim >= 0) {
                    auto vreq = active[victim];
                    std::string spath = eng.make_ssd_spill_path(victim, ++spill_seq);
                    std::string serr;
                    const int vpos = eng.slot_pos(victim);
                    if (eng.spill_slot_to_ssd(victim, spath, serr)) {
                        vreq->paused_pos = vpos;
                        vreq->paused_phase = vreq->phase;
                        vreq->spill_path = spath;
                        vreq->slot_id = -1;
                        vreq->phase = BatchReq::Phase::PAUSED_SSD;
                        active[victim].reset();
                        paused_q.push_back(std::move(vreq));
                        stat_spills.fetch_add(1);
                        std::fprintf(stderr, "[nc-batch] Paused #%llu (slot=%d, pos=%d) -> SSD %s (free_pages=%d)\n",
                                     (unsigned long long)paused_q.back()->req_id, victim, vpos, spath.c_str(), eng.kv_free_pages());
                        std::fflush(stderr);
                        // Fall through so surviving active slot(s) immediately advance instead of bouncing back to Step 2!
                        n_act = count_active();
                        if (n_act == 0) continue;
                    } else {
                        std::fprintf(stderr, "[nc-batch] WARNING: SSD spill failed for slot %d: %s\n", victim, serr.c_str());
                    }
                }
            }

            // 6. FAST PATH: Solo request on Slot 0 in DECODE with MTP ready -> full MTP-3 + CUDA Graphs (zero regression!)
            //    Runs even if oversized requests wait in pending_q/paused_q so Slot 0 finishes 2.5x faster and frees KV!
            if (n_act == 1 && pipe_st.valid) drain_pipe();
            if (n_act == 1 && active[0] && active[0]->phase == BatchReq::Phase::DECODE &&
                eng.slot_mtp_ready(0) && (active[0]->temp <= 0.0f || opts.mtp_sample)) {
                auto& req = active[0];
                const int depth = std::min(req->req_mtp_depth, std::max(0, req->max_tokens - req->gen_cnt));
                // depth 0 (mtp_depth 0 requests, or the last token of any request) also takes this path: the
                // single-stream forward runs its GDP segments as CUDA graphs and can still use lookup drafts.
                if (depth >= 0 && eng.slot_can_grow(0, eng.slot_pos(0) + depth + 1)) {
                    std::vector<int> step_toks;
                    std::string merr;
                    NcSamplingParams sp{req->temp, req->top_p, req->min_p, req->top_k};
                    const bool ok = eng.slot_step_mtp(
                        0, req->next_token, depth,
                        (req->temp > 0.0f) ? &sp : nullptr,
                        &req->rng, step_toks, merr);
                    if (!ok) {
                        std::fprintf(stderr, "[nc-batch] MTP step error (#%llu): %s\n",
                                     (unsigned long long)req->req_id, merr.c_str());
                        finish_slot(0, false);
                        continue;
                    }
                    bool keep = true;
                    for (size_t si = 0; si < step_toks.size(); ++si) {
                        if (!req->consume_token(step_toks[si], tok)) { keep = false; break; }
                    }
                    if (!keep || !req->client_alive || req->gen_cnt >= req->max_tokens || eng.slot_pos(0) >= opts.max_ctx - 1) {
                        finish_slot(0, true);
                    } else {
                        req->next_token = step_toks.back();
                    }
                    continue;
                }
            }

            // 6.5. DUAL-GPU 2-STAGE PIPELINE MICRO-BATCHING for pure-decode B=2..4 (overlaps GPU 0 || GPU 1!)
            int n_dec = 0, n_pref = 0;
            for (int s = 0; s < max_slots; ++s) {
                if (!active[s]) continue;
                if (active[s]->phase == BatchReq::Phase::DECODE) ++n_dec;
                else if (active[s]->phase == BatchReq::Phase::PREFILL) ++n_pref;
            }
            if (n_pref == 0 && n_dec >= 2 && eng.can_pipe_batch()) {
                std::vector<int> ready_slots;
                bool kv_tight = false;
                for (int s = 0; s < max_slots; ++s) {
                    auto& req = active[s];
                    if (!req || req->phase != BatchReq::Phase::DECODE) continue;
                    if (pipe_st.contains_slot(s)) continue;
                    if (eng.slot_pos(s) >= opts.max_ctx - 1) {
                        req->finish_reason = "length";
                        finish_slot(s, true);
                        continue;
                    }
                    if (!eng.slot_can_grow(s, eng.slot_pos(s) + 1)) { kv_tight = true; break; }
                    ready_slots.push_back(s);
                }
                if (!kv_tight && (!ready_slots.empty() || pipe_st.valid)) {
                    // On prologue (!pipe_st.valid), feed the first half (MB0) into GPU 0 so next tick overlaps MB1 || MB0!
                    const int take_n = pipe_st.valid
                        ? (int)ready_slots.size()
                        : std::max(1, (int)ready_slots.size() / 2);
                    std::vector<NcBatchSegment> s0_segs;
                    s0_segs.reserve((size_t)take_n);
                    for (int i = 0; i < take_n; ++i) {
                        const int s = ready_slots[(size_t)i];
                        auto& req = active[s];
                        NcBatchSegment sg;
                        sg.slot_id = s;
                        sg.token_ids = &req->next_token;
                        sg.n_tokens = 1;
                        sg.want_logits = true;
                        sg.temp = req->temp;
                        sg.top_p = req->top_p;
                        sg.min_p = req->min_p;
                        sg.top_k = req->top_k;
                        sg.rng_seed = req->rng();
                        s0_segs.push_back(sg);
                    }
                    std::vector<NcBatchSegment> done_segs;
                    std::string perr;
                    if (!eng.forward_batch_pipe_step(s0_segs.empty() ? nullptr : &s0_segs, pipe_st, &done_segs, perr)) {
                        std::fprintf(stderr, "[nc-batch] forward_batch_pipe_step ERROR: %s\n", perr.c_str());
                        for (int s = 0; s < max_slots; ++s) {
                            if (active[s]) finish_slot(s, false);
                        }
                        pipe_st.clear();
                        continue;
                    }
                    consume_pipe_outputs(done_segs);
                    continue;
                }
            }
            if (pipe_st.valid) {
                drain_pipe();
                continue;
            }

            // 7. 4-WAY CONTINUOUS BATCHING RAGGED STEP (mixed decode + bounded chunked prefill!)
            const int prefill_budget = (n_dec > 0)
                ? std::min(opts.prefill_chunk, std::max(16, opts.max_chunk - n_dec))
                : opts.max_chunk;

            std::vector<NcBatchSegment> segs;
            std::vector<int> seg_slots;
            std::vector<bool> seg_is_prefill;
            bool added_prefill = false;

            // Add all decoding slots first (1 token each)
            for (int s = 0; s < max_slots; ++s) {
                auto& req = active[s];
                if (!req || req->phase != BatchReq::Phase::DECODE) continue;
                if (eng.slot_pos(s) >= opts.max_ctx - 1) {
                    req->finish_reason = "length";
                    finish_slot(s, true);
                    continue;
                }
                if (!eng.slot_can_grow(s, eng.slot_pos(s) + 1)) continue;
                NcBatchSegment sg;
                sg.slot_id = s;
                sg.token_ids = &req->next_token;
                sg.n_tokens = 1;
                sg.want_logits = true;
                sg.temp = req->temp;
                sg.top_p = req->top_p;
                sg.min_p = req->min_p;
                sg.top_k = req->top_k;
                sg.rng_seed = req->rng();
                segs.push_back(sg);
                seg_slots.push_back(s);
                seg_is_prefill.push_back(false);
            }

            // Add up to one prefilling slot's next bounded chunk
            for (int s = 0; s < max_slots && !added_prefill; ++s) {
                auto& req = active[s];
                if (!req || req->phase != BatchReq::Phase::PREFILL) continue;
                const int rem = (int)req->prompt_ids.size() - req->prompt_off;
                if (rem <= 0) continue;
                int chunk = std::min(rem, prefill_budget);
                if (req->split_pos > req->prompt_off && req->prompt_off + chunk > req->split_pos) {
                    chunk = req->split_pos - req->prompt_off;
                }
                // Respect remaining free pages so this chunk always fits cleanly
                const int cur_p = eng.slot_pos(s);
                const int have_cap = eng.slot_page_count(s) * eng.kv_page_tokens();
                const int max_grow_toks = (have_cap - cur_p) + std::max(0, eng.kv_free_pages() - n_dec) * eng.kv_page_tokens();
                if (max_grow_toks <= 0) continue;
                chunk = std::min(chunk, max_grow_toks);
                if (chunk <= 0) continue;

                NcBatchSegment sg;
                sg.slot_id = s;
                sg.token_ids = req->prompt_ids.data() + req->prompt_off;
                sg.n_tokens = chunk;
                sg.want_logits = (req->prompt_off + chunk == (int)req->prompt_ids.size());
                sg.temp = req->temp;
                sg.top_p = req->top_p;
                sg.min_p = req->min_p;
                sg.top_k = req->top_k;
                sg.rng_seed = req->rng();
                segs.push_back(sg);
                seg_slots.push_back(s);
                seg_is_prefill.push_back(true);
                added_prefill = true;
            }

            if (segs.empty()) {
                // Edge case: KV pool completely full with 1 slot or no progress -> abort highest slot cleanly
                std::fprintf(stderr, "[nc-batch] WARNING: no runnable segments (free_pages=%d, active=%d)\n",
                             eng.kv_free_pages(), count_active());
                for (int s = max_slots - 1; s >= 0; --s) {
                    if (active[s]) { active[s]->finish_reason = "length"; finish_slot(s, false); break; }
                }
                continue;
            }

            std::string ferr;
            if (!eng.forward_batch_ragged(segs, ferr)) {
                std::fprintf(stderr, "[nc-batch] forward_batch_ragged ERROR: %s\n", ferr.c_str());
                for (int s : seg_slots) {
                    if (active[s]) {
                        if (!active[s]->sse_hdr_sent && active[s]->cli != NC_INVALID_SOCK) {
                            send_json_response(active[s]->cli, 500, "Internal Server Error",
                                "{\"error\":{\"message\":\"" + json_escape(ferr) + "\",\"type\":\"server_error\"}}",
                                active[s]->cors_hdrs);
                            active[s]->client_alive = false;
                        }
                        finish_slot(s, false);
                    }
                }
                continue;
            }

            // 8. Advance every slot in the executed batch and stream SSE deltas immediately
            for (size_t i = 0; i < segs.size(); ++i) {
                const int s = seg_slots[i];
                auto& req = active[s];
                if (!req) continue;
                if (seg_is_prefill[i]) {
                    req->prompt_off += segs[i].n_tokens;
                    if (req->split_pos > 0 && req->prompt_off == req->split_pos &&
                        !req->split_ckpt_saved && eng.ssd_cache_enabled() && req->prompt_off >= 64) {
                        std::string cerr;
                        eng.save_slot_ssd_checkpoint(s, cerr);
                        req->split_ckpt_saved = true;
                    }
                    if (req->prompt_off >= (int)req->prompt_ids.size()) {
                        auto t_pp1 = std::chrono::steady_clock::now();
                        req->pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - req->t_pp0).count();
                        req->t_tg0 = t_pp1;
                        req->phase = BatchReq::Phase::DECODE;
                        req->next_token = segs[i].out_next_token;
                        if (req->stream && !req->start_sse()) {
                            finish_slot(s, false);
                            continue;
                        }
                        if (!req->consume_token(req->next_token, tok) || !req->client_alive || req->gen_cnt >= req->max_tokens) {
                            finish_slot(s, true);
                        }
                    }
                } else {
                    req->next_token = segs[i].out_next_token;
                    if (!req->consume_token(req->next_token, tok) || !req->client_alive || req->gen_cnt >= req->max_tokens) {
                        finish_slot(s, true);
                    }
                }
            }
        }
    });

    // Main Accept / Fast-Control-Endpoint Thread (responds to /health, /v1/models, /v1/status instantly!)
    for (; !(*stop_sig);) {
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        nc_sock_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == NC_INVALID_SOCK) {
#ifndef _WIN32
            if (*stop_sig || errno == EINTR) {
                if (*stop_sig) break;
            }
#endif
            continue;
        }
        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#ifdef _WIN32
        DWORD rcv_to = 30000, snd_to = 300000;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&snd_to), sizeof(snd_to));
#else
        timeval rcv_to{30, 0}, snd_to{300, 0};
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &snd_to, sizeof(snd_to));
#endif

        HttpRequest req;
        if (!read_http_request(cli, req)) {
            nc_close_sock(cli);
            continue;
        }
        std::string req_origin;
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
        const std::string cors_hdrs = build_cors_headers(bind_loopback, req_origin);

        if (req.method == "OPTIONS") {
            send_str(cli, "HTTP/1.1 204 No Content\r\n" + cors_hdrs + "Content-Length: 0\r\nConnection: close\r\n\r\n");
            nc_close_sock(cli);
            continue;
        }
        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health" || req.path == "/v1/status")) {
            const auto& pl = eng.placement();
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"model\":\"" << json_escape(model_id)
                << "\",\"gpus\":" << pl.num_gpus
                << ",\"mtp\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"max_ctx\":" << opts.max_ctx
                << ",\"max_batch\":" << max_slots
                << ",\"active_slots\":" << stat_active.load()
                << ",\"queued_requests\":" << stat_queued.load()
                << ",\"paused_ssd_requests\":" << stat_paused.load()
                << ",\"kv_free_pages\":" << eng.kv_free_pages()
                << ",\"kv_total_pages\":" << eng.kv_total_pages()
                << ",\"kv_page_tokens\":" << eng.kv_page_tokens()
                << ",\"ssd_cache_enabled\":" << (eng.ssd_cache_enabled() ? "true" : "false")
                << ",\"ssd_checkpoints\":" << eng.ssd_checkpoint_count()
                << ",\"ssd_cache_bytes\":" << eng.ssd_checkpoint_bytes()
                << ",\"ssd_spills\":" << stat_spills.load()
                << ",\"ssd_restores\":" << stat_restores.load()
                << ",\"ssd_prefix_hits\":" << stat_ssd_prefix_hits.load()
                << ",\"vram_experts\":" << pl.total_vram_experts
                << ",\"total_experts\":" << pl.total_moe_experts << "}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                << "\",\"object\":\"model\",\"owned_by\":\"strata-nemochonk\",\"max_model_len\":"
                << opts.max_ctx << "}]}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/chat/completions")) {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        JVal jreq;
        JParser parser{req.body, 0};
        if (!parser.parse_value(jreq) || jreq.type != JVal::Obj) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        const JVal* jmsgs = jreq.get("messages");
        if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        std::vector<TekkenTokenizer::ChatMessage> msgs;
        std::vector<std::string> image_urls;
        msgs.reserve(jmsgs->arr.size());
        for (const auto& jm : jmsgs->arr) {
            if (jm.type != JVal::Obj) continue;
            TekkenTokenizer::ChatMessage m;
            if (const auto* r = jm.get("role")) m.role = r->as_str("user");
            if (const auto* c = jm.get("content")) m.content = extract_message_text(*c, &image_urls);
            if (const auto* rc = jm.get("reasoning_content")) m.reasoning_content = rc->as_str();
            if (const auto* tcs = jm.get("tool_calls"); tcs && tcs->type == JVal::Arr) {
                for (const auto& jtc : tcs->arr) {
                    if (jtc.type != JVal::Obj) continue;
                    const JVal* jfn = jtc.get("function");
                    const JVal* src = (jfn && jfn->type == JVal::Obj) ? jfn : &jtc;
                    TekkenTokenizer::ToolCall tc;
                    if (const auto* nm = src->get("name")) tc.name = nm->as_str();
                    if (const auto* ar = src->get("arguments")) tc.arguments = (ar->type == JVal::Str) ? ar->s : ar->dump();
                    if (tc.arguments.empty()) tc.arguments = "{}";
                    if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
                }
            }
            msgs.push_back(std::move(m));
        }

        std::string tools_json;
        const JVal* jtc_choice = jreq.get("tool_choice");
        const bool tools_disabled = (jtc_choice && jtc_choice->type == JVal::Str && jtc_choice->s == "none");
        if (!tools_disabled) {
            if (const auto* jtools = jreq.get("tools"); jtools && jtools->type == JVal::Arr && !jtools->arr.empty()) {
                tools_json = jtools->dump();
            }
        }

        auto breq = std::make_shared<BatchReq>();
        breq->cli = cli;
        breq->req_id = req_counter.fetch_add(1) + 1;
        breq->model_id = model_id;
        breq->cors_hdrs = cors_hdrs;
        breq->created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        breq->comp_id = "chatcmpl-nc-" + std::to_string(breq->created_ts) + "-" + std::to_string(breq->req_id);
        breq->stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;
        breq->max_tokens = scfg.default_max_tokens;
        if (const auto* mt = jreq.get("max_completion_tokens")) breq->max_tokens = mt->as_int(breq->max_tokens);
        else if (const auto* mt2 = jreq.get("max_tokens")) breq->max_tokens = mt2->as_int(breq->max_tokens);
        if (breq->max_tokens < 1) breq->max_tokens = 1;

        breq->temp = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg.default_temp) : scfg.default_temp;
        breq->top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg.default_top_p) : scfg.default_top_p;
        breq->min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg.default_min_p) : scfg.default_min_p;
        breq->top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg.default_top_k) : scfg.default_top_k;
        breq->seed = jreq.get("seed") ? (uint64_t)std::llround(jreq.get("seed")->as_num((double)scfg.default_seed)) : scfg.default_seed;
        breq->rng.seed(breq->seed);
        breq->req_mtp_depth = opts.mtp_depth;
        if (const auto* jmd = jreq.get("mtp_depth")) breq->req_mtp_depth = std::clamp(jmd->as_int(opts.mtp_depth), 0, 5);

        std::string reasoning_effort = scfg.default_reasoning_effort;
        if (const auto* re = jreq.get("reasoning_effort")) reasoning_effort = re->as_str(reasoning_effort);
        if (const auto* ctk = jreq.get("chat_template_kwargs"); ctk && ctk->type == JVal::Obj) {
            if (const auto* et = ctk->get("enable_thinking")) {
                if (et->type == JVal::Bool && !et->b) reasoning_effort = "none";
            }
            if (const auto* re2 = ctk->get("reasoning_effort")) reasoning_effort = re2->as_str(reasoning_effort);
        }
        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) breq->stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) breq->stop_seqs.push_back(it.s);
                }
            }
        }

        breq->prompt_ids = tok.encode_chat_v15_messages(msgs, reasoning_effort, tools_json);
        if ((int)breq->prompt_ids.size() >= opts.max_ctx) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds configured max_ctx\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        int room = opts.max_ctx - (int)breq->prompt_ids.size();
        if (breq->max_tokens > room) breq->max_tokens = room;

        if (breq->stream && !breq->send_sse_headers()) {
            nc_close_sock(cli);
            continue;
        }

        {
            std::lock_guard<std::mutex> lk(q_mu);
            incoming_q.push_back(std::move(breq));
        }
        q_cv.notify_one();
    }

    worker_stop.store(true);
    q_cv.notify_all();
    if (sched_thread.joinable()) sched_thread.join();
    std::fprintf(stderr, "[nc-http] Batched server shutting down gracefully (flushing eprof)...\n");
    std::fflush(stderr);
    nc_close_sock(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk::http_detail
