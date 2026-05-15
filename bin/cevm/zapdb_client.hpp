// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// zapdb_client.hpp: outbound ZAP client for the luxd-side ZAP rpcdb
// server, plus a `RemoteZapDB` ZapDB implementation that uses it.
//
// Wire format mirrors the existing ZAP transport in
// ~/work/lux/api/zap/transport.go and zap_server.hpp:
//   [4-byte BE length][1-byte msg_type][4-byte BE reqID][payload]
// Response frames OR MSG_RESPONSE_FLAG (0x80) on the type byte; error
// responses additionally OR MSG_ERROR_FLAG (0x40), and carry the error
// string (length-prefixed by the application encoding, NOT by the
// transport).
//
// MsgType IDs are LOCAL to this channel (the db listener is a separate
// ZAP listener from the lifecycle one). 1..12; see PREMORTEM Phase E.

#pragma once

#include "zapdb.hpp"
#include "zap_server.hpp"  // reuses Reader/Writer/read_frame/write_frame_locked

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace cevm
{

// MsgType IDs for the ZAP db channel. Local to this listener; do NOT
// collide with VM lifecycle IDs because the db listener is a SEPARATE
// ZAP listener.
enum class DBMsgType : uint8_t
{
    Has = 1,
    Get = 2,
    Put = 3,
    Delete = 4,
    WriteBatch = 5,
    Compact = 6,
    Close = 7,
    HealthCheck = 8,
    IteratorNew = 9,
    IteratorNext = 10,
    IteratorError = 11,
    IteratorRelease = 12,
};

// Error byte values (matches proto/zap/rpcdb.Error).
constexpr uint8_t DB_ERR_UNSPECIFIED = 0;
constexpr uint8_t DB_ERR_CLOSED = 1;
constexpr uint8_t DB_ERR_NOT_FOUND = 2;

// ZapClient: outbound ZAP transport. Dial a host:port, multiplex
// requests by a monotonic uint32 reqID, demux responses on a background
// reader thread. One mutex serializes all writes.
class ZapClient
{
public:
    ZapClient() = default;
    ~ZapClient() { close(); }

    bool dial(const std::string& addr, std::string& err)
    {
        // Parse host:port.
        auto colon = addr.rfind(':');
        if (colon == std::string::npos) {
            err = "zap_client: invalid addr " + addr;
            return false;
        }
        std::string host = addr.substr(0, colon);
        int port = std::atoi(addr.substr(colon + 1).c_str());
        if (port <= 0 || port > 65535) {
            err = "zap_client: invalid port in " + addr;
            return false;
        }

        int s = ::socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0) {
            err = "zap_client: socket() failed";
            return false;
        }

        struct sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &sa.sin_addr) != 1) {
            // Fall back to gethostbyname for "localhost" etc.
            struct hostent* he = ::gethostbyname(host.c_str());
            if (he == nullptr) {
                err = "zap_client: cannot resolve " + host;
                ::close(s);
                return false;
            }
            std::memcpy(&sa.sin_addr, he->h_addr_list[0],
                        static_cast<size_t>(he->h_length));
        }

        if (::connect(s, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa)) < 0) {
            err = "zap_client: connect to " + addr + " failed";
            ::close(s);
            return false;
        }

        fd_ = s;
        running_.store(true);
        reader_ = std::thread([this]() { read_loop(); });
        return true;
    }

    void close()
    {
        if (!running_.exchange(false)) return;
        if (fd_ >= 0) {
            ::shutdown(fd_, SHUT_RDWR);
            ::close(fd_);
            fd_ = -1;
        }
        if (reader_.joinable()) reader_.join();

        // Fail any pending requests.
        std::lock_guard<std::mutex> lk(pending_mu_);
        for (auto& [id, p] : pending_) {
            Response r;
            r.err_str = "zap_client: connection closed";
            r.is_error = true;
            try { p->set_value(std::move(r)); } catch (...) {}
        }
        pending_.clear();
    }

    struct Response
    {
        uint8_t resp_type{0};
        std::vector<uint8_t> payload;
        bool is_error{false};
        std::string err_str;
    };

    // Send a request and block until the response arrives. Thread safe
    // — writes are serialized through write_mu_.
    Response call(uint8_t msg_type, const uint8_t* body, size_t body_len)
    {
        if (!running_.load()) {
            Response r;
            r.is_error = true;
            r.err_str = "zap_client: not connected";
            return r;
        }

        uint32_t req_id = next_id_.fetch_add(1);
        auto promise = std::make_shared<std::promise<Response>>();
        auto fut = promise->get_future();

        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            pending_[req_id] = promise;
        }

        // Build payload: [reqID(4)][body].
        std::vector<uint8_t> payload(4 + body_len);
        payload[0] = static_cast<uint8_t>(req_id >> 24);
        payload[1] = static_cast<uint8_t>(req_id >> 16);
        payload[2] = static_cast<uint8_t>(req_id >> 8);
        payload[3] = static_cast<uint8_t>(req_id);
        if (body_len > 0) std::memcpy(payload.data() + 4, body, body_len);

        if (!write_frame_locked(fd_, write_mu_, msg_type, payload.data(), payload.size())) {
            Response r;
            r.is_error = true;
            r.err_str = "zap_client: write failed";
            std::lock_guard<std::mutex> lk(pending_mu_);
            pending_.erase(req_id);
            return r;
        }

        return fut.get();
    }

private:
    void read_loop()
    {
        while (running_.load()) {
            uint8_t raw_type;
            std::vector<uint8_t> payload;
            if (!read_frame(fd_, raw_type, payload)) {
                running_.store(false);
                break;
            }

            if (payload.size() < 4) continue;
            uint32_t req_id = static_cast<uint32_t>(payload[0]) << 24 |
                              static_cast<uint32_t>(payload[1]) << 16 |
                              static_cast<uint32_t>(payload[2]) << 8 |
                              static_cast<uint32_t>(payload[3]);

            std::shared_ptr<std::promise<Response>> p;
            {
                std::lock_guard<std::mutex> lk(pending_mu_);
                auto it = pending_.find(req_id);
                if (it == pending_.end()) continue;
                p = it->second;
                pending_.erase(it);
            }

            Response resp;
            resp.resp_type = raw_type;
            // Strip response/error flags to know base type for caller.
            bool is_error = (raw_type & 0x40) != 0;
            resp.is_error = is_error;
            if (is_error) {
                // Error payload: [u32 len][bytes] starting at offset 4.
                if (payload.size() < 8) {
                    resp.err_str = "zap_client: malformed error response";
                } else {
                    uint32_t elen = static_cast<uint32_t>(payload[4]) << 24 |
                                    static_cast<uint32_t>(payload[5]) << 16 |
                                    static_cast<uint32_t>(payload[6]) << 8 |
                                    static_cast<uint32_t>(payload[7]);
                    if (8 + elen <= payload.size()) {
                        resp.err_str.assign(reinterpret_cast<const char*>(payload.data() + 8), elen);
                    } else {
                        resp.err_str = "zap_client: truncated error response";
                    }
                }
            } else {
                // Success payload: rest of bytes after reqID.
                resp.payload.assign(payload.begin() + 4, payload.end());
            }

            try { p->set_value(std::move(resp)); } catch (...) {}
        }

        // Drain pending on connection death.
        std::lock_guard<std::mutex> lk(pending_mu_);
        for (auto& [id, p] : pending_) {
            Response r;
            r.is_error = true;
            r.err_str = "zap_client: connection lost";
            try { p->set_value(std::move(r)); } catch (...) {}
        }
        pending_.clear();
    }

    int fd_{-1};
    std::atomic<bool> running_{false};
    std::thread reader_;
    std::mutex write_mu_;
    std::mutex pending_mu_;
    std::map<uint32_t, std::shared_ptr<std::promise<Response>>> pending_;
    std::atomic<uint32_t> next_id_{1};
};

// Convert a u8 db error byte to a string (empty for success).
inline std::string db_err_str(uint8_t err)
{
    switch (err) {
    case DB_ERR_UNSPECIFIED: return "";
    case DB_ERR_CLOSED:      return "database closed";
    case DB_ERR_NOT_FOUND:   return "not found";
    default:                 return "database error";
    }
}

// RemoteZapDB: outbound ZAP rpcdb client wrapped as a ZapDB. All
// operations dispatch as a single ZapClient::call; replies are decoded
// into the (bool, err) interface that ZapDB exposes.
class RemoteZapDB final : public ZapDB
{
public:
    explicit RemoteZapDB(std::string addr) : addr_(std::move(addr)) {}

    ~RemoteZapDB() override
    {
        // Best-effort close; ignore err.
        std::string err;
        close(err);
    }

    bool dial(std::string& err) { return client_.dial(addr_, err); }

    bool has(const uint8_t* k, size_t kn, std::string& err) override
    {
        Writer body;
        body.write_bytes(k, kn);
        auto r = client_.call(static_cast<uint8_t>(DBMsgType::Has),
                              body.data(), body.size());
        if (r.is_error) { err = r.err_str; return false; }
        Reader rd(r.payload.data(), r.payload.size());
        uint8_t has_b, err_b;
        if (!rd.read_u8(has_b) || !rd.read_u8(err_b)) {
            err = "rpcdb: malformed Has response";
            return false;
        }
        if (err_b == DB_ERR_NOT_FOUND) return false;
        if (err_b != DB_ERR_UNSPECIFIED) { err = db_err_str(err_b); return false; }
        return has_b != 0;
    }

    bool get(const uint8_t* k, size_t kn, Value& out, std::string& err) override
    {
        Writer body;
        body.write_bytes(k, kn);
        auto r = client_.call(static_cast<uint8_t>(DBMsgType::Get),
                              body.data(), body.size());
        if (r.is_error) { err = r.err_str; return false; }
        Reader rd(r.payload.data(), r.payload.size());
        std::vector<uint8_t> value;
        uint8_t err_b;
        if (!rd.read_bytes(value) || !rd.read_u8(err_b)) {
            err = "rpcdb: malformed Get response";
            return false;
        }
        if (err_b == DB_ERR_NOT_FOUND) return false;
        if (err_b != DB_ERR_UNSPECIFIED) { err = db_err_str(err_b); return false; }
        out = std::move(value);
        return true;
    }

    bool put(const uint8_t* k, size_t kn, const uint8_t* v, size_t vn,
             std::string& err) override
    {
        Writer body;
        body.write_bytes(k, kn);
        body.write_bytes(v, vn);
        auto r = client_.call(static_cast<uint8_t>(DBMsgType::Put),
                              body.data(), body.size());
        if (r.is_error) { err = r.err_str; return false; }
        Reader rd(r.payload.data(), r.payload.size());
        uint8_t err_b;
        if (!rd.read_u8(err_b)) { err = "rpcdb: malformed Put response"; return false; }
        if (err_b != DB_ERR_UNSPECIFIED) { err = db_err_str(err_b); return false; }
        return true;
    }

    bool del(const uint8_t* k, size_t kn, std::string& err) override
    {
        Writer body;
        body.write_bytes(k, kn);
        auto r = client_.call(static_cast<uint8_t>(DBMsgType::Delete),
                              body.data(), body.size());
        if (r.is_error) { err = r.err_str; return false; }
        Reader rd(r.payload.data(), r.payload.size());
        uint8_t err_b;
        if (!rd.read_u8(err_b)) { err = "rpcdb: malformed Delete response"; return false; }
        if (err_b != DB_ERR_UNSPECIFIED) { err = db_err_str(err_b); return false; }
        return true;
    }

    bool write_batch(const Batch& b, std::string& err) override
    {
        Writer body;

        // Count puts and deletes.
        uint32_t nputs = 0, ndels = 0;
        for (const auto& e : b.entries()) {
            if (e.op == Batch::Op::Put) ++nputs;
            else ++ndels;
        }
        body.write_u32(nputs);
        for (const auto& e : b.entries()) {
            if (e.op == Batch::Op::Put) {
                body.write_bytes(e.key);
                body.write_bytes(e.value);
            }
        }
        body.write_u32(ndels);
        for (const auto& e : b.entries()) {
            if (e.op == Batch::Op::Delete) {
                body.write_bytes(e.key);
            }
        }

        auto r = client_.call(static_cast<uint8_t>(DBMsgType::WriteBatch),
                              body.data(), body.size());
        if (r.is_error) { err = r.err_str; return false; }
        Reader rd(r.payload.data(), r.payload.size());
        uint8_t err_b;
        if (!rd.read_u8(err_b)) { err = "rpcdb: malformed WriteBatch response"; return false; }
        if (err_b != DB_ERR_UNSPECIFIED) { err = db_err_str(err_b); return false; }
        return true;
    }

    bool close(std::string& err) override
    {
        if (closed_.exchange(true)) return true;
        Writer body;
        auto r = client_.call(static_cast<uint8_t>(DBMsgType::Close),
                              body.data(), body.size());
        client_.close();
        if (r.is_error) { err = r.err_str; return false; }
        Reader rd(r.payload.data(), r.payload.size());
        uint8_t err_b;
        if (!rd.read_u8(err_b)) { err = "rpcdb: malformed Close response"; return false; }
        if (err_b != DB_ERR_UNSPECIFIED && err_b != DB_ERR_CLOSED) {
            err = db_err_str(err_b);
            return false;
        }
        return true;
    }

    std::vector<std::pair<Key, Value>> snapshot_with_prefix(
        const Key& prefix, std::string& err) override
    {
        std::vector<std::pair<Key, Value>> out;

        // IteratorNew: bytes start, bytes prefix.
        Writer iter_body;
        iter_body.write_bytes(nullptr, 0);              // start = nil
        iter_body.write_bytes(prefix.data(), prefix.size());
        auto iter_resp = client_.call(static_cast<uint8_t>(DBMsgType::IteratorNew),
                                       iter_body.data(), iter_body.size());
        if (iter_resp.is_error) { err = iter_resp.err_str; return out; }
        Reader irds(iter_resp.payload.data(), iter_resp.payload.size());
        uint64_t iter_id;
        if (!irds.read_u64(iter_id)) { err = "rpcdb: malformed IteratorNew"; return out; }

        // Loop IteratorNext until empty.
        for (;;) {
            Writer next_body;
            next_body.write_u64(iter_id);
            auto nr = client_.call(static_cast<uint8_t>(DBMsgType::IteratorNext),
                                    next_body.data(), next_body.size());
            if (nr.is_error) { err = nr.err_str; break; }
            Reader nrd(nr.payload.data(), nr.payload.size());
            uint32_t n;
            if (!nrd.read_u32(n)) { err = "rpcdb: malformed IteratorNext"; break; }
            if (n == 0) break;
            for (uint32_t i = 0; i < n; ++i) {
                Key k;
                Value v;
                if (!nrd.read_bytes(k) || !nrd.read_bytes(v)) {
                    err = "rpcdb: truncated IteratorNext data";
                    break;
                }
                out.emplace_back(std::move(k), std::move(v));
            }
            if (!err.empty()) break;
        }

        // IteratorRelease — best-effort. Do not overwrite an existing
        // err with a release failure.
        Writer rel_body;
        rel_body.write_u64(iter_id);
        auto rr = client_.call(static_cast<uint8_t>(DBMsgType::IteratorRelease),
                               rel_body.data(), rel_body.size());
        if (rr.is_error && err.empty()) err = rr.err_str;

        return out;
    }

private:
    std::string addr_;
    ZapClient client_;
    std::atomic<bool> closed_{false};
};

}  // namespace cevm
