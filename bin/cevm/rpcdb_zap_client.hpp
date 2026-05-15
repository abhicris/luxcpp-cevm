// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// rpcdb_zap_client.hpp: outbound rpcdb client over the ZAP transport.
//
//   cevm::RpcdbZapClient — Database implementation that dials luxd's
//                          ZAP rpcdb listener and dispatches each
//                          Has/Get/Put/Delete/WriteBatch/Iterator*
//                          op as a single ZAP request.
//
// Transport: lux::zap::ZapClient from ~/work/luxcpp/zap-cpp-core
// (Layer A — framing, reqID multiplexing). This file is Layer B/C —
// it owns the rpcdb MsgType ids and the per-op encoding only.
//
// Wire layout (matches ~/work/lux/api/zap/transport.go):
//   [4-byte BE length][1-byte msg_type][4-byte BE reqID][payload]
// Response frames OR MsgResponseFlag (0x80); error responses additionally
// OR MsgErrorFlag (0x40) and carry the error string in the body.
//
// The rpcdb listener is a SEPARATE ZAP listener from the chainvm
// lifecycle one, so MsgType ids 1..12 are local to this channel and do
// not collide with the chainvm-side ids in zap_server.hpp.
//
// Naming: when a future RpcdbQuicClient lands, it slots in beside this
// file with the same Database interface; the only difference is the
// transport (`lux::quic::QuicClient` vs `lux::zap::ZapClient`).

#pragma once

#include "database.hpp"

#include <lux/zap/wire.hpp>
#include <lux/zap/client.hpp>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cevm
{

// MsgType IDs for the ZAP rpcdb channel. Local to this listener; do NOT
// collide with chainvm lifecycle IDs because the rpcdb listener is a
// SEPARATE ZAP listener. Must fit in lux::zap::MsgTypeMask (0x3F).
enum class DBMsgType : uint8_t
{
    Has             = 1,
    Get             = 2,
    Put             = 3,
    Delete          = 4,
    WriteBatch      = 5,
    Compact         = 6,
    Close           = 7,
    HealthCheck     = 8,
    IteratorNew     = 9,
    IteratorNext    = 10,
    IteratorError   = 11,
    IteratorRelease = 12,
};

// Error byte values (matches proto/zap/rpcdb.Error).
constexpr uint8_t DB_ERR_UNSPECIFIED = 0;
constexpr uint8_t DB_ERR_CLOSED      = 1;
constexpr uint8_t DB_ERR_NOT_FOUND   = 2;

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

// RpcdbZapClient: outbound rpcdb client over the ZAP transport, exposed
// as a Database. All operations dispatch as a single
// lux::zap::ZapClient::call; replies are decoded into the (bool, err)
// interface that Database exposes.
class RpcdbZapClient final : public Database
{
public:
    explicit RpcdbZapClient(std::string addr) : addr_(std::move(addr)) {}

    ~RpcdbZapClient() override
    {
        // Best-effort close; ignore err.
        std::string err;
        close(err);
    }

    bool dial(std::string& err) { return client_.dial(addr_, err); }

    bool has(const uint8_t* k, size_t kn, std::string& err) override
    {
        lux::zap::Writer body;
        body.write_bytes(k, kn);
        auto r = client_.call(DBMsgType::Has, body);
        if (r.is_error) { err = r.err_str; return false; }
        lux::zap::Reader rd(r.payload.data(), r.payload.size());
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
        lux::zap::Writer body;
        body.write_bytes(k, kn);
        auto r = client_.call(DBMsgType::Get, body);
        if (r.is_error) { err = r.err_str; return false; }
        lux::zap::Reader rd(r.payload.data(), r.payload.size());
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
        lux::zap::Writer body;
        body.write_bytes(k, kn);
        body.write_bytes(v, vn);
        auto r = client_.call(DBMsgType::Put, body);
        if (r.is_error) { err = r.err_str; return false; }
        lux::zap::Reader rd(r.payload.data(), r.payload.size());
        uint8_t err_b;
        if (!rd.read_u8(err_b)) { err = "rpcdb: malformed Put response"; return false; }
        if (err_b != DB_ERR_UNSPECIFIED) { err = db_err_str(err_b); return false; }
        return true;
    }

    bool del(const uint8_t* k, size_t kn, std::string& err) override
    {
        lux::zap::Writer body;
        body.write_bytes(k, kn);
        auto r = client_.call(DBMsgType::Delete, body);
        if (r.is_error) { err = r.err_str; return false; }
        lux::zap::Reader rd(r.payload.data(), r.payload.size());
        uint8_t err_b;
        if (!rd.read_u8(err_b)) { err = "rpcdb: malformed Delete response"; return false; }
        if (err_b != DB_ERR_UNSPECIFIED) { err = db_err_str(err_b); return false; }
        return true;
    }

    bool write_batch(const Batch& b, std::string& err) override
    {
        lux::zap::Writer body;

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

        auto r = client_.call(DBMsgType::WriteBatch, body);
        if (r.is_error) { err = r.err_str; return false; }
        lux::zap::Reader rd(r.payload.data(), r.payload.size());
        uint8_t err_b;
        if (!rd.read_u8(err_b)) { err = "rpcdb: malformed WriteBatch response"; return false; }
        if (err_b != DB_ERR_UNSPECIFIED) { err = db_err_str(err_b); return false; }
        return true;
    }

    bool close(std::string& err) override
    {
        if (closed_.exchange(true)) return true;
        lux::zap::Writer body;
        auto r = client_.call(DBMsgType::Close, body);
        client_.close();
        if (r.is_error) { err = r.err_str; return false; }
        lux::zap::Reader rd(r.payload.data(), r.payload.size());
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
        lux::zap::Writer iter_body;
        iter_body.write_bytes(nullptr, 0);              // start = nil
        iter_body.write_bytes(prefix.data(), prefix.size());
        auto iter_resp = client_.call(DBMsgType::IteratorNew, iter_body);
        if (iter_resp.is_error) { err = iter_resp.err_str; return out; }
        lux::zap::Reader irds(iter_resp.payload.data(), iter_resp.payload.size());
        uint64_t iter_id;
        if (!irds.read_u64(iter_id)) { err = "rpcdb: malformed IteratorNew"; return out; }

        // Loop IteratorNext until empty.
        for (;;) {
            lux::zap::Writer next_body;
            next_body.write_u64(iter_id);
            auto nr = client_.call(DBMsgType::IteratorNext, next_body);
            if (nr.is_error) { err = nr.err_str; break; }
            lux::zap::Reader nrd(nr.payload.data(), nr.payload.size());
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
        lux::zap::Writer rel_body;
        rel_body.write_u64(iter_id);
        auto rr = client_.call(DBMsgType::IteratorRelease, rel_body);
        if (rr.is_error && err.empty()) err = rr.err_str;

        return out;
    }

private:
    std::string addr_;
    lux::zap::ZapClient client_;
    std::atomic<bool> closed_{false};
};

}  // namespace cevm
