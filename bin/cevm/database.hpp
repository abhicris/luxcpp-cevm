// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// database.hpp: cevm's transport-agnostic kv-store interface.
//
//   cevm::Database  — Has/Get/Put/Delete/Batch/snapshot_with_prefix
//
// Concrete backends:
//   * LocalDatabase    — embedded file-backed map (cevm-genesis-parity,
//                        unit tests, standalone dev runs).
//   * RpcdbZapClient   — outbound rpcdb client over the ZAP transport,
//                        dials luxd's ZAP rpcdb server. Production path
//                        when running as a VM plugin. Lives in
//                        rpcdb_zap_client.hpp.
//
// The interface intentionally names the WHAT (a kv store) not the HOW
// (ZAP transport). A future RpcdbQuicClient slots in beside the ZAP
// variant without the interface caring. Wire shape for rpcdb is shared
// with ~/work/lux/node/proto/zap/rpcdb (Has/Get/Put/Delete/WriteBatch).

#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace cevm
{

using Key = std::vector<uint8_t>;
using Value = std::vector<uint8_t>;

class Batch
{
public:
    void put(const uint8_t* k, size_t kn, const uint8_t* v, size_t vn)
    {
        ops_.push_back({Op::Put, Key(k, k + kn), Value(v, v + vn)});
    }

    void put(const Key& k, const Value& v) { put(k.data(), k.size(), v.data(), v.size()); }

    void del(const uint8_t* k, size_t kn)
    {
        ops_.push_back({Op::Delete, Key(k, k + kn), Value{}});
    }

    void del(const Key& k) { del(k.data(), k.size()); }

    enum class Op : uint8_t { Put, Delete };
    struct Entry { Op op; Key key; Value value; };
    const std::vector<Entry>& entries() const { return ops_; }
    void clear() { ops_.clear(); }
    size_t size() const { return ops_.size(); }

private:
    std::vector<Entry> ops_;
};

// Database: transport-agnostic Has/Get/Put/Delete/Batch kv interface.
// Concrete implementations: LocalDatabase below (embedded, file-backed)
// and RpcdbZapClient in rpcdb_zap_client.hpp (outbound rpcdb over ZAP).
class Database
{
public:
    virtual ~Database() = default;

    // Returns true on success, false on not-found. err out param non-empty
    // on hard error (closed, IO failure).
    virtual bool has(const uint8_t* k, size_t kn, std::string& err) = 0;
    bool has(const Key& k, std::string& err) { return has(k.data(), k.size(), err); }

    // Returns true on success and fills value; false on not-found. err non-
    // empty on hard error.
    virtual bool get(const uint8_t* k, size_t kn, Value& out, std::string& err) = 0;
    bool get(const Key& k, Value& out, std::string& err) { return get(k.data(), k.size(), out, err); }

    virtual bool put(const uint8_t* k, size_t kn, const uint8_t* v, size_t vn,
                     std::string& err) = 0;
    bool put(const Key& k, const Value& v, std::string& err)
    {
        return put(k.data(), k.size(), v.data(), v.size(), err);
    }

    virtual bool del(const uint8_t* k, size_t kn, std::string& err) = 0;
    bool del(const Key& k, std::string& err) { return del(k.data(), k.size(), err); }

    virtual bool write_batch(const Batch& b, std::string& err) = 0;

    // Pull all (key, value) pairs whose key starts with `prefix`. Used by
    // load_persisted to enumerate persisted blocks/state under fixed
    // prefix bytes. LocalDatabase walks its in-memory map under the lock;
    // RpcdbZapClient issues one IteratorNew + IteratorNext loop +
    // IteratorRelease.
    virtual std::vector<std::pair<Key, Value>> snapshot_with_prefix(
        const Key& prefix, std::string& err) = 0;

    virtual bool close(std::string& err) = 0;
};

// LocalDatabase: file-backed kv store. A single binary file at
// <data_dir>/cevm-zapdb.bin holds the entire kv map. On open, the file
// is loaded into memory_; mutations buffer in memory and commit on
// write_batch (atomic rename). For cevm-genesis-parity and unit tests;
// production cevm dials a RpcdbZapClient at db_server_addr.
//
// On-disk format (unchanged from prior versions for binary compat):
//   magic: "ZDB\0\0\0\0\1" (8 bytes)
//   u32 nkeys
//   for each: u32 keylen, key, u32 vallen, val
class LocalDatabase final : public Database
{
public:
    explicit LocalDatabase(std::string path) : path_(std::move(path))
    {
        load_from_disk();
    }

    bool has(const uint8_t* k, size_t kn, std::string& err) override
    {
        (void)err;
        std::lock_guard<std::mutex> lk(mu_);
        return store_.find(Key(k, k + kn)) != store_.end();
    }

    bool get(const uint8_t* k, size_t kn, Value& out, std::string& err) override
    {
        (void)err;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = store_.find(Key(k, k + kn));
        if (it == store_.end()) return false;
        out = it->second;
        return true;
    }

    bool put(const uint8_t* k, size_t kn, const uint8_t* v, size_t vn,
             std::string& err) override
    {
        Batch b;
        b.put(k, kn, v, vn);
        return write_batch(b, err);
    }

    bool del(const uint8_t* k, size_t kn, std::string& err) override
    {
        Batch b;
        b.del(k, kn);
        return write_batch(b, err);
    }

    bool write_batch(const Batch& b, std::string& err) override
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : b.entries()) {
            if (e.op == Batch::Op::Put) {
                store_[e.key] = e.value;
            } else {
                store_.erase(e.key);
            }
        }
        return persist_to_disk(err);
    }

    bool close(std::string& err) override
    {
        std::lock_guard<std::mutex> lk(mu_);
        return persist_to_disk(err);
    }

    // Diagnostic: number of keys currently in the store.
    size_t size_locked() const { return store_.size(); }

    std::vector<std::pair<Key, Value>> snapshot_with_prefix(
        const Key& prefix, std::string& err) override
    {
        (void)err;
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::pair<Key, Value>> out;
        for (const auto& [k, v] : store_) {
            if (k.size() < prefix.size()) continue;
            if (std::memcmp(k.data(), prefix.data(), prefix.size()) != 0) continue;
            out.emplace_back(k, v);
        }
        return out;
    }

private:
    static constexpr const char* MAGIC = "ZDB\0\0\0\0\1";
    static constexpr size_t MAGIC_LEN = 8;

    void load_from_disk()
    {
        std::ifstream f(path_, std::ios::binary);
        if (!f) return;
        char magic[MAGIC_LEN];
        f.read(magic, MAGIC_LEN);
        if (f.gcount() != static_cast<std::streamsize>(MAGIC_LEN)) return;
        if (std::memcmp(magic, MAGIC, MAGIC_LEN) != 0) {
            std::fprintf(stderr,
                         "[cevm] db: magic mismatch in %s; ignoring file\n",
                         path_.c_str());
            return;
        }
        auto read_u32 = [&]() -> uint32_t {
            uint8_t b[4];
            f.read(reinterpret_cast<char*>(b), 4);
            if (f.gcount() != 4) return 0;
            return static_cast<uint32_t>(b[0]) << 24 |
                   static_cast<uint32_t>(b[1]) << 16 |
                   static_cast<uint32_t>(b[2]) << 8 | b[3];
        };
        uint32_t nkeys = read_u32();
        for (uint32_t i = 0; i < nkeys; ++i) {
            uint32_t kn = read_u32();
            Key k(kn);
            if (kn) f.read(reinterpret_cast<char*>(k.data()), kn);
            uint32_t vn = read_u32();
            Value v(vn);
            if (vn) f.read(reinterpret_cast<char*>(v.data()), vn);
            store_.emplace(std::move(k), std::move(v));
        }
        std::fprintf(stderr, "[cevm] db: loaded %u keys from %s\n",
                     nkeys, path_.c_str());
    }

    bool persist_to_disk(std::string& err)
    {
        const std::string tmp = path_ + ".tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { err = "db: cannot open " + tmp; return false; }
        f.write(MAGIC, MAGIC_LEN);
        auto write_u32 = [&](uint32_t v) {
            uint8_t b[4] = {
                static_cast<uint8_t>(v >> 24), static_cast<uint8_t>(v >> 16),
                static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v)
            };
            f.write(reinterpret_cast<const char*>(b), 4);
        };
        write_u32(static_cast<uint32_t>(store_.size()));
        for (const auto& [k, v] : store_) {
            write_u32(static_cast<uint32_t>(k.size()));
            if (!k.empty()) f.write(reinterpret_cast<const char*>(k.data()),
                                    static_cast<std::streamsize>(k.size()));
            write_u32(static_cast<uint32_t>(v.size()));
            if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()),
                                    static_cast<std::streamsize>(v.size()));
        }
        f.flush();
        f.close();
        if (::rename(tmp.c_str(), path_.c_str()) != 0) {
            err = "db: rename failed";
            return false;
        }
        return true;
    }

    std::mutex mu_;
    std::map<Key, Value> store_;
    std::string path_;
};

}  // namespace cevm
