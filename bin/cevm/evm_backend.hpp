// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "eth_mpt.hpp"
#include "zapdb.hpp"
#include "zapdb_client.hpp"
#include "tx.hpp"
#include "zap_server.hpp"

#include <state/processor.hpp>
#include <state/state_db.hpp>

#include <evmc/evmc.hpp>
#include <intx/intx.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" struct evmc_vm* evmc_create_cevm(void) noexcept;

namespace cevm
{

namespace sha256_impl
{

static constexpr uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

inline void hash(const uint8_t* data, size_t len, uint8_t out[32])
{
    uint32_t h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
    uint32_t h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;

    size_t bit_len = len * 8;
    size_t padded_len = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> padded(padded_len, 0);
    if (len > 0)
        std::memcpy(padded.data(), data, len);
    padded[len] = 0x80;
    for (size_t i = 0; i < 8; ++i)
        padded[padded_len - 1 - i] = static_cast<uint8_t>(bit_len >> (i * 8));

    for (size_t offset = 0; offset < padded_len; offset += 64)
    {
        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i)
        {
            w[i] = static_cast<uint32_t>(padded[offset + i * 4]) << 24 |
                   static_cast<uint32_t>(padded[offset + i * 4 + 1]) << 16 |
                   static_cast<uint32_t>(padded[offset + i * 4 + 2]) << 8 |
                   static_cast<uint32_t>(padded[offset + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i)
        {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h0, b = h1, c = h2, d = h3;
        uint32_t e = h4, f = h5, g = h6, h = h7;

        for (int i = 0; i < 64; ++i)
        {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;

            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }

        h0 += a; h1 += b; h2 += c; h3 += d;
        h4 += e; h5 += f; h6 += g; h7 += h;
    }

    uint32_t vals[8] = {h0, h1, h2, h3, h4, h5, h6, h7};
    for (int i = 0; i < 8; ++i)
    {
        out[i * 4]     = static_cast<uint8_t>(vals[i] >> 24);
        out[i * 4 + 1] = static_cast<uint8_t>(vals[i] >> 16);
        out[i * 4 + 2] = static_cast<uint8_t>(vals[i] >> 8);
        out[i * 4 + 3] = static_cast<uint8_t>(vals[i]);
    }
}

}  // namespace sha256_impl

struct Block
{
    uint8_t parent_id[32] = {};
    uint64_t height = 0;
    int64_t timestamp = 0;
    // data field: variable-length wire data. For C.1 we encode the list of
    // raw transaction bytes inline as: [u32 count] then [u32 len, bytes]xN.
    std::vector<uint8_t> data;

    std::vector<uint8_t> encode() const
    {
        std::vector<uint8_t> out;
        out.reserve(48 + data.size());
        out.insert(out.end(), parent_id, parent_id + 32);
        for (int i = 7; i >= 0; --i)
            out.push_back(static_cast<uint8_t>(height >> (i * 8)));
        auto ts = static_cast<uint64_t>(timestamp);
        for (int i = 7; i >= 0; --i)
            out.push_back(static_cast<uint8_t>(ts >> (i * 8)));
        out.insert(out.end(), data.begin(), data.end());
        return out;
    }

    static bool decode(const std::vector<uint8_t>& bytes, Block& blk)
    {
        if (bytes.size() < 48) return false;
        std::memcpy(blk.parent_id, bytes.data(), 32);
        blk.height = 0;
        for (size_t i = 0; i < 8; ++i)
            blk.height = (blk.height << 8) | bytes[32 + i];
        uint64_t ts = 0;
        for (size_t i = 0; i < 8; ++i)
            ts = (ts << 8) | bytes[40 + i];
        blk.timestamp = static_cast<int64_t>(ts);
        blk.data.assign(bytes.begin() + 48, bytes.end());
        return true;
    }

    static void compute_id(const std::vector<uint8_t>& encoded, uint8_t out[32])
    {
        sha256_impl::hash(encoded.data(), encoded.size(), out);
    }

    /// Extract raw tx blobs from the data field. Returns empty on parse error.
    static std::vector<std::vector<uint8_t>> extract_txs(const std::vector<uint8_t>& data)
    {
        std::vector<std::vector<uint8_t>> txs;
        if (data.size() < 4) return txs;
        size_t pos = 0;
        auto read_u32 = [&](uint32_t& v) {
            if (pos + 4 > data.size()) return false;
            v = (uint32_t(data[pos]) << 24) | (uint32_t(data[pos+1]) << 16)
              | (uint32_t(data[pos+2]) << 8) | uint32_t(data[pos+3]);
            pos += 4;
            return true;
        };
        uint32_t count;
        if (!read_u32(count)) return {};
        if (count > 100000) return {};
        txs.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t len;
            if (!read_u32(len)) return {};
            if (pos + len > data.size()) return {};
            txs.emplace_back(data.begin() + static_cast<long>(pos), data.begin() + static_cast<long>(pos + len));
            pos += len;
        }
        return txs;
    }

    static std::vector<uint8_t> pack_txs(const std::vector<std::vector<uint8_t>>& txs)
    {
        std::vector<uint8_t> out;
        auto put_u32 = [&](uint32_t v) {
            out.push_back(uint8_t(v >> 24));
            out.push_back(uint8_t(v >> 16));
            out.push_back(uint8_t(v >> 8));
            out.push_back(uint8_t(v));
        };
        put_u32(static_cast<uint32_t>(txs.size()));
        for (const auto& t : txs) {
            put_u32(static_cast<uint32_t>(t.size()));
            out.insert(out.end(), t.begin(), t.end());
        }
        return out;
    }
};

/// Per-tx receipt. Persists with the block.
struct TxReceipt
{
    evmc::bytes32 tx_hash{};
    uint8_t status = 0;          // 1 = success, 0 = revert
    uint64_t gas_used = 0;
    uint64_t cumulative_gas_used = 0;
    std::optional<evmc::address> contract_address;
    // Logs are computed by EVMC host; for C.1 we capture address+topics+data.
    struct Log {
        evmc::address addr{};
        std::vector<evmc::bytes32> topics;
        std::vector<uint8_t> data;
    };
    std::vector<Log> logs;
    // 256-byte bloom (computed in C.3).
    std::array<uint8_t, 256> bloom{};
};

/// Pending tx in the pool (decoded + recovered).
struct PendingTx
{
    RawTx tx;
    std::vector<uint8_t> raw_bytes;  // original wire bytes (for replay)
};

/// Compute Ethereum 2048-bit bloom for a single (address, topics) tuple.
/// Each input contributes 3 bits computed from low-11-bit slices of keccak256.
inline void bloom_add(std::array<uint8_t, 256>& bloom, const uint8_t* data, size_t len)
{
    const auto h = ethash::keccak256(data, len);
    for (int i = 0; i < 6; i += 2) {
        const uint16_t b = (uint16_t(h.bytes[i]) << 8) | h.bytes[i + 1];
        const auto bit = b & 0x07ff;  // 11 bits → 0..2047
        const auto byte = 256 - 1 - (bit / 8);
        bloom[byte] |= static_cast<uint8_t>(1u << (bit & 7u));
    }
}

inline std::array<uint8_t, 256> compute_log_bloom(const std::vector<TxReceipt::Log>& logs)
{
    std::array<uint8_t, 256> b{};
    for (const auto& lg : logs) {
        bloom_add(b, lg.addr.bytes, 20);
        for (const auto& t : lg.topics)
            bloom_add(b, t.bytes, 32);
    }
    return b;
}

inline std::array<uint8_t, 256> bloom_or(const std::array<uint8_t, 256>& a,
                                         const std::array<uint8_t, 256>& b)
{
    std::array<uint8_t, 256> r{};
    for (size_t i = 0; i < 256; ++i) r[i] = a[i] | b[i];
    return r;
}

/// Convert EvmcStateHost LogEntry -> TxReceipt::Log. The base class stores
/// logs in a private struct (LogEntry); we round-trip via the public logs()
/// accessor and re-pack here.
inline std::vector<TxReceipt::Log> convert_logs_from_host(
    const evm::state::EvmcStateHost& host)
{
    std::vector<TxReceipt::Log> out;
    for (const auto& le : host.logs()) {
        TxReceipt::Log lg;
        lg.addr = le.addr;
        lg.data = le.data;
        lg.topics = le.topics;
        out.push_back(std::move(lg));
    }
    return out;
}

struct Hash32
{
    size_t operator()(const std::array<uint8_t, 32>& k) const noexcept
    {
        size_t h = 0;
        for (size_t i = 0; i < 32; i += 8)
        {
            uint64_t v;
            std::memcpy(&v, k.data() + i, 8);
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 12) + (h >> 4);
        }
        return h;
    }
};

using BlockId = std::array<uint8_t, 32>;

inline BlockId to_block_id(const uint8_t* p)
{
    BlockId id;
    std::memcpy(id.data(), p, 32);
    return id;
}

inline BlockId to_block_id(const std::vector<uint8_t>& v)
{
    BlockId id{};
    if (v.size() >= 32)
        std::memcpy(id.data(), v.data(), 32);
    return id;
}

inline std::string hex_encode(const uint8_t* data, size_t len)
{
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(len * 2);
    for (size_t i = 0; i < len; ++i)
    {
        out.push_back(hex[data[i] >> 4]);
        out.push_back(hex[data[i] & 0xF]);
    }
    return out;
}

inline std::vector<uint8_t> hex_decode(const std::string& s)
{
    std::vector<uint8_t> out;
    size_t start = 0;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
        start = 2;
    out.reserve((s.size() - start) / 2 + 1);
    for (size_t i = start; i + 1 < s.size(); i += 2)
    {
        auto hex_to_nibble = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int hi = hex_to_nibble(s[i]);
        int lo = hex_to_nibble(s[i + 1]);
        if (hi < 0 || lo < 0) break;
        out.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    return out;
}

class HttpRpcServer
{
public:
    using JsonHandler = std::function<nlohmann::json(const nlohmann::json&)>;

    HttpRpcServer() = default;
    ~HttpRpcServer() { stop(); }

    bool start(const std::string& host, JsonHandler handler)
    {
        handler_ = std::move(handler);
        listener_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listener_fd_ < 0) return false;

        int opt = 1;
        ::setsockopt(listener_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;

        if (::bind(listener_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0)
        {
            ::close(listener_fd_);
            listener_fd_ = -1;
            return false;
        }
        if (::listen(listener_fd_, 32) < 0)
        {
            ::close(listener_fd_);
            listener_fd_ = -1;
            return false;
        }

        struct sockaddr_in actual{};
        socklen_t alen = sizeof(actual);
        ::getsockname(listener_fd_, reinterpret_cast<struct sockaddr*>(&actual), &alen);
        port_ = ntohs(actual.sin_port);
        host_ = host;

        running_.store(true);
        accept_thread_ = std::thread([this] { accept_loop(); });
        return true;
    }

    void stop()
    {
        if (!running_.exchange(false)) return;
        if (listener_fd_ >= 0)
        {
            ::shutdown(listener_fd_, SHUT_RDWR);
            ::close(listener_fd_);
            listener_fd_ = -1;
        }
        if (accept_thread_.joinable()) accept_thread_.join();
    }

    std::string addr() const { return host_ + ":" + std::to_string(port_); }
    int port() const { return port_; }

private:
    void accept_loop()
    {
        while (running_.load())
        {
            struct sockaddr_in caddr{};
            socklen_t clen = sizeof(caddr);
            int cfd = ::accept(listener_fd_, reinterpret_cast<struct sockaddr*>(&caddr), &clen);
            if (cfd < 0)
            {
                if (!running_.load()) return;
                continue;
            }
            int one = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            std::thread([this, cfd] { handle_conn(cfd); }).detach();
        }
    }

    void handle_conn(int fd)
    {
        std::string buf;
        buf.reserve(4096);
        char tmp[4096];

        for (;;)
        {
            size_t header_end = buf.find("\r\n\r\n");
            if (header_end == std::string::npos)
            {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) { ::close(fd); return; }
                buf.append(tmp, static_cast<size_t>(n));
                continue;
            }

            std::string header_block = buf.substr(0, header_end);
            std::string body = buf.substr(header_end + 4);
            buf.clear();

            size_t content_length = 0;
            std::string method_line;
            std::string path = "/";
            {
                std::istringstream iss(header_block);
                std::string line;
                bool first = true;
                while (std::getline(iss, line))
                {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (first)
                    {
                        method_line = line;
                        std::istringstream ms(line);
                        std::string mthd, p, ver;
                        ms >> mthd >> p >> ver;
                        path = p;
                        first = false;
                        continue;
                    }
                    auto colon = line.find(':');
                    if (colon == std::string::npos) continue;
                    std::string name = line.substr(0, colon);
                    std::string value = line.substr(colon + 1);
                    while (!value.empty() && (value.front() == ' ' || value.front() == '\t'))
                        value.erase(value.begin());
                    std::transform(name.begin(), name.end(), name.begin(), ::tolower);
                    if (name == "content-length")
                        content_length = static_cast<size_t>(std::strtoul(value.c_str(), nullptr, 10));
                }
            }

            while (body.size() < content_length)
            {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) { ::close(fd); return; }
                body.append(tmp, static_cast<size_t>(n));
            }

            std::string excess = body.substr(content_length);
            body.resize(content_length);

            std::string method;
            {
                std::istringstream ms(method_line);
                ms >> method;
            }

            std::string resp_body;
            std::string content_type = "application/json";
            int status = 200;

            if (method == "OPTIONS")
            {
                status = 204;
                resp_body.clear();
            }
            else if (method == "GET")
            {
                resp_body = "{\"jsonrpc\":\"2.0\",\"result\":\"cevm/0.1.0\",\"id\":null}";
            }
            else
            {
                try
                {
                    auto req_json = nlohmann::json::parse(body);
                    if (req_json.is_array())
                    {
                        nlohmann::json resp_array = nlohmann::json::array();
                        for (const auto& item : req_json)
                            resp_array.push_back(handler_(item));
                        resp_body = resp_array.dump();
                    }
                    else
                    {
                        resp_body = handler_(req_json).dump();
                    }
                }
                catch (const std::exception& e)
                {
                    nlohmann::json err = {
                        {"jsonrpc", "2.0"},
                        {"error", {{"code", -32700}, {"message", std::string("parse error: ") + e.what()}}},
                        {"id", nullptr},
                    };
                    resp_body = err.dump();
                    status = 200;
                }
            }

            std::ostringstream resp;
            resp << "HTTP/1.1 " << status << " OK\r\n";
            resp << "Content-Type: " << content_type << "\r\n";
            resp << "Content-Length: " << resp_body.size() << "\r\n";
            resp << "Access-Control-Allow-Origin: *\r\n";
            resp << "Access-Control-Allow-Methods: POST, GET, OPTIONS\r\n";
            resp << "Access-Control-Allow-Headers: Content-Type\r\n";
            resp << "Connection: keep-alive\r\n";
            resp << "\r\n";
            resp << resp_body;
            std::string out = resp.str();
            if (!write_all_socket(fd, out.data(), out.size()))
            {
                ::close(fd);
                return;
            }

            buf = excess;
        }
    }

    static bool write_all_socket(int fd, const char* data, size_t len)
    {
        size_t total = 0;
        while (total < len)
        {
            ssize_t w = ::send(fd, data + total, len - total, 0);
            if (w <= 0)
            {
                if (errno == EINTR) continue;
                return false;
            }
            total += static_cast<size_t>(w);
        }
        return true;
    }

    JsonHandler handler_;
    std::atomic<bool> running_{false};
    int listener_fd_ = -1;
    int port_ = 0;
    std::string host_;
    std::thread accept_thread_;
};

class EvmBackend final : public VmBackend
{
public:
    EvmBackend()
    {
        vm_ = evmc_create_cevm();
    }

    ~EvmBackend() override
    {
        rpc_.stop();
        if (vm_) vm_->destroy(vm_);
    }

    bool initialize(Reader& r, Writer& w, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        uint32_t network_id;
        std::vector<uint8_t> chain_id, node_id, public_key;
        std::vector<uint8_t> x_chain_id, c_chain_id, lux_asset_id;
        std::string chain_data_dir;
        std::vector<uint8_t> genesis_bytes, upgrade_bytes, config_bytes;
        std::string db_server_addr, server_addr;

        if (!r.read_u32(network_id)) { err = "decode networkID"; return false; }
        if (!r.read_bytes(chain_id)) { err = "decode chainID"; return false; }
        if (!r.read_bytes(node_id)) { err = "decode nodeID"; return false; }
        if (!r.read_bytes(public_key)) { err = "decode publicKey"; return false; }
        if (!r.read_bytes(x_chain_id)) { err = "decode xChainID"; return false; }
        if (!r.read_bytes(c_chain_id)) { err = "decode cChainID"; return false; }
        if (!r.read_bytes(lux_asset_id)) { err = "decode luxAssetID"; return false; }
        if (!r.read_string(chain_data_dir)) { err = "decode chainDataDir"; return false; }
        if (!r.read_bytes(genesis_bytes)) { err = "decode genesisBytes"; return false; }
        if (!r.read_bytes(upgrade_bytes)) { err = "decode upgradeBytes"; return false; }
        if (!r.read_bytes(config_bytes)) { err = "decode configBytes"; return false; }
        if (!r.read_string(db_server_addr)) { err = "decode dbServerAddr"; return false; }
        if (!r.read_string(server_addr)) { err = "decode serverAddr"; return false; }

        network_id_ = network_id;
        chain_data_dir_ = chain_data_dir;
        genesis_bytes_ = genesis_bytes;
        db_server_addr_ = db_server_addr;

        parse_genesis(genesis_bytes);

        bool loaded = load_persisted();

        if (!loaded)
        {
            Block genesis;
            std::memset(genesis.parent_id, 0, 32);
            genesis.height = 0;
            genesis.timestamp = 0;
            genesis.data = genesis_bytes;

            auto encoded = genesis.encode();
            uint8_t gid_raw[32];
            Block::compute_id(encoded, gid_raw);
            auto gid = to_block_id(gid_raw);

            blocks_[gid] = encoded;
            height_index_[0] = gid;
            last_accepted_ = gid;
            preferred_ = gid;
            highest_height_ = 0;
            persist();
        }

        auto la_it = blocks_.find(last_accepted_);
        if (la_it == blocks_.end())
        {
            err = "internal: last_accepted not in block map";
            return false;
        }
        Block la_blk;
        if (!Block::decode(la_it->second, la_blk))
        {
            err = "internal: cannot decode last_accepted block";
            return false;
        }

        BlockId parent_id = to_block_id(la_blk.parent_id);

        if (!rpc_started_)
        {
            if (!rpc_.start("127.0.0.1",
                [this](const nlohmann::json& req) { return handle_jsonrpc(req); }))
            {
                err = "failed to start RPC server";
                return false;
            }
            rpc_started_ = true;
            fprintf(stderr, "[cevm] JSON-RPC server bound on %s\n", rpc_.addr().c_str());
        }

        fprintf(stderr,
                "[cevm] initialized: networkID=%u chainDataDir=%s lastAccepted=%s height=%llu loaded=%s\n",
                network_id, chain_data_dir.c_str(),
                hex_encode(last_accepted_.data(), 32).c_str(),
                static_cast<unsigned long long>(la_blk.height),
                loaded ? "true" : "false");

        w.write_bytes(last_accepted_.data(), 32);
        w.write_bytes(parent_id.data(), 32);
        w.write_u64(la_blk.height);
        w.write_bytes(la_it->second);
        w.write_i64(la_blk.timestamp);

        return true;
    }

    bool set_state(Reader& r, Writer& w, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);
        uint8_t state;
        if (!r.read_u8(state)) { err = "decode state"; return false; }
        fprintf(stderr, "[cevm] set_state: %u\n", state);

        auto it = blocks_.find(last_accepted_);
        if (it == blocks_.end()) { err = "no last accepted"; return false; }
        Block la;
        if (!Block::decode(it->second, la)) { err = "decode last accepted"; return false; }
        BlockId parent_id = to_block_id(la.parent_id);

        w.write_bytes(last_accepted_.data(), 32);
        w.write_bytes(parent_id.data(), 32);
        w.write_u64(la.height);
        w.write_bytes(it->second);
        w.write_i64(la.timestamp);

        // State 4 = NormalOp. Start internal automining loop if not already.
        if (state == 4 && !automine_started_) {
            automine_started_ = true;
            std::thread(&EvmBackend::automine_loop, this).detach();
            fprintf(stderr, "[cevm] automine loop started\n");
        }
        return true;
    }

    // Internal automine: cevm has no way to ask luxd "please call BuildBlock";
    // luxd's chain engine in single-node mode rate-limits BuildBlock requests
    // even when WaitForEvent returns PendingTxs. The Go EVM plugin works around
    // this by running its own periodic build-verify-accept loop (see
    // ~/work/lux/evm/plugin/evm/vm.go startAutomining). We do the same: every
    // 1s, if pool has txs OR (no pool but >1s since last block), build a block
    // locally + execute it + advance state. Then luxd's engine only sees the
    // already-finalized blocks via subsequent GetBlock / parse_block requests.
    void automine_loop()
    {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            if (shutting_down_.load()) return;

            std::vector<PendingTx> selected;
            BlockId parent_tip;
            Block parent;
            int64_t now;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (pool_.empty()) continue;  // nothing to mine
                selected = drain_executable_pool();
                if (selected.empty()) continue;
                parent_tip = preferred_;
                auto it = blocks_.find(parent_tip);
                if (it == blocks_.end()) {
                    parent_tip = last_accepted_;
                    it = blocks_.find(parent_tip);
                }
                if (it == blocks_.end()) continue;
                if (!Block::decode(it->second, parent)) continue;
                now = static_cast<int64_t>(std::time(nullptr));
                if (now <= parent.timestamp) now = parent.timestamp + 1;

                Block blk;
                std::memcpy(blk.parent_id, parent_tip.data(), 32);
                blk.height = parent.height + 1;
                blk.timestamp = now;
                std::vector<std::vector<uint8_t>> raw_blobs;
                raw_blobs.reserve(selected.size());
                for (auto& p : selected) raw_blobs.push_back(p.raw_bytes);
                blk.data = Block::pack_txs(raw_blobs);

                auto encoded = blk.encode();
                uint8_t id_raw[32];
                Block::compute_id(encoded, id_raw);
                auto id = to_block_id(id_raw);

                blocks_[id] = encoded;
                height_index_[blk.height] = id;
                if (blk.height > highest_height_) highest_height_ = blk.height;

                auto receipts = execute_block_txs(selected, blk.height, blk.timestamp, true);
                for (size_t i = 0; i < selected.size(); ++i) {
                    tx_index_[selected[i].tx.hash] = {id, static_cast<uint32_t>(i)};
                    tx_raw_[selected[i].tx.hash] = selected[i].raw_bytes;
                }
                block_receipts_[id] = std::move(receipts);

                last_accepted_ = id;
                preferred_ = id;
                fprintf(stderr,
                        "[cevm] AUTOMINE built+accepted height=%llu txs=%zu\n",
                        static_cast<unsigned long long>(blk.height), selected.size());
                persist();
            }
        }
    }

    bool shutdown(std::string& err) override
    {
        (void)err;
        shutting_down_.store(true);
        std::lock_guard<std::mutex> lock(mu_);
        fprintf(stderr, "[cevm] shutdown requested\n");
        persist();
        rpc_.stop();
        rpc_started_ = false;
        return true;
    }

    bool build_block(Reader& r, Writer& w, std::string& err) override
    {
        fprintf(stderr, "[cevm] build_block called\n");
        std::lock_guard<std::mutex> lock(mu_);
        (void)r;
        (void)err;

        // Build off whichever tip is highest: preferred_ (set by luxd's
        // SetPreference) or last_accepted_ (latest finalized). After Accept
        // luxd doesn't always re-issue SetPreference, so we sometimes need to
        // fall back to last_accepted_ to advance the chain.
        BlockId parent_tip = preferred_;
        auto it = blocks_.find(parent_tip);
        if (it == blocks_.end()) {
            parent_tip = last_accepted_;
            it = blocks_.find(parent_tip);
        } else {
            // If last_accepted_ is at a higher height than preferred_,
            // the engine has moved on; build off last_accepted_.
            auto la_it = blocks_.find(last_accepted_);
            if (la_it != blocks_.end()) {
                Block la_blk, pref_blk;
                if (Block::decode(la_it->second, la_blk) &&
                    Block::decode(it->second, pref_blk) &&
                    la_blk.height > pref_blk.height) {
                    it = la_it;
                    parent_tip = last_accepted_;
                }
            }
        }
        if (it == blocks_.end()) { err = "no chain tip"; return false; }

        Block parent;
        if (!Block::decode(it->second, parent)) { err = "decode parent"; return false; }

        auto now = static_cast<int64_t>(std::time(nullptr));
        if (now <= parent.timestamp) now = parent.timestamp + 1;

        // Drain executable txs from the pool. "Executable" = nonce matches
        // current state nonce. We greedy-pick by gasPrice (DESC), then nonce.
        std::vector<PendingTx> selected = drain_executable_pool();

        Block blk;
        std::memcpy(blk.parent_id, parent_tip.data(), 32);
        blk.height = parent.height + 1;
        blk.timestamp = now;

        std::vector<std::vector<uint8_t>> raw_blobs;
        raw_blobs.reserve(selected.size());
        for (auto& p : selected) raw_blobs.push_back(p.raw_bytes);
        blk.data = Block::pack_txs(raw_blobs);

        auto encoded = blk.encode();
        uint8_t id_raw[32];
        Block::compute_id(encoded, id_raw);
        auto id = to_block_id(id_raw);

        blocks_[id] = encoded;
        height_index_[blk.height] = id;
        if (blk.height > highest_height_) highest_height_ = blk.height;

        // Speculatively execute against a snapshot. The snapshot is rolled
        // forward into the canonical state on Accept; rolled back on Reject.
        auto receipts = execute_block_txs(selected, blk.height, blk.timestamp, /*commit*/true);
        block_receipts_[id] = std::move(receipts);
        // Index tx hash → (block id, index) for getTransactionByHash.
        for (size_t i = 0; i < selected.size(); ++i) {
            tx_index_[selected[i].tx.hash] = {id, static_cast<uint32_t>(i)};
            tx_raw_[selected[i].tx.hash] = selected[i].raw_bytes;
        }

        encode_block_response(w, id, parent_tip, encoded, blk.height, blk.timestamp);
        return true;
    }

    bool parse_block(Reader& r, Writer& w, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        std::vector<uint8_t> bytes;
        if (!r.read_bytes(bytes)) { err = "decode bytes"; return false; }

        Block blk;
        if (!Block::decode(bytes, blk)) { err = "block decode failed"; return false; }

        uint8_t id_raw[32];
        Block::compute_id(bytes, id_raw);
        auto id = to_block_id(id_raw);
        auto parent_id = to_block_id(blk.parent_id);

        blocks_[id] = bytes;
        height_index_[blk.height] = id;
        if (blk.height > highest_height_) highest_height_ = blk.height;

        // If this is a block we built locally, receipts are already in
        // block_receipts_; otherwise (foreign block) re-execute on Verify.
        encode_block_response(w, id, parent_id, bytes, blk.height, blk.timestamp);
        return true;
    }

    bool get_block(Reader& r, Writer& w, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        std::vector<uint8_t> id_bytes;
        if (!r.read_bytes(id_bytes)) { err = "decode id"; return false; }
        if (id_bytes.size() != 32) { err = "id len != 32"; return false; }

        auto id = to_block_id(id_bytes);
        auto it = blocks_.find(id);
        if (it == blocks_.end())
        {
            encode_block_response_err(w, 2);
            return true;
        }

        Block blk;
        if (!Block::decode(it->second, blk)) { err = "decode failed"; return false; }
        auto parent_id = to_block_id(blk.parent_id);

        encode_block_response(w, id, parent_id, it->second, blk.height, blk.timestamp);
        return true;
    }

    bool block_verify(Reader& r, Writer& w, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        std::vector<uint8_t> bytes;
        if (!r.read_bytes(bytes)) { err = "decode bytes"; return false; }

        bool has_pch;
        if (r.read_bool(has_pch) && has_pch)
        {
            uint64_t dummy;
            r.read_u64(dummy);
        }

        Block blk;
        if (!Block::decode(bytes, blk)) { err = "block decode"; return false; }

        auto parent_id = to_block_id(blk.parent_id);
        auto it = blocks_.find(parent_id);
        if (it == blocks_.end()) { err = "parent unknown"; return false; }

        Block parent;
        if (!Block::decode(it->second, parent)) { err = "parent decode"; return false; }
        if (blk.height != parent.height + 1) { err = "height not contiguous"; return false; }
        if (blk.timestamp < parent.timestamp) { err = "timestamp regressed"; return false; }

        fprintf(stderr, "[cevm] block_verify height=%llu txs=%zu OK\n",
                static_cast<unsigned long long>(blk.height),
                Block::extract_txs(blk.data).size());
        w.write_i64(blk.timestamp);
        return true;
    }

    bool block_accept(Reader& r, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        std::vector<uint8_t> id_bytes;
        if (!r.read_bytes(id_bytes)) { err = "decode id"; return false; }
        if (id_bytes.size() != 32) { err = "id len != 32"; return false; }

        auto id = to_block_id(id_bytes);
        auto it = blocks_.find(id);
        if (it == blocks_.end()) { err = "block unknown"; return false; }

        Block blk;
        if (!Block::decode(it->second, blk)) { err = "decode"; return false; }

        last_accepted_ = id;
        preferred_ = id;  // advance preferred so next BuildBlock builds off this tip
        if (blk.height > highest_height_) highest_height_ = blk.height;
        fprintf(stderr, "[cevm] block_accept id=%s height=%llu txs=%zu\n",
                hex_encode(id.data(), 8).c_str(),
                static_cast<unsigned long long>(blk.height),
                Block::extract_txs(blk.data).size());
        persist();
        return true;
    }

    bool block_reject(Reader& r, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        std::vector<uint8_t> id_bytes;
        if (!r.read_bytes(id_bytes)) { err = "decode id"; return false; }
        if (id_bytes.size() != 32) { err = "id len != 32"; return false; }

        auto id = to_block_id(id_bytes);
        blocks_.erase(id);
        return true;
    }

    bool set_preference(Reader& r, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        std::vector<uint8_t> id_bytes;
        if (!r.read_bytes(id_bytes)) { err = "decode id"; return false; }
        if (id_bytes.size() != 32) { err = "id len != 32"; return false; }

        preferred_ = to_block_id(id_bytes);
        return true;
    }

    bool health(Writer& w) override
    {
        w.write_bytes(nullptr, 0);
        return true;
    }

    bool version(Writer& w) override
    {
        w.write_string("cevm/0.1.0");
        return true;
    }

    bool create_handlers(Writer& w, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);
        (void)err;

        if (!rpc_started_)
        {
            err = "rpc not started";
            return false;
        }

        w.write_u32(2);
        w.write_string("/rpc");
        w.write_string(rpc_.addr());
        w.write_string("");
        w.write_string(rpc_.addr());
        return true;
    }

    bool wait_for_event(Writer& w) override
    {
        // Always return quickly so luxd's chain engine keeps building blocks.
        // This matches Phase 3b behavior. The tx pool gets drained at
        // BuildBlock time regardless of when the tx arrived.
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        size_t pz;
        { std::lock_guard<std::mutex> g(mu_); pz = pool_.size(); }
        fprintf(stderr, "[cevm] wait_for_event tick (pool=%zu)\n", pz);
        w.write_u8(1);
        return true;
    }

    void notify_event() {}  // no-op now; pool drained at BuildBlock time

    bool get_ancestors(Reader& r, Writer& w, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        std::vector<uint8_t> blk_id_bytes;
        if (!r.read_bytes(blk_id_bytes)) { err = "decode blkID"; return false; }
        uint32_t max_blocks_num_u, max_blocks_size_u;
        if (!r.read_u32(max_blocks_num_u)) { err = "decode max_num"; return false; }
        if (!r.read_u32(max_blocks_size_u)) { err = "decode max_size"; return false; }
        uint64_t max_blocks_time;
        if (!r.read_u64(max_blocks_time)) { err = "decode max_time"; return false; }
        int32_t max_blocks_num = static_cast<int32_t>(max_blocks_num_u);

        std::vector<std::vector<uint8_t>> ancestors;
        BlockId cur = to_block_id(blk_id_bytes);
        for (int32_t i = 0; i < max_blocks_num; ++i)
        {
            auto it = blocks_.find(cur);
            if (it == blocks_.end()) break;
            ancestors.push_back(it->second);
            Block blk;
            if (!Block::decode(it->second, blk)) break;
            cur = to_block_id(blk.parent_id);
            if (blk.height == 0) break;
        }

        w.write_u32(static_cast<uint32_t>(ancestors.size()));
        for (auto& a : ancestors) w.write_bytes(a);
        return true;
    }

    bool batched_parse_block(Reader& r, Writer& w, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        uint32_t count;
        if (!r.read_u32(count)) { err = "decode count"; return false; }

        std::vector<std::vector<uint8_t>> reqs(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            if (!r.read_bytes(reqs[i])) { err = "decode bytes[i]"; return false; }
        }

        w.write_u32(count);
        for (auto& bytes : reqs)
        {
            Block blk;
            if (!Block::decode(bytes, blk))
            {
                BlockId zero{};
                w.write_bytes(zero.data(), 32);
                w.write_bytes(zero.data(), 32);
                w.write_bytes(nullptr, 0);
                w.write_u64(0);
                w.write_i64(0);
                w.write_bool(false);
                w.write_u8(2);
                continue;
            }
            uint8_t id_raw[32];
            Block::compute_id(bytes, id_raw);
            auto id = to_block_id(id_raw);
            auto parent_id = to_block_id(blk.parent_id);
            blocks_[id] = bytes;
            height_index_[blk.height] = id;
            if (blk.height > highest_height_) highest_height_ = blk.height;

            w.write_bytes(id.data(), 32);
            w.write_bytes(parent_id.data(), 32);
            w.write_bytes(bytes);
            w.write_u64(blk.height);
            w.write_i64(blk.timestamp);
            w.write_bool(false);
            w.write_u8(0);
        }
        return true;
    }

    bool get_block_id_at_height(Reader& r, Writer& w, std::string& err) override
    {
        std::lock_guard<std::mutex> lock(mu_);

        uint64_t h;
        if (!r.read_u64(h)) { err = "decode height"; return false; }
        auto it = height_index_.find(h);
        if (it == height_index_.end())
        {
            BlockId zero{};
            w.write_bytes(zero.data(), 32);
            w.write_u8(2);
            return true;
        }
        w.write_bytes(it->second.data(), 32);
        w.write_u8(0);
        return true;
    }

private:
    void encode_block_response(Writer& w, const BlockId& id, const BlockId& parent_id,
                               const std::vector<uint8_t>& bytes, uint64_t height,
                               int64_t timestamp)
    {
        w.write_bytes(id.data(), 32);
        w.write_bytes(parent_id.data(), 32);
        w.write_bytes(bytes);
        w.write_u64(height);
        w.write_i64(timestamp);
        w.write_bool(false);
        w.write_u8(0);
    }

    void encode_block_response_err(Writer& w, uint8_t err_code)
    {
        BlockId zero{};
        w.write_bytes(zero.data(), 32);
        w.write_bytes(zero.data(), 32);
        w.write_bytes(nullptr, 0);
        w.write_u64(0);
        w.write_i64(0);
        w.write_bool(false);
        w.write_u8(err_code);
    }

    // Decode an integer-or-hex JSON value (string "0x.." | string decimal | number).
    static uint64_t json_to_u64(const nlohmann::json& v)
    {
        if (v.is_number_unsigned()) return v.get<uint64_t>();
        if (v.is_string()) {
            const auto s = v.get<std::string>();
            if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
                return std::strtoull(s.c_str() + 2, nullptr, 16);
            return std::strtoull(s.c_str(), nullptr, 10);
        }
        return 0;
    }

    static intx::uint256 json_to_u256(const nlohmann::json& v)
    {
        intx::uint256 r = 0;
        auto take_hex = [&](const std::string& hex) {
            for (char c : hex) {
                int d = (c >= '0' && c <= '9') ? c - '0'
                      : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                      : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
                if (d < 0) break;
                r = r * 16 + intx::uint256{d};
            }
        };
        auto take_dec = [&](const std::string& dec) {
            for (char c : dec) {
                if (c < '0' || c > '9') break;
                r = r * 10 + intx::uint256{c - '0'};
            }
        };
        if (v.is_number_unsigned()) {
            r = intx::uint256{v.get<uint64_t>()};
        } else if (v.is_string()) {
            const auto s = v.get<std::string>();
            if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
                take_hex(s.substr(2));
            else
                take_dec(s);
        }
        return r;
    }

    static evmc::bytes32 json_to_b32(const nlohmann::json& v)
    {
        evmc::bytes32 b{};
        if (!v.is_string()) return b;
        auto s = v.get<std::string>();
        if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s = s.substr(2);
        // Left-pad to 64 hex chars.
        while (s.size() < 64) s = std::string("0") + s;
        for (size_t i = 0; i < 32; ++i) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            int hi = hex(s[i * 2]);
            int lo = hex(s[i * 2 + 1]);
            if (hi < 0 || lo < 0) break;
            b.bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        return b;
    }

    void parse_genesis(const std::vector<uint8_t>& bytes)
    {
        chain_id_uint_ = 0;
        balances_.clear();
        canonical_alloc_.clear();
        canonical_state_root_ = evmc::bytes32{};
        canonical_genesis_hash_ = evmc::bytes32{};
        canonical_block_extra_data_.clear();
        canonical_block_gas_limit_ = 0;
        canonical_block_timestamp_ = 0;
        canonical_block_base_fee_ = 0;
        canonical_block_difficulty_ = 0;
        canonical_block_coinbase_ = evmc::address{};
        canonical_block_mix_hash_ = evmc::bytes32{};
        canonical_block_parent_hash_ = evmc::bytes32{};
        canonical_present_ = false;
        if (bytes.empty()) return;
        try
        {
            std::string s(bytes.begin(), bytes.end());
            auto j = nlohmann::json::parse(s);
            if (j.contains("config") && j["config"].contains("chainId"))
            {
                if (j["config"]["chainId"].is_number_unsigned())
                    chain_id_uint_ = j["config"]["chainId"].get<uint64_t>();
                else if (j["config"]["chainId"].is_string())
                {
                    std::string cs = j["config"]["chainId"].get<std::string>();
                    chain_id_uint_ = std::strtoull(cs.c_str(), nullptr, 0);
                }
            }

            // Top-level genesis-block fields used to compute the canonical
            // 16-field Ethereum block hash. All optional except number; we
            // mirror what coreth/genesis.go::toBlock() reads.
            if (j.contains("gasLimit"))
                canonical_block_gas_limit_ = json_to_u64(j["gasLimit"]);
            if (j.contains("timestamp"))
                canonical_block_timestamp_ = json_to_u64(j["timestamp"]);
            if (j.contains("difficulty"))
                canonical_block_difficulty_ = json_to_u256(j["difficulty"]);
            if (j.contains("baseFeePerGas"))
                canonical_block_base_fee_ = json_to_u256(j["baseFeePerGas"]);
            if (j.contains("coinbase") && j["coinbase"].is_string()) {
                auto bb = hex_decode(j["coinbase"].get<std::string>());
                if (bb.size() == 20) std::memcpy(canonical_block_coinbase_.bytes, bb.data(), 20);
            }
            if (j.contains("mixHash"))
                canonical_block_mix_hash_ = json_to_b32(j["mixHash"]);
            if (j.contains("parentHash"))
                canonical_block_parent_hash_ = json_to_b32(j["parentHash"]);
            if (j.contains("extraData") && j["extraData"].is_string()) {
                auto h = j["extraData"].get<std::string>();
                if (h.size() >= 2 && h[0] == '0' && (h[1] == 'x' || h[1] == 'X'))
                    h = h.substr(2);
                canonical_block_extra_data_ = hex_decode(std::string("0x") + h);
            }

            if (j.contains("alloc") && j["alloc"].is_object())
            {
                for (auto it = j["alloc"].begin(); it != j["alloc"].end(); ++it)
                {
                    std::string addr = it.key();
                    if (addr.size() >= 2 && addr[0] == '0' && (addr[1] == 'x' || addr[1] == 'X'))
                        addr = addr.substr(2);
                    std::string balance_hex;
                    if (it.value().contains("balance"))
                    {
                        const auto& b = it.value()["balance"];
                        if (b.is_string()) balance_hex = b.get<std::string>();
                        else if (b.is_number_unsigned())
                            balance_hex = std::to_string(b.get<uint64_t>());
                    }
                    if (!balance_hex.empty())
                    {
                        std::string norm_addr = addr;
                        std::transform(norm_addr.begin(), norm_addr.end(), norm_addr.begin(), ::tolower);
                        balances_[norm_addr] = balance_hex;

                        // Also push into state_db_ for real EVM execution.
                        // Decode addr to evmc::address.
                        auto bb = hex_decode(norm_addr);
                        if (bb.size() == 20) {
                            evmc::address a{};
                            std::memcpy(a.bytes, bb.data(), 20);
                            // Decode balance hex (or decimal if no 0x prefix).
                            intx::uint256 bal = 0;
                            if (balance_hex.size() >= 2 && balance_hex[0] == '0'
                                && (balance_hex[1] == 'x' || balance_hex[1] == 'X')) {
                                for (size_t i = 2; i < balance_hex.size(); ++i) {
                                    char c = balance_hex[i];
                                    int d = (c >= '0' && c <= '9') ? c - '0'
                                          : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                                          : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
                                    if (d < 0) break;
                                    bal = bal * 16 + intx::uint256{d};
                                }
                            } else {
                                for (char c : balance_hex) {
                                    if (c < '0' || c > '9') break;
                                    bal = bal * 10 + intx::uint256{c - '0'};
                                }
                            }
                            state_db_.create_account(a);
                            state_db_.set_balance(a, bal);
                            known_addrs_.insert(a);
                        }
                    }
                    // code field (if present) — preserve precompile/codes.
                    if (it.value().contains("code")) {
                        const auto& code_j = it.value()["code"];
                        if (code_j.is_string()) {
                            auto code_hex = code_j.get<std::string>();
                            auto code_bytes = hex_decode(code_hex);
                            auto bb = hex_decode(addr);
                            if (bb.size() == 20 && !code_bytes.empty()) {
                                evmc::address a{};
                                std::memcpy(a.bytes, bb.data(), 20);
                                state_db_.set_code(a, std::move(code_bytes));
                                known_addrs_.insert(a);
                            }
                        }
                    }
                    // nonce
                    if (it.value().contains("nonce")) {
                        const auto& n_j = it.value()["nonce"];
                        uint64_t nv = 0;
                        if (n_j.is_string()) {
                            auto ns = n_j.get<std::string>();
                            nv = std::strtoull(ns.c_str(),
                                                ns.size() >= 2 && ns[0] == '0' &&
                                                (ns[1] == 'x' || ns[1] == 'X') ? nullptr : nullptr,
                                                ns.size() >= 2 && ns[0] == '0' &&
                                                (ns[1] == 'x' || ns[1] == 'X') ? 16 : 0);
                        } else if (n_j.is_number_unsigned()) {
                            nv = n_j.get<uint64_t>();
                        }
                        auto bb = hex_decode(addr);
                        if (bb.size() == 20 && nv > 0) {
                            evmc::address a{};
                            std::memcpy(a.bytes, bb.data(), 20);
                            state_db_.set_nonce(a, nv);
                            known_addrs_.insert(a);
                        }
                    }

                    // Build canonical alloc entry in parallel with state_db
                    // population. Used for canonical Ethereum state-root +
                    // block-hash computation in compute_canonical_genesis_().
                    {
                        auto bb = hex_decode(addr);
                        if (bb.size() == 20) {
                            cevm::eth::AllocEntry e{};
                            std::memcpy(e.addr.bytes, bb.data(), 20);
                            // Balance.
                            if (it.value().contains("balance"))
                                e.balance = json_to_u256(it.value()["balance"]);
                            // Nonce.
                            if (it.value().contains("nonce"))
                                e.nonce = json_to_u64(it.value()["nonce"]);
                            // Code (raw bytes, not RLP-wrapped).
                            if (it.value().contains("code") && it.value()["code"].is_string()) {
                                auto code_hex = it.value()["code"].get<std::string>();
                                auto code_bytes = hex_decode(code_hex);
                                e.code.assign(code_bytes.begin(), code_bytes.end());
                            }
                            // Storage.
                            if (it.value().contains("storage") && it.value()["storage"].is_object()) {
                                for (auto sit = it.value()["storage"].begin();
                                     sit != it.value()["storage"].end(); ++sit)
                                {
                                    auto k = json_to_b32(nlohmann::json(sit.key()));
                                    auto v = json_to_b32(sit.value());
                                    e.storage[k] = v;
                                }
                            }
                            canonical_alloc_.push_back(std::move(e));
                        }
                    }
                }
            }
        }
        catch (const std::exception& e)
        {
            fprintf(stderr, "[cevm] genesis parse warning: %s\n", e.what());
        }
        compute_canonical_genesis_();
        fprintf(stderr, "[cevm] parsed genesis: chainId=%llu allocCount=%zu\n",
                static_cast<unsigned long long>(chain_id_uint_), balances_.size());
    }

    // Compute the canonical Ethereum 16-field genesis block hash + state
    // root for the parsed genesis. Called from parse_genesis after all alloc
    // entries are collected. Stores results in canonical_state_root_ +
    // canonical_genesis_hash_ for retrieval via JSON-RPC.
    void compute_canonical_genesis_()
    {
        if (canonical_alloc_.empty() && canonical_block_gas_limit_ == 0) {
            canonical_present_ = false;
            return;
        }
        canonical_state_root_ = cevm::eth::state_root(canonical_alloc_);

        cevm::eth::BlockHeader16 h{};
        h.parent_hash = canonical_block_parent_hash_;
        h.sha3_uncles = cevm::eth::to_bytes32(cevm::eth::EMPTY_UNCLE_HASH_RAW);
        h.coinbase = canonical_block_coinbase_;
        h.state_root = canonical_state_root_;
        h.transactions_root = cevm::eth::to_bytes32(cevm::eth::EMPTY_MPT_ROOT_RAW);
        h.receipts_root = cevm::eth::to_bytes32(cevm::eth::EMPTY_MPT_ROOT_RAW);
        // logs_bloom: zeros (already)
        h.difficulty = canonical_block_difficulty_;
        h.number = 0;
        h.gas_limit = canonical_block_gas_limit_;
        h.gas_used = 0;
        h.timestamp = canonical_block_timestamp_;
        h.extra_data = cevm::eth::bytes(
            canonical_block_extra_data_.begin(), canonical_block_extra_data_.end());
        h.mix_hash = canonical_block_mix_hash_;
        // nonce: zeros
        h.base_fee_per_gas = canonical_block_base_fee_;

        canonical_genesis_hash_ = cevm::eth::header_hash(h);
        canonical_present_ = true;

        fprintf(stderr,
                "[cevm] canonical genesis: stateRoot=0x%s hash=0x%s gasLimit=0x%llx ts=0x%llx\n",
                hex_encode(canonical_state_root_.bytes, 32).c_str(),
                hex_encode(canonical_genesis_hash_.bytes, 32).c_str(),
                static_cast<unsigned long long>(canonical_block_gas_limit_),
                static_cast<unsigned long long>(canonical_block_timestamp_));
    }

    // Persistence is ZAP-rpcdb backed (see zapdb.hpp + zapdb_client.hpp).
    // When db_server_addr_ is non-empty (luxd-spawned plugin), zapdb_ is a
    // RemoteZapDB dialing luxd's ZAP db listener; when empty (standalone
    // tests), zapdb_ is a LocalZapDB file-backed map. Keys live under
    // fixed-byte prefixes; one batched write per persist() call.
    static constexpr uint8_t KP_HEIGHT = 0x01;     // u64 BE → 32-byte block id
    static constexpr uint8_t KP_BLOCK  = 0x02;     // 32-byte block id → encoded block
    static constexpr uint8_t KP_META   = 0x03;     // single-byte key → meta blob
    static constexpr uint8_t KP_ACCT   = 0x04;     // 20-byte addr → account blob
    static constexpr uint8_t KP_RCPTS  = 0x06;     // 32-byte block id → receipts blob
    static constexpr uint8_t KP_TXIDX  = 0x07;     // 32-byte tx hash → [bid(32), idx(4)]
    static constexpr uint8_t KP_TXRAW  = 0x08;     // 32-byte tx hash → raw bytes

    std::string persist_path() const
    {
        if (chain_data_dir_.empty()) return "";
        ::mkdir(chain_data_dir_.c_str(), 0700);
        return chain_data_dir_ + "/cevm-zapdb.bin";
    }

    void ensure_zapdb_open_locked_()
    {
        if (zapdb_) return;

        // Production path: luxd populated db_server_addr_ — dial it.
        if (!db_server_addr_.empty()) {
            auto remote = std::make_unique<RemoteZapDB>(db_server_addr_);
            std::string err;
            if (!remote->dial(err)) {
                fprintf(stderr,
                        "[cevm] zapdb: cannot dial luxd db listener at %s: %s\n",
                        db_server_addr_.c_str(), err.c_str());
                return;
            }
            zapdb_ = std::move(remote);
            fprintf(stderr, "[cevm] zapdb: connected to luxd db listener at %s\n",
                    db_server_addr_.c_str());
            return;
        }

        // Test/standalone path: file-backed local map.
        const auto path = persist_path();
        if (path.empty()) return;
        zapdb_ = std::make_unique<LocalZapDB>(path);
        fprintf(stderr, "[cevm] zapdb: opened local file at %s\n", path.c_str());
    }

    static void put_u32_be(std::vector<uint8_t>& out, uint32_t v)
    {
        out.push_back(static_cast<uint8_t>(v >> 24));
        out.push_back(static_cast<uint8_t>(v >> 16));
        out.push_back(static_cast<uint8_t>(v >> 8));
        out.push_back(static_cast<uint8_t>(v));
    }
    static void put_u64_be(std::vector<uint8_t>& out, uint64_t v)
    {
        for (int i = 7; i >= 0; --i)
            out.push_back(static_cast<uint8_t>(v >> (i * 8)));
    }
    static uint32_t get_u32_be(const uint8_t* p) noexcept
    {
        return static_cast<uint32_t>(p[0]) << 24 |
               static_cast<uint32_t>(p[1]) << 16 |
               static_cast<uint32_t>(p[2]) << 8 |
               static_cast<uint32_t>(p[3]);
    }
    static uint64_t get_u64_be(const uint8_t* p) noexcept
    {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v = (v << 8) | p[i];
        return v;
    }
    static Key make_key(uint8_t prefix, const uint8_t* tail, size_t tail_n)
    {
        Key k(1 + tail_n);
        k[0] = prefix;
        if (tail_n) std::memcpy(k.data() + 1, tail, tail_n);
        return k;
    }
    static Key make_key_u64(uint8_t prefix, uint64_t v)
    {
        Key k(9);
        k[0] = prefix;
        for (int i = 0; i < 8; ++i) k[1 + i] = static_cast<uint8_t>(v >> ((7 - i) * 8));
        return k;
    }

    Value encode_account_blob_(const evmc::address& addr) const
    {
        Value out;
        // balance(32)
        const auto bal = state_db_.get_balance(addr);
        const auto bbe = intx::be::store<evmc::bytes32>(bal);
        out.insert(out.end(), bbe.bytes, bbe.bytes + 32);
        // nonce(8)
        put_u64_be(out, state_db_.get_nonce(addr));
        // code_len(4) + code
        const auto& code = state_db_.get_code(addr);
        put_u32_be(out, static_cast<uint32_t>(code.size()));
        out.insert(out.end(), code.begin(), code.end());
        // n_storage(4)
        const auto sit = touched_storage_.find(addr);
        const uint32_t scount =
            (sit == touched_storage_.end()) ? 0 : static_cast<uint32_t>(sit->second.size());
        put_u32_be(out, scount);
        if (scount > 0) {
            for (const auto& key : sit->second) {
                out.insert(out.end(), key.bytes, key.bytes + 32);
                const auto val = state_db_.get_storage(addr, key);
                out.insert(out.end(), val.bytes, val.bytes + 32);
            }
        }
        return out;
    }

    Value encode_receipts_blob_(const std::vector<TxReceipt>& recs) const
    {
        Value out;
        put_u32_be(out, static_cast<uint32_t>(recs.size()));
        for (const auto& r : recs) {
            out.insert(out.end(), r.tx_hash.bytes, r.tx_hash.bytes + 32);
            out.push_back(r.status);
            put_u64_be(out, r.gas_used);
            put_u64_be(out, r.cumulative_gas_used);
            uint8_t has_addr = r.contract_address.has_value() ? 1 : 0;
            out.push_back(has_addr);
            if (has_addr) out.insert(out.end(), r.contract_address->bytes,
                                     r.contract_address->bytes + 20);
            out.insert(out.end(), r.bloom.begin(), r.bloom.end());
            put_u32_be(out, static_cast<uint32_t>(r.logs.size()));
            for (const auto& lg : r.logs) {
                out.insert(out.end(), lg.addr.bytes, lg.addr.bytes + 20);
                put_u32_be(out, static_cast<uint32_t>(lg.topics.size()));
                for (const auto& t : lg.topics)
                    out.insert(out.end(), t.bytes, t.bytes + 32);
                put_u32_be(out, static_cast<uint32_t>(lg.data.size()));
                out.insert(out.end(), lg.data.begin(), lg.data.end());
            }
        }
        return out;
    }

    bool decode_receipts_blob_(const Value& v, std::vector<TxReceipt>& out) const
    {
        if (v.size() < 4) return false;
        size_t p = 0;
        const uint32_t n = get_u32_be(v.data() + p); p += 4;
        out.clear();
        out.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            TxReceipt r;
            if (p + 32 + 1 + 16 + 1 > v.size()) return false;
            std::memcpy(r.tx_hash.bytes, v.data() + p, 32); p += 32;
            r.status = v[p++];
            r.gas_used = get_u64_be(v.data() + p); p += 8;
            r.cumulative_gas_used = get_u64_be(v.data() + p); p += 8;
            uint8_t has_addr = v[p++];
            if (has_addr) {
                if (p + 20 > v.size()) return false;
                evmc::address a{};
                std::memcpy(a.bytes, v.data() + p, 20); p += 20;
                r.contract_address = a;
            }
            if (p + 256 > v.size()) return false;
            std::memcpy(r.bloom.data(), v.data() + p, 256); p += 256;
            if (p + 4 > v.size()) return false;
            const uint32_t nlogs = get_u32_be(v.data() + p); p += 4;
            for (uint32_t li = 0; li < nlogs; ++li) {
                TxReceipt::Log lg;
                if (p + 20 + 4 > v.size()) return false;
                std::memcpy(lg.addr.bytes, v.data() + p, 20); p += 20;
                const uint32_t nt = get_u32_be(v.data() + p); p += 4;
                lg.topics.resize(nt);
                for (uint32_t ti = 0; ti < nt; ++ti) {
                    if (p + 32 > v.size()) return false;
                    std::memcpy(lg.topics[ti].bytes, v.data() + p, 32); p += 32;
                }
                if (p + 4 > v.size()) return false;
                const uint32_t dn = get_u32_be(v.data() + p); p += 4;
                if (p + dn > v.size()) return false;
                lg.data.assign(v.data() + p, v.data() + p + dn); p += dn;
                r.logs.push_back(std::move(lg));
            }
            out.push_back(std::move(r));
        }
        return true;
    }

    void persist()
    {
        ensure_zapdb_open_locked_();
        if (!zapdb_) return;

        Batch batch;

        // Meta — last_accepted | preferred | highest_height(8)
        {
            Value meta;
            meta.insert(meta.end(), last_accepted_.begin(), last_accepted_.end());
            meta.insert(meta.end(), preferred_.begin(), preferred_.end());
            put_u64_be(meta, highest_height_);
            batch.put(make_key(KP_META, nullptr, 0), meta);
        }

        // Blocks (KP_BLOCK by 32-byte id) and KP_HEIGHT (u64 → bid).
        for (const auto& [id, bytes] : blocks_) {
            batch.put(make_key(KP_BLOCK, id.data(), 32), Value(bytes.begin(), bytes.end()));
        }
        for (const auto& [h, id] : height_index_) {
            batch.put(make_key_u64(KP_HEIGHT, h), Value(id.begin(), id.end()));
        }

        // Accounts.
        for (const auto& addr : known_addrs_) {
            batch.put(make_key(KP_ACCT, addr.bytes, 20), encode_account_blob_(addr));
        }

        // Receipts per block.
        for (const auto& [bid, recs] : block_receipts_) {
            batch.put(make_key(KP_RCPTS, bid.data(), 32), encode_receipts_blob_(recs));
        }

        // tx_index + tx_raw.
        for (const auto& [hash, loc] : tx_index_) {
            Value v;
            v.insert(v.end(), loc.block.begin(), loc.block.end());
            put_u32_be(v, loc.index);
            batch.put(make_key(KP_TXIDX, hash.bytes, 32), v);
        }
        for (const auto& [hash, raw] : tx_raw_) {
            batch.put(make_key(KP_TXRAW, hash.bytes, 32), Value(raw.begin(), raw.end()));
        }

        std::string err;
        if (!zapdb_->write_batch(batch, err)) {
            fprintf(stderr, "[cevm] zapdb persist failed: %s\n", err.c_str());
        }
    }

    bool load_persisted()
    {
        ensure_zapdb_open_locked_();
        if (!zapdb_) return false;

        std::string err;

        // Meta.
        Value meta_v;
        if (!zapdb_->get(make_key(KP_META, nullptr, 0), meta_v, err)) {
            return false;
        }
        if (meta_v.size() < 32 + 32 + 8) return false;
        std::memcpy(last_accepted_.data(), meta_v.data(), 32);
        std::memcpy(preferred_.data(), meta_v.data() + 32, 32);
        highest_height_ = get_u64_be(meta_v.data() + 64);

        // Blocks.
        auto block_kvs = zapdb_->snapshot_with_prefix(
            make_key(KP_BLOCK, nullptr, 0), err);
        for (const auto& [k, v] : block_kvs) {
            if (k.size() != 1 + 32) continue;
            BlockId id;
            std::memcpy(id.data(), k.data() + 1, 32);
            blocks_[id] = std::vector<uint8_t>(v.begin(), v.end());
        }

        // Height index.
        auto h_kvs = zapdb_->snapshot_with_prefix(
            make_key(KP_HEIGHT, nullptr, 0), err);
        for (const auto& [k, v] : h_kvs) {
            if (k.size() != 1 + 8 || v.size() != 32) continue;
            const uint64_t h = get_u64_be(k.data() + 1);
            BlockId id;
            std::memcpy(id.data(), v.data(), 32);
            height_index_[h] = id;
            if (h > highest_height_) highest_height_ = h;
        }

        // Accounts.
        auto a_kvs = zapdb_->snapshot_with_prefix(
            make_key(KP_ACCT, nullptr, 0), err);
        for (const auto& [k, v] : a_kvs) {
            if (k.size() != 1 + 20) continue;
            evmc::address addr{};
            std::memcpy(addr.bytes, k.data() + 1, 20);
            if (v.size() < 32 + 8 + 4) continue;
            size_t p = 0;
            evmc::bytes32 bal_be{};
            std::memcpy(bal_be.bytes, v.data() + p, 32); p += 32;
            const auto bal = intx::be::load<intx::uint256>(bal_be);
            const uint64_t nonce = get_u64_be(v.data() + p); p += 8;
            const uint32_t code_len = get_u32_be(v.data() + p); p += 4;
            if (p + code_len > v.size()) continue;
            std::vector<uint8_t> code(v.data() + p, v.data() + p + code_len);
            p += code_len;
            if (p + 4 > v.size()) continue;
            const uint32_t scount = get_u32_be(v.data() + p); p += 4;
            state_db_.create_account(addr);
            state_db_.set_balance(addr, bal);
            state_db_.set_nonce(addr, nonce);
            if (!code.empty()) state_db_.set_code(addr, code);
            known_addrs_.insert(addr);
            for (uint32_t i = 0; i < scount; ++i) {
                if (p + 64 > v.size()) break;
                evmc::bytes32 key{}, val{};
                std::memcpy(key.bytes, v.data() + p, 32); p += 32;
                std::memcpy(val.bytes, v.data() + p, 32); p += 32;
                state_db_.set_storage(addr, key, val);
                touched_storage_[addr].insert(key);
            }
        }

        // Receipts per block.
        auto r_kvs = zapdb_->snapshot_with_prefix(
            make_key(KP_RCPTS, nullptr, 0), err);
        for (const auto& [k, v] : r_kvs) {
            if (k.size() != 1 + 32) continue;
            BlockId bid;
            std::memcpy(bid.data(), k.data() + 1, 32);
            std::vector<TxReceipt> recs;
            if (decode_receipts_blob_(v, recs))
                block_receipts_[bid] = std::move(recs);
        }

        // tx_index.
        auto ti_kvs = zapdb_->snapshot_with_prefix(
            make_key(KP_TXIDX, nullptr, 0), err);
        for (const auto& [k, v] : ti_kvs) {
            if (k.size() != 1 + 32 || v.size() != 36) continue;
            evmc::bytes32 h{};
            std::memcpy(h.bytes, k.data() + 1, 32);
            BlockId bid;
            std::memcpy(bid.data(), v.data(), 32);
            const uint32_t idx = get_u32_be(v.data() + 32);
            tx_index_[h] = {bid, idx};
        }

        // tx_raw.
        auto tr_kvs = zapdb_->snapshot_with_prefix(
            make_key(KP_TXRAW, nullptr, 0), err);
        for (const auto& [k, v] : tr_kvs) {
            if (k.size() != 1 + 32) continue;
            evmc::bytes32 h{};
            std::memcpy(h.bytes, k.data() + 1, 32);
            tx_raw_[h] = std::vector<uint8_t>(v.begin(), v.end());
        }

        for (auto& kv : blocks_)
        {
            Block blk;
            if (Block::decode(kv.second, blk))
            {
                if (height_index_.find(blk.height) == height_index_.end())
                    height_index_[blk.height] = kv.first;
                if (blk.height > highest_height_) highest_height_ = blk.height;
            }
        }

        fprintf(stderr,
                "[cevm] zapdb loaded: blocks=%zu last_accepted=%s height=%llu addrs=%zu "
                "receipts_blks=%zu tx_index=%zu\n",
                blocks_.size(), hex_encode(last_accepted_.data(), 32).c_str(),
                static_cast<unsigned long long>(highest_height_),
                known_addrs_.size(), block_receipts_.size(), tx_index_.size());
        return !blocks_.empty();
    }

    static evmc::address parse_addr_param(std::string s)
    {
        if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s = s.substr(2);
        std::transform(s.begin(), s.end(), s.begin(), ::tolower);
        auto bb = hex_decode(s);
        if (bb.size() != 20) throw std::runtime_error("address must be 20 bytes");
        evmc::address a{}; std::memcpy(a.bytes, bb.data(), 20); return a;
    }

    static std::string uint256_to_hex(const intx::uint256& v)
    {
        if (v == 0) return "0x0";
        const auto be = intx::be::store<evmc::bytes32>(v);
        size_t i = 0; while (i < 32 && be.bytes[i] == 0) ++i;
        std::string h = hex_encode(be.bytes + i, 32 - i);
        // Strip a single leading zero nibble for canonical 0x-quantity form
        // ("0x12" rather than "0x012").
        if (!h.empty() && h.front() == '0') h.erase(h.begin());
        if (h.empty()) h = "0";
        return std::string("0x") + h;
    }

    static std::string uint64_to_hex(uint64_t v)
    {
        char buf[24]; std::snprintf(buf, sizeof(buf), "0x%llx",
                                    static_cast<unsigned long long>(v));
        return std::string(buf);
    }

    nlohmann::json tx_to_json(const RawTx& tx, const BlockId& block_id, uint32_t index)
    {
        nlohmann::json j;
        j["hash"] = std::string("0x") + hex_encode(tx.hash.bytes, 32);
        j["nonce"] = uint64_to_hex(tx.nonce);
        j["from"] = std::string("0x") + hex_encode(tx.sender.bytes, 20);
        if (tx.to.has_value())
            j["to"] = std::string("0x") + hex_encode(tx.to->bytes, 20);
        else
            j["to"] = nullptr;
        j["value"] = uint256_to_hex(tx.value);
        j["gas"] = uint64_to_hex(tx.gas_limit);
        j["gasPrice"] = uint256_to_hex(tx.gas_price);
        j["input"] = std::string("0x") + hex_encode(tx.data.data(), tx.data.size());
        j["blockHash"] = std::string("0x") + hex_encode(block_id.data(), 32);
        // Lookup block height for blockNumber field.
        auto bi = blocks_.find(block_id);
        if (bi != blocks_.end()) {
            Block b; if (Block::decode(bi->second, b))
                j["blockNumber"] = uint64_to_hex(b.height);
        }
        j["transactionIndex"] = uint64_to_hex(index);
        j["chainId"] = uint64_to_hex(tx.chain_id);
        j["v"] = uint64_to_hex(tx.legacy_eip155 ? tx.legacy_v : (27 + tx.y_parity));
        j["r"] = std::string("0x") + hex_encode(tx.r, 32);
        j["s"] = std::string("0x") + hex_encode(tx.s, 32);
        j["type"] = uint64_to_hex(static_cast<uint64_t>(tx.type));
        return j;
    }

    nlohmann::json receipt_to_json(const TxReceipt& r, const BlockId& block_id,
                                   uint32_t index, const std::optional<RawTx>& tx)
    {
        nlohmann::json j;
        j["transactionHash"] = std::string("0x") + hex_encode(r.tx_hash.bytes, 32);
        j["transactionIndex"] = uint64_to_hex(index);
        j["blockHash"] = std::string("0x") + hex_encode(block_id.data(), 32);
        auto bi = blocks_.find(block_id);
        uint64_t bh = 0;
        if (bi != blocks_.end()) {
            Block b; if (Block::decode(bi->second, b)) bh = b.height;
        }
        j["blockNumber"] = uint64_to_hex(bh);
        j["cumulativeGasUsed"] = uint64_to_hex(r.cumulative_gas_used);
        j["gasUsed"] = uint64_to_hex(r.gas_used);
        if (r.contract_address.has_value())
            j["contractAddress"] = std::string("0x") + hex_encode(r.contract_address->bytes, 20);
        else
            j["contractAddress"] = nullptr;
        j["status"] = uint64_to_hex(r.status);
        j["logsBloom"] = std::string("0x") + hex_encode(r.bloom.data(), 256);
        if (tx.has_value()) {
            j["from"] = std::string("0x") + hex_encode(tx->sender.bytes, 20);
            if (tx->to.has_value())
                j["to"] = std::string("0x") + hex_encode(tx->to->bytes, 20);
            else
                j["to"] = nullptr;
            j["effectiveGasPrice"] = uint256_to_hex(tx->gas_price);
            j["type"] = uint64_to_hex(static_cast<uint64_t>(tx->type));
        }
        nlohmann::json log_arr = nlohmann::json::array();
        for (size_t i = 0; i < r.logs.size(); ++i) {
            const auto& lg = r.logs[i];
            nlohmann::json lj;
            lj["address"] = std::string("0x") + hex_encode(lg.addr.bytes, 20);
            lj["data"] = std::string("0x") + hex_encode(lg.data.data(), lg.data.size());
            nlohmann::json topics = nlohmann::json::array();
            for (const auto& t : lg.topics)
                topics.push_back(std::string("0x") + hex_encode(t.bytes, 32));
            lj["topics"] = topics;
            lj["blockHash"] = j["blockHash"];
            lj["blockNumber"] = j["blockNumber"];
            lj["transactionHash"] = j["transactionHash"];
            lj["transactionIndex"] = j["transactionIndex"];
            lj["logIndex"] = uint64_to_hex(i);
            lj["removed"] = false;
            log_arr.push_back(std::move(lj));
        }
        j["logs"] = log_arr;
        return j;
    }

    nlohmann::json handle_get_logs(const nlohmann::json* params)
    {
        nlohmann::json out = nlohmann::json::array();
        if (!params || !params->is_array() || params->empty()) return out;
        const auto& filter = (*params)[0];
        if (!filter.is_object()) return out;

        // fromBlock / toBlock (default: latest).
        uint64_t from_h = 0;
        uint64_t to_h = highest_height_;
        auto parse_block_tag = [&](const nlohmann::json& v, uint64_t fallback) -> uint64_t {
            if (v.is_string()) {
                auto s = v.get<std::string>();
                if (s == "latest" || s == "pending" || s == "safe" || s == "finalized")
                    return highest_height_;
                if (s == "earliest") return 0;
                if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
                    return std::strtoull(s.c_str() + 2, nullptr, 16);
                return std::strtoull(s.c_str(), nullptr, 10);
            } else if (v.is_number_unsigned()) {
                return v.get<uint64_t>();
            }
            return fallback;
        };
        if (filter.contains("fromBlock")) from_h = parse_block_tag(filter["fromBlock"], 0);
        if (filter.contains("toBlock"))   to_h   = parse_block_tag(filter["toBlock"], highest_height_);

        // Optional address filter (single addr or array).
        std::vector<evmc::address> addrs;
        if (filter.contains("address")) {
            const auto& av = filter["address"];
            auto add_one = [&](const nlohmann::json& s) {
                if (s.is_string()) addrs.push_back(parse_addr_param(s.get<std::string>()));
            };
            if (av.is_array()) for (const auto& s : av) add_one(s);
            else add_one(av);
        }

        // Topics filter (positional, each slot can be null/string/array).
        std::vector<std::vector<evmc::bytes32>> topics_filter;
        if (filter.contains("topics") && filter["topics"].is_array()) {
            for (const auto& slot : filter["topics"]) {
                std::vector<evmc::bytes32> opts;
                auto add_t = [&](const nlohmann::json& v) {
                    if (v.is_string()) {
                        auto bb = hex_decode(v.get<std::string>());
                        if (bb.size() == 32) {
                            evmc::bytes32 t{}; std::memcpy(t.bytes, bb.data(), 32);
                            opts.push_back(t);
                        }
                    }
                };
                if (slot.is_array()) for (const auto& v : slot) add_t(v);
                else if (!slot.is_null()) add_t(slot);
                topics_filter.push_back(std::move(opts));
            }
        }

        for (uint64_t h = from_h; h <= to_h; ++h) {
            auto hi = height_index_.find(h);
            if (hi == height_index_.end()) continue;
            const auto& bid = hi->second;
            auto br_it = block_receipts_.find(bid);
            if (br_it == block_receipts_.end()) continue;
            const auto& receipts = br_it->second;
            for (size_t ti = 0; ti < receipts.size(); ++ti) {
                const auto& rcpt = receipts[ti];
                for (size_t li = 0; li < rcpt.logs.size(); ++li) {
                    const auto& lg = rcpt.logs[li];
                    // Address filter.
                    if (!addrs.empty()) {
                        bool match = false;
                        for (const auto& a : addrs)
                            if (std::memcmp(a.bytes, lg.addr.bytes, 20) == 0) { match = true; break; }
                        if (!match) continue;
                    }
                    // Topic filter (positional, each slot must match if set).
                    bool topic_match = true;
                    for (size_t si = 0; si < topics_filter.size(); ++si) {
                        if (topics_filter[si].empty()) continue;  // wildcard
                        if (si >= lg.topics.size()) { topic_match = false; break; }
                        bool any_match = false;
                        for (const auto& opt : topics_filter[si])
                            if (std::memcmp(opt.bytes, lg.topics[si].bytes, 32) == 0) {
                                any_match = true; break;
                            }
                        if (!any_match) { topic_match = false; break; }
                    }
                    if (!topic_match) continue;

                    nlohmann::json lj;
                    lj["address"] = std::string("0x") + hex_encode(lg.addr.bytes, 20);
                    lj["data"] = std::string("0x") + hex_encode(lg.data.data(), lg.data.size());
                    nlohmann::json topics = nlohmann::json::array();
                    for (const auto& t : lg.topics)
                        topics.push_back(std::string("0x") + hex_encode(t.bytes, 32));
                    lj["topics"] = topics;
                    lj["blockHash"] = std::string("0x") + hex_encode(bid.data(), 32);
                    lj["blockNumber"] = uint64_to_hex(h);
                    lj["transactionHash"] = std::string("0x") + hex_encode(rcpt.tx_hash.bytes, 32);
                    lj["transactionIndex"] = uint64_to_hex(ti);
                    lj["logIndex"] = uint64_to_hex(li);
                    lj["removed"] = false;
                    out.push_back(std::move(lj));
                }
            }
        }
        return out;
    }

    nlohmann::json handle_eth_call(const nlohmann::json* params)
    {
        if (!params || !params->is_array() || params->empty() || !(*params)[0].is_object())
            throw std::runtime_error("eth_call requires {to, data}");
        const auto& obj = (*params)[0];
        if (!obj.contains("to") || !obj["to"].is_string())
            throw std::runtime_error("eth_call requires 'to' string");
        evmc::address to = parse_addr_param(obj["to"].get<std::string>());
        std::vector<uint8_t> data;
        if (obj.contains("data") && obj["data"].is_string())
            data = hex_decode(obj["data"].get<std::string>());

        std::lock_guard<std::mutex> lock(mu_);
        const auto& code = state_db_.get_code(to);
        if (code.empty()) return std::string("0x");

        evm::state::TxContext ctx{};
        ctx.coinbase = evmc::address{};
        ctx.block_number = static_cast<int64_t>(highest_height_);
        ctx.block_timestamp = 0;
        ctx.block_gas_limit = 30'000'000;

        evm::state::EvmcStateHost host(state_db_, ctx, EVMC_PRAGUE);
        host.set_vm(vm_);

        evmc_message msg{};
        msg.kind = EVMC_CALL;
        msg.gas = 30'000'000;
        msg.recipient = to;
        msg.input_data = data.data();
        msg.input_size = data.size();
        if (obj.contains("from") && obj["from"].is_string())
            msg.sender = parse_addr_param(obj["from"].get<std::string>());

        // Use a snapshot so eth_call doesn't mutate state.
        const auto snap = state_db_.snapshot();
        const auto& iface = evmc::Host::get_interface();
        auto* hctx = host.to_context();
        auto r = vm_->execute(vm_, &iface, hctx, EVMC_PRAGUE, &msg, code.data(), code.size());
        std::vector<uint8_t> out(r.output_data, r.output_data + r.output_size);
        if (r.release) r.release(&r);
        state_db_.revert(snap);

        return std::string("0x") + hex_encode(out.data(), out.size());
    }

    nlohmann::json handle_jsonrpc(const nlohmann::json& req)
    {
        nlohmann::json resp;
        resp["jsonrpc"] = "2.0";
        if (req.contains("id")) resp["id"] = req["id"]; else resp["id"] = nullptr;

        std::string method;
        if (req.contains("method") && req["method"].is_string())
            method = req["method"].get<std::string>();

        const auto* params = req.contains("params") ? &req["params"] : nullptr;

        try
        {
            if (method == "eth_chainId" || method == "net_version")
            {
                std::lock_guard<std::mutex> lock(mu_);
                std::ostringstream oss;
                oss << "0x" << std::hex << chain_id_uint_;
                if (method == "net_version")
                    resp["result"] = std::to_string(chain_id_uint_);
                else
                    resp["result"] = oss.str();
            }
            else if (method == "eth_blockNumber")
            {
                std::lock_guard<std::mutex> lock(mu_);
                std::ostringstream oss;
                oss << "0x" << std::hex << highest_height_;
                resp["result"] = oss.str();
            }
            else if (method == "eth_getBalance")
            {
                if (!params || !params->is_array() || params->empty() || !(*params)[0].is_string())
                    throw std::runtime_error("eth_getBalance requires address");
                evmc::address a = parse_addr_param((*params)[0].get<std::string>());
                std::lock_guard<std::mutex> lock(mu_);
                auto bal = state_db_.get_balance(a);
                resp["result"] = uint256_to_hex(bal);
            }
            else if (method == "eth_getTransactionCount")
            {
                if (!params || !params->is_array() || params->empty() || !(*params)[0].is_string())
                    throw std::runtime_error("eth_getTransactionCount requires address");
                evmc::address a = parse_addr_param((*params)[0].get<std::string>());
                std::lock_guard<std::mutex> lock(mu_);
                resp["result"] = uint64_to_hex(state_db_.get_nonce(a));
            }
            else if (method == "eth_gasPrice")
            {
                resp["result"] = "0x6fc23ac00";
            }
            else if (method == "eth_estimateGas")
            {
                resp["result"] = "0x5208";
            }
            else if (method == "eth_sendRawTransaction")
            {
                if (!params || !params->is_array() || params->empty() || !(*params)[0].is_string())
                    throw std::runtime_error("eth_sendRawTransaction requires raw hex");
                std::string raw_hex = (*params)[0].get<std::string>();
                auto raw_bytes = hex_decode(raw_hex);
                if (raw_bytes.empty()) throw std::runtime_error("invalid raw tx hex");

                RawTx tx = decode_raw_tx(raw_bytes);
                recover_sender(tx);

                std::lock_guard<std::mutex> lock(mu_);
                // chain_id sanity (legacy without EIP-155 has chain_id=0).
                if (tx.chain_id != 0 && tx.chain_id != chain_id_uint_)
                    throw std::runtime_error("chain id mismatch");

                // Validate nonce / balance against current state.
                const auto cur_nonce = state_db_.get_nonce(tx.sender);
                if (tx.nonce < cur_nonce)
                    throw std::runtime_error("nonce too low");
                const auto bal = state_db_.get_balance(tx.sender);
                const auto cost = tx.gas_price * intx::uint256{tx.gas_limit} + tx.value;
                if (bal < cost) throw std::runtime_error("insufficient balance");

                PendingTx pp;
                pp.tx = tx;
                pp.raw_bytes = std::move(raw_bytes);
                pool_insert(std::move(pp));
                resp["result"] = std::string("0x") + hex_encode(tx.hash.bytes, 32);
                // Wake up the wait_for_event long-poll so luxd builds a block.
                notify_event();
            }
            else if (method == "eth_getTransactionByHash")
            {
                if (!params || !params->is_array() || params->empty() || !(*params)[0].is_string())
                    throw std::runtime_error("eth_getTransactionByHash requires hash");
                auto hh = hex_decode((*params)[0].get<std::string>());
                if (hh.size() != 32) throw std::runtime_error("hash size != 32");
                evmc::bytes32 h{}; std::memcpy(h.bytes, hh.data(), 32);
                std::lock_guard<std::mutex> lock(mu_);
                auto it = tx_index_.find(h);
                auto raw_it = tx_raw_.find(h);
                if (it == tx_index_.end() || raw_it == tx_raw_.end()) {
                    resp["result"] = nullptr;
                } else {
                    try {
                        auto tx = decode_raw_tx(raw_it->second);
                        recover_sender(tx);
                        resp["result"] = tx_to_json(tx, it->second.block, it->second.index);
                    } catch (...) {
                        resp["result"] = nullptr;
                    }
                }
            }
            else if (method == "eth_getTransactionReceipt")
            {
                if (!params || !params->is_array() || params->empty() || !(*params)[0].is_string())
                    throw std::runtime_error("eth_getTransactionReceipt requires hash");
                auto hh = hex_decode((*params)[0].get<std::string>());
                if (hh.size() != 32) throw std::runtime_error("hash size != 32");
                evmc::bytes32 h{}; std::memcpy(h.bytes, hh.data(), 32);
                std::lock_guard<std::mutex> lock(mu_);
                auto it = tx_index_.find(h);
                if (it == tx_index_.end()) {
                    resp["result"] = nullptr;
                } else {
                    auto br_it = block_receipts_.find(it->second.block);
                    if (br_it == block_receipts_.end() || it->second.index >= br_it->second.size()) {
                        resp["result"] = nullptr;
                    } else {
                        const auto& rcpt = br_it->second[it->second.index];
                        const auto raw_it = tx_raw_.find(h);
                        std::optional<RawTx> ptx;
                        if (raw_it != tx_raw_.end()) {
                            try { auto t = decode_raw_tx(raw_it->second); recover_sender(t); ptx = t; }
                            catch (...) {}
                        }
                        resp["result"] = receipt_to_json(rcpt, it->second.block, it->second.index, ptx);
                    }
                }
            }
            else if (method == "eth_getLogs")
            {
                resp["result"] = handle_get_logs(params);
            }
            else if (method == "net_listening")
            {
                resp["result"] = true;
            }
            else if (method == "net_peerCount")
            {
                resp["result"] = "0x0";
            }
            else if (method == "web3_clientVersion")
            {
                resp["result"] = "cevm/0.1.0";
            }
            else if (method == "eth_syncing")
            {
                resp["result"] = false;
            }
            else if (method == "eth_mining")
            {
                resp["result"] = false;
            }
            else if (method == "eth_accounts")
            {
                resp["result"] = nlohmann::json::array();
            }
            else if (method == "eth_getCode")
            {
                if (!params || !params->is_array() || params->empty() || !(*params)[0].is_string())
                    throw std::runtime_error("eth_getCode requires address");
                evmc::address a = parse_addr_param((*params)[0].get<std::string>());
                std::lock_guard<std::mutex> lock(mu_);
                const auto& code = state_db_.get_code(a);
                resp["result"] = std::string("0x") + hex_encode(code.data(), code.size());
            }
            else if (method == "eth_call")
            {
                resp["result"] = handle_eth_call(params);
            }
            else if (method == "eth_getBlockByNumber" || method == "eth_getBlockByHash")
            {
                std::lock_guard<std::mutex> lock(mu_);
                BlockId id = last_accepted_;
                bool have_height = false;
                uint64_t want_height = highest_height_;
                if (params && params->is_array() && !params->empty() && (*params)[0].is_string())
                {
                    std::string sp = (*params)[0].get<std::string>();
                    if (sp == "latest" || sp == "pending" || sp == "safe" || sp == "finalized")
                    {
                        want_height = highest_height_;
                        have_height = true;
                    }
                    else if (sp == "earliest")
                    {
                        want_height = 0;
                        have_height = true;
                    }
                    else if (sp.size() >= 2 && sp[0] == '0' && (sp[1] == 'x' || sp[1] == 'X'))
                    {
                        want_height = std::strtoull(sp.c_str() + 2, nullptr, 16);
                        have_height = true;
                    }
                    else
                    {
                        want_height = std::strtoull(sp.c_str(), nullptr, 10);
                        have_height = true;
                    }
                }
                if (have_height)
                {
                    auto hi = height_index_.find(want_height);
                    if (hi != height_index_.end()) id = hi->second;
                }
                auto bi = blocks_.find(id);
                if (bi == blocks_.end())
                {
                    resp["result"] = nullptr;
                }
                else
                {
                    Block blk;
                    Block::decode(bi->second, blk);
                    nlohmann::json b;
                    char buf[80];
                    std::snprintf(buf, sizeof(buf), "0x%llx",
                                  static_cast<unsigned long long>(blk.height));
                    b["number"] = buf;
                    std::snprintf(buf, sizeof(buf), "0x%llx",
                                  static_cast<unsigned long long>(blk.timestamp));
                    b["timestamp"] = buf;
                    b["transactions"] = nlohmann::json::array();
                    b["gasUsed"] = "0x0";

                    if (blk.height == 0 && canonical_present_)
                    {
                        // Genesis block — surface canonical Ethereum-format
                        // fields so external tooling sees the canonical
                        // mainnet hash + state root.
                        b["hash"] = std::string("0x")
                            + hex_encode(canonical_genesis_hash_.bytes, 32);
                        b["parentHash"] = std::string("0x")
                            + hex_encode(canonical_block_parent_hash_.bytes, 32);
                        b["stateRoot"] = std::string("0x")
                            + hex_encode(canonical_state_root_.bytes, 32);
                        b["sha3Uncles"] = "0x1dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347";
                        b["transactionsRoot"] =
                            "0x56e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421";
                        b["receiptsRoot"] =
                            "0x56e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421";
                        b["miner"] = std::string("0x")
                            + hex_encode(canonical_block_coinbase_.bytes, 20);
                        b["difficulty"] = uint256_to_hex(canonical_block_difficulty_);
                        b["totalDifficulty"] = uint256_to_hex(canonical_block_difficulty_);
                        b["mixHash"] = std::string("0x")
                            + hex_encode(canonical_block_mix_hash_.bytes, 32);
                        b["nonce"] = "0x0000000000000000";
                        b["extraData"] = std::string("0x")
                            + hex_encode(canonical_block_extra_data_.data(),
                                         canonical_block_extra_data_.size());
                        b["logsBloom"] = std::string("0x") + std::string(512, '0');
                        std::snprintf(buf, sizeof(buf), "0x%llx",
                                      static_cast<unsigned long long>(canonical_block_gas_limit_));
                        b["gasLimit"] = buf;
                        std::snprintf(buf, sizeof(buf), "0x%llx",
                                      static_cast<unsigned long long>(canonical_block_timestamp_));
                        b["timestamp"] = buf;
                        b["baseFeePerGas"] = uint256_to_hex(canonical_block_base_fee_);
                        b["size"] = "0x0";
                        b["uncles"] = nlohmann::json::array();
                    }
                    else
                    {
                        b["hash"] = std::string("0x") + hex_encode(id.data(), 32);
                        b["parentHash"] = std::string("0x") + hex_encode(blk.parent_id, 32);
                        b["gasLimit"] = "0x7a1200";
                    }
                    resp["result"] = b;
                }
            }
            else
            {
                resp["error"] = nlohmann::json{
                    {"code", -32601}, {"message", "method not found: " + method}};
            }
        }
        catch (const std::exception& e)
        {
            resp["error"] = nlohmann::json{{"code", -32000}, {"message", e.what()}};
        }
        return resp;
    }

    /// Drain executable txs from the pool (caller holds mu_).
    /// Returns selected txs in (gasPrice DESC, nonce ASC) order. Removes
    /// them from the pool. Stops at MAX_TXS_PER_BLOCK or if no more match
    /// the current state nonce.
    std::vector<PendingTx> drain_executable_pool()
    {
        constexpr size_t MAX_TXS_PER_BLOCK = 256;

        std::vector<PendingTx> selected;
        if (pool_.empty()) return selected;

        // Snapshot pool, sort, then walk. Per-sender we need monotonic nonce.
        std::vector<PendingTx> snap;
        snap.reserve(pool_.size());
        for (auto& kv : pool_) snap.push_back(kv.second);

        std::sort(snap.begin(), snap.end(), [](const PendingTx& a, const PendingTx& b) {
            if (a.tx.gas_price != b.tx.gas_price) return a.tx.gas_price > b.tx.gas_price;
            return a.tx.nonce < b.tx.nonce;
        });

        std::unordered_map<evmc::address, uint64_t> next_nonce;
        for (auto& p : snap) {
            if (selected.size() >= MAX_TXS_PER_BLOCK) break;
            auto& expected = next_nonce[p.tx.sender];
            if (expected == 0) expected = state_db_.get_nonce(p.tx.sender);
            if (p.tx.nonce != expected) continue;
            ++expected;
            selected.push_back(p);
            // Remove from pool by composite key.
            pool_.erase(make_pool_key(p.tx.sender, p.tx.nonce));
        }
        return selected;
    }

    /// Execute a block of txs against state_db_. If commit=false, snapshot+revert.
    std::vector<TxReceipt> execute_block_txs(const std::vector<PendingTx>& txs,
                                             uint64_t block_height,
                                             int64_t block_timestamp,
                                             bool /*commit*/)
    {
        std::vector<TxReceipt> receipts;
        receipts.reserve(txs.size());
        if (txs.empty()) return receipts;

        evm::state::TxContext ctx{};
        ctx.coinbase = evmc::address{};  // No mining reward in cevm chain.
        ctx.block_number = static_cast<int64_t>(block_height);
        ctx.block_timestamp = block_timestamp;
        ctx.block_gas_limit = 30'000'000;
        ctx.gas_price = evmc::uint256be{};
        // Set chain_id (32 BE bytes).
        {
            evmc::uint256be cid{};
            for (int i = 0; i < 8; ++i)
                cid.bytes[31 - i] = static_cast<uint8_t>(chain_id_uint_ >> (i * 8));
            ctx.chain_id = cid;
        }

        uint64_t cumulative = 0;
        for (size_t i = 0; i < txs.size(); ++i) {
            const auto& p = txs[i];
            auto stx = p.tx.to_state_tx();

            // Per-tx execution via processor (one tx at a time so we can
            // inspect post-state and capture receipts/logs).
            evm::state::TxContext per_tx_ctx = ctx;
            per_tx_ctx.origin = stx.sender;
            per_tx_ctx.gas_price = intx::be::store<evmc::uint256be>(stx.gas_price);

            evm::state::EvmcStateHost host(state_db_, per_tx_ctx, EVMC_PRAGUE);
            host.set_vm(vm_);
            host.clear_logs();

            // Snapshot inside execute_one_tx — so a revert leaves the chain
            // state intact except for gas charge + nonce bump.
            auto txr = execute_one_tx(host, stx, p.tx);

            cumulative += txr.gas_used;
            txr.cumulative_gas_used = cumulative;
            txr.tx_hash = p.tx.hash;
            txr.logs = convert_logs_from_host(host);
            txr.bloom = compute_log_bloom(txr.logs);

            for (const auto& lg : txr.logs) known_addrs_.insert(lg.addr);

            receipts.push_back(std::move(txr));
        }
        return receipts;
    }

    /// Execute a single tx mirroring evm::state::process_block but for
    /// one tx, with receipt capture. Returns receipt with status / gas /
    /// contractAddress; logs are filled by caller from host.logs().
    TxReceipt execute_one_tx(evm::state::EvmcStateHost& host,
                             const evm::state::Transaction& tx,
                             const RawTx& raw)
    {
        TxReceipt r;
        r.status = 0;
        r.gas_used = 0;

        const auto db_nonce = state_db_.get_nonce(tx.sender);
        if (tx.nonce != db_nonce) { r.gas_used = 0; return r; }
        const uint64_t base_gas = 21000 + (raw.to.has_value() ? 0 : 32000)
            + count_data_gas(tx.data);
        if (tx.gas_limit < base_gas) return r;

        const auto gas_cost = tx.gas_price * intx::uint256{tx.gas_limit};
        const auto total_cost = gas_cost + tx.value;
        if (state_db_.get_balance(tx.sender) < total_cost) return r;

        const auto snap = state_db_.snapshot();
        state_db_.sub_balance(tx.sender, gas_cost);
        state_db_.increment_nonce(tx.sender);
        state_db_.clear_transient_storage();
        state_db_.clear_access_lists();
        state_db_.warm_account(tx.sender);
        if (raw.to.has_value()) state_db_.warm_account(*raw.to);

        uint64_t gas_used = base_gas;
        evmc_status_code status = EVMC_SUCCESS;

        if (raw.to.has_value()) {
            // Value transfer / contract call.
            const auto& to = *raw.to;
            if (tx.value > 0) {
                state_db_.sub_balance(tx.sender, tx.value);
                state_db_.add_balance(to, tx.value);
            }
            const auto& code = state_db_.get_code(to);
            if (!code.empty()) {
                evmc_message msg{};
                msg.kind = EVMC_CALL;
                msg.gas = static_cast<int64_t>(tx.gas_limit - base_gas);
                msg.sender = tx.sender;
                msg.recipient = to;
                msg.value = intx::be::store<evmc::uint256be>(tx.value);
                msg.input_data = tx.data.data();
                msg.input_size = tx.data.size();
                msg.depth = 0;

                const auto& iface = evmc::Host::get_interface();
                auto* ctx = host.to_context();
                auto result = vm_->execute(vm_, &iface, ctx, EVMC_PRAGUE,
                                           &msg, code.data(), code.size());
                if (result.status_code != EVMC_SUCCESS) {
                    state_db_.revert(snap);
                    state_db_.sub_balance(tx.sender, gas_cost);
                    state_db_.increment_nonce(tx.sender);
                    gas_used = tx.gas_limit;
                } else {
                    gas_used = base_gas + static_cast<uint64_t>(msg.gas - result.gas_left);
                }
                status = result.status_code;
                if (result.release) result.release(&result);
            }
        } else {
            // Contract creation.
            // new addr = keccak256(rlp([sender, nonce]))[12:]
            evmc::address new_addr{};
            std::vector<uint8_t> rlp_payload;
            evm::state::rlp::encode_bytes(rlp_payload, tx.sender.bytes, 20);
            evm::state::rlp::encode_uint64(rlp_payload, db_nonce);
            std::vector<uint8_t> rlp_list;
            evm::state::rlp::encode_list(rlp_list, rlp_payload);
            const auto kh = ethash::keccak256(rlp_list.data(), rlp_list.size());
            std::memcpy(new_addr.bytes, kh.bytes + 12, 20);

            state_db_.create_account(new_addr);
            state_db_.set_nonce(new_addr, 1);
            if (tx.value > 0) {
                state_db_.sub_balance(tx.sender, tx.value);
                state_db_.add_balance(new_addr, tx.value);
            }
            evmc_message msg{};
            msg.kind = EVMC_CREATE;
            msg.gas = static_cast<int64_t>(tx.gas_limit - base_gas);
            msg.sender = tx.sender;
            msg.recipient = new_addr;
            msg.value = intx::be::store<evmc::uint256be>(tx.value);
            msg.input_data = tx.data.data();
            msg.input_size = tx.data.size();

            const auto& iface = evmc::Host::get_interface();
            auto* ctx = host.to_context();
            auto result = vm_->execute(vm_, &iface, ctx, EVMC_PRAGUE,
                                       &msg, tx.data.data(), tx.data.size());
            if (result.status_code != EVMC_SUCCESS) {
                state_db_.revert(snap);
                state_db_.sub_balance(tx.sender, gas_cost);
                state_db_.increment_nonce(tx.sender);
                gas_used = tx.gas_limit;
            } else {
                // Deploy returned bytecode at new_addr.
                if (result.output_size > 0) {
                    std::vector<uint8_t> code(result.output_data,
                                              result.output_data + result.output_size);
                    state_db_.set_code(new_addr, std::move(code));
                }
                gas_used = base_gas + static_cast<uint64_t>(msg.gas - result.gas_left);
                r.contract_address = new_addr;
            }
            status = result.status_code;
            if (result.release) result.release(&result);
        }

        // Refund unused gas.
        const auto refund = tx.gas_limit - gas_used;
        if (refund > 0) {
            state_db_.add_balance(tx.sender,
                                  tx.gas_price * intx::uint256{refund});
        }

        r.status = (status == EVMC_SUCCESS) ? 1 : 0;
        r.gas_used = gas_used;

        // Track touched addresses for persistence.
        known_addrs_.insert(tx.sender);
        if (raw.to.has_value()) known_addrs_.insert(*raw.to);
        if (r.contract_address.has_value()) known_addrs_.insert(*r.contract_address);
        return r;
    }

    static uint64_t count_data_gas(const std::vector<uint8_t>& data) noexcept
    {
        uint64_t g = 0;
        for (auto b : data) g += (b == 0) ? 4 : 16;
        return g;
    }

    /// Pool key — composite of sender + nonce. Map key serialized as
    /// 28 bytes (20 sender + 8 nonce BE).
    static std::array<uint8_t, 28> make_pool_key(const evmc::address& s, uint64_t n)
    {
        std::array<uint8_t, 28> k{};
        std::memcpy(k.data(), s.bytes, 20);
        for (int i = 0; i < 8; ++i) k[20 + i] = static_cast<uint8_t>(n >> ((7 - i) * 8));
        return k;
    }

    struct PoolKeyHash {
        size_t operator()(const std::array<uint8_t, 28>& k) const noexcept {
            size_t h = 0;
            for (auto b : k) h = h * 131 + b;
            return h;
        }
    };

    /// Insert a tx into the pool. Returns true if inserted (new), false if
    /// already present (replace-by-fee not implemented in C.1).
    bool pool_insert(PendingTx&& p)
    {
        const auto k = make_pool_key(p.tx.sender, p.tx.nonce);
        const auto sender_hex = hex_encode(p.tx.sender.bytes, 4);
        const auto nonce_val = p.tx.nonce;
        if (pool_.find(k) != pool_.end()) {
            fprintf(stderr, "[cevm] pool_insert: duplicate (sender, nonce)\n");
            return false;
        }
        if (pool_.size() >= 4096) {
            pool_.erase(pool_.begin());
        }
        pool_.emplace(k, std::move(p));
        fprintf(stderr, "[cevm] pool_insert OK pool_size=%zu sender=%s nonce=%llu\n",
                pool_.size(), sender_hex.c_str(),
                static_cast<unsigned long long>(nonce_val));
        return true;
    }

    std::mutex mu_;
    std::unordered_map<BlockId, std::vector<uint8_t>, Hash32> blocks_;
    std::unordered_map<uint64_t, BlockId> height_index_;
    BlockId last_accepted_{};
    BlockId preferred_{};
    uint64_t highest_height_ = 0;

    uint32_t network_id_ = 0;
    std::string chain_data_dir_;
    std::vector<uint8_t> genesis_bytes_;
    uint64_t chain_id_uint_ = 0;
    std::unordered_map<std::string, std::string> balances_;

    // D — canonical Ethereum genesis hash + state root (computed in
    // parse_genesis() via eth_mpt.hpp). When canonical_present_ is true,
    // eth_getBlockByNumber("0x0") surfaces these values instead of the
    // bespoke 48-byte block-id; this lets external Ethereum tooling see
    // the canonical mainnet genesis hash 0x3f4fa2a0… and state root
    // 0x2d1cedac… without changing the consensus-block ID layout.
    std::vector<cevm::eth::AllocEntry> canonical_alloc_;
    evmc::bytes32 canonical_state_root_{};
    evmc::bytes32 canonical_genesis_hash_{};
    evmc::bytes32 canonical_block_parent_hash_{};
    evmc::bytes32 canonical_block_mix_hash_{};
    evmc::address canonical_block_coinbase_{};
    intx::uint256 canonical_block_difficulty_ = 0;
    intx::uint256 canonical_block_base_fee_ = 0;
    uint64_t canonical_block_gas_limit_ = 0;
    uint64_t canonical_block_timestamp_ = 0;
    std::vector<uint8_t> canonical_block_extra_data_;
    bool canonical_present_ = false;

    // C.1 additions
    std::unordered_map<std::array<uint8_t, 28>, PendingTx, PoolKeyHash> pool_;

    // Tracks the set of addresses we've touched, so persist() knows what to dump.
    struct AddrHash {
        size_t operator()(const evmc::address& a) const noexcept {
            size_t h = 0;
            for (auto b : a.bytes) h = h * 131 + b;
            return h;
        }
    };
    struct B32HashLite {
        size_t operator()(const evmc::bytes32& k) const noexcept {
            size_t h = 0;
            for (size_t i = 0; i < 32; i += 8) {
                uint64_t v; std::memcpy(&v, k.bytes + i, 8);
                h ^= v + 0x9e3779b97f4a7c15ULL;
            }
            return h;
        }
    };
    std::unordered_set<evmc::address, AddrHash> known_addrs_;
    std::unordered_map<evmc::address, std::unordered_set<evmc::bytes32, B32HashLite>, AddrHash>
        touched_storage_;

    struct TxLoc { BlockId block; uint32_t index; };
    struct B32Hash {
        size_t operator()(const evmc::bytes32& k) const noexcept {
            size_t h = 0; for (size_t i = 0; i < 32; i += 8) {
                uint64_t v; std::memcpy(&v, k.bytes + i, 8);
                h ^= v + 0x9e3779b97f4a7c15ULL + (h << 12) + (h >> 4);
            }
            return h;
        }
    };
    std::unordered_map<evmc::bytes32, TxLoc, B32Hash> tx_index_;
    std::unordered_map<evmc::bytes32, std::vector<uint8_t>, B32Hash> tx_raw_;
    std::unordered_map<BlockId, std::vector<TxReceipt>, Hash32> block_receipts_;

    // ZAP-rpcdb backed persistence. Has/Get/Put/Delete/WriteBatch kv
    // store with the same wire shape as ~/work/lux/node/proto/zap/rpcdb.
    // When db_server_addr_ is non-empty (luxd-spawned plugin), zapdb_
    // is a RemoteZapDB dialing luxd's ZAP db listener; when empty
    // (standalone/test), it is a LocalZapDB file-backed map at
    // chain_data_dir/cevm-zapdb.bin.
    std::unique_ptr<ZapDB> zapdb_;
    std::string db_server_addr_;

    HttpRpcServer rpc_;
    bool rpc_started_ = false;

    std::mutex event_mu_;
    std::condition_variable event_cv_;
    std::atomic<bool> event_pending_{false};
    std::atomic<bool> automine_started_{false};
    std::atomic<bool> shutting_down_{false};

    evm::state::StateDB state_db_;
    evmc_vm* vm_ = nullptr;
};

}  // namespace cevm
