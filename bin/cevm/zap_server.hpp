// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <errno.h>
#include <unistd.h>

namespace cevm
{

enum class MsgType : uint8_t
{
    Initialize = 1,
    SetState = 2,
    Shutdown = 3,
    CreateHandlers = 4,
    NewHTTPHandler = 5,
    WaitForEvent = 6,
    Connected = 7,
    Disconnected = 8,
    BuildBlock = 9,
    ParseBlock = 10,
    GetBlock = 11,
    SetPreference = 12,
    Health = 13,
    Version = 14,
    Request = 15,
    RequestFailed = 16,
    Response = 17,
    Gossip = 18,
    Gather = 19,
    GetAncestors = 20,
    BatchedParseBlock = 21,
    GetBlockIDAtHeight = 22,
    StateSyncEnabled = 23,
    GetOngoingSyncStateSummary = 24,
    GetLastStateSummary = 25,
    ParseStateSummary = 26,
    GetStateSummary = 27,
    BlockVerify = 28,
    BlockAccept = 29,
    BlockReject = 30,
    StateSummaryAccept = 31,
};

constexpr uint8_t MSG_RESPONSE_FLAG = 0x80;
constexpr uint8_t MSG_ERROR_FLAG = 0x40;
constexpr uint32_t MAX_MESSAGE_SIZE = 16u * 1024u * 1024u;
constexpr size_t HEADER_SIZE = 5;

class Reader
{
public:
    Reader(const uint8_t* data, size_t len) : data_{data}, len_{len} {}

    size_t remaining() const { return len_ - pos_; }
    size_t pos() const { return pos_; }

    bool read_u8(uint8_t& v)
    {
        if (remaining() < 1) return false;
        v = data_[pos_++];
        return true;
    }

    bool read_bool(bool& v)
    {
        uint8_t b;
        if (!read_u8(b)) return false;
        v = (b != 0);
        return true;
    }

    bool read_u32(uint32_t& v)
    {
        if (remaining() < 4) return false;
        v = static_cast<uint32_t>(data_[pos_]) << 24 |
            static_cast<uint32_t>(data_[pos_ + 1]) << 16 |
            static_cast<uint32_t>(data_[pos_ + 2]) << 8 |
            static_cast<uint32_t>(data_[pos_ + 3]);
        pos_ += 4;
        return true;
    }

    bool read_u64(uint64_t& v)
    {
        if (remaining() < 8) return false;
        v = 0;
        for (size_t i = 0; i < 8; ++i)
            v = (v << 8) | data_[pos_ + i];
        pos_ += 8;
        return true;
    }

    bool read_i64(int64_t& v)
    {
        uint64_t u;
        if (!read_u64(u)) return false;
        v = static_cast<int64_t>(u);
        return true;
    }

    bool read_bytes(std::vector<uint8_t>& out)
    {
        uint32_t len;
        if (!read_u32(len)) return false;
        if (remaining() < len) return false;
        out.assign(data_ + pos_, data_ + pos_ + len);
        pos_ += len;
        return true;
    }

    bool read_string(std::string& out)
    {
        std::vector<uint8_t> b;
        if (!read_bytes(b)) return false;
        out.assign(b.begin(), b.end());
        return true;
    }

private:
    const uint8_t* data_;
    size_t len_;
    size_t pos_ = 0;
};

class Writer
{
public:
    Writer() { buf_.reserve(4096); }

    void write_u8(uint8_t v) { buf_.push_back(v); }
    void write_bool(bool v) { write_u8(v ? 1 : 0); }

    void write_u32(uint32_t v)
    {
        buf_.push_back(static_cast<uint8_t>(v >> 24));
        buf_.push_back(static_cast<uint8_t>(v >> 16));
        buf_.push_back(static_cast<uint8_t>(v >> 8));
        buf_.push_back(static_cast<uint8_t>(v));
    }

    void write_u64(uint64_t v)
    {
        for (int i = 7; i >= 0; --i)
            buf_.push_back(static_cast<uint8_t>(v >> (i * 8)));
    }

    void write_i64(int64_t v) { write_u64(static_cast<uint64_t>(v)); }

    void write_bytes(const uint8_t* data, size_t len)
    {
        write_u32(static_cast<uint32_t>(len));
        if (len > 0 && data != nullptr)
            buf_.insert(buf_.end(), data, data + len);
    }

    void write_bytes(const std::vector<uint8_t>& data)
    {
        write_bytes(data.data(), data.size());
    }

    void write_string(const std::string& s)
    {
        write_bytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }

    const uint8_t* data() const { return buf_.data(); }
    size_t size() const { return buf_.size(); }
    void clear() { buf_.clear(); }

private:
    std::vector<uint8_t> buf_;
};

inline bool read_exact(int fd, uint8_t* buf, size_t n)
{
    size_t total = 0;
    while (total < n)
    {
        auto r = ::read(fd, buf + total, n - total);
        if (r < 0)
        {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        total += static_cast<size_t>(r);
    }
    return true;
}

inline bool write_exact(int fd, const uint8_t* buf, size_t n)
{
    size_t total = 0;
    while (total < n)
    {
        auto w = ::write(fd, buf + total, n - total);
        if (w < 0)
        {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        total += static_cast<size_t>(w);
    }
    return true;
}

inline bool read_frame(int fd, uint8_t& msg_type, std::vector<uint8_t>& payload)
{
    uint8_t header[HEADER_SIZE];
    if (!read_exact(fd, header, HEADER_SIZE))
        return false;

    uint32_t length = static_cast<uint32_t>(header[0]) << 24 |
                      static_cast<uint32_t>(header[1]) << 16 |
                      static_cast<uint32_t>(header[2]) << 8 |
                      static_cast<uint32_t>(header[3]);
    msg_type = header[4];

    if (length > MAX_MESSAGE_SIZE)
        return false;

    payload.resize(length);
    if (length > 0 && !read_exact(fd, payload.data(), length))
        return false;

    return true;
}

inline bool write_frame_locked(int fd, std::mutex& wmu, uint8_t msg_type,
                                const uint8_t* payload, size_t len)
{
    std::lock_guard<std::mutex> lock(wmu);
    uint8_t header[HEADER_SIZE];
    auto plen = static_cast<uint32_t>(len);
    header[0] = static_cast<uint8_t>(plen >> 24);
    header[1] = static_cast<uint8_t>(plen >> 16);
    header[2] = static_cast<uint8_t>(plen >> 8);
    header[3] = static_cast<uint8_t>(plen);
    header[4] = msg_type;

    if (!write_exact(fd, header, HEADER_SIZE))
        return false;
    if (len > 0 && !write_exact(fd, payload, len))
        return false;
    return true;
}

class VmBackend
{
public:
    virtual ~VmBackend() = default;

    virtual bool initialize(Reader& r, Writer& w, std::string& err) = 0;
    virtual bool set_state(Reader& r, Writer& w, std::string& err) = 0;
    virtual bool shutdown(std::string& err) = 0;
    virtual bool build_block(Reader& r, Writer& w, std::string& err) = 0;
    virtual bool parse_block(Reader& r, Writer& w, std::string& err) = 0;
    virtual bool get_block(Reader& r, Writer& w, std::string& err) = 0;
    virtual bool block_verify(Reader& r, Writer& w, std::string& err) = 0;
    virtual bool block_accept(Reader& r, std::string& err) = 0;
    virtual bool block_reject(Reader& r, std::string& err) = 0;
    virtual bool set_preference(Reader& r, std::string& err) = 0;
    virtual bool health(Writer& w) = 0;
    virtual bool version(Writer& w) = 0;
    virtual bool create_handlers(Writer& w, std::string& err) = 0;
    virtual bool wait_for_event(Writer& w) = 0;
    virtual bool get_ancestors(Reader& r, Writer& w, std::string& err) = 0;
    virtual bool batched_parse_block(Reader& r, Writer& w, std::string& err) = 0;
    virtual bool get_block_id_at_height(Reader& r, Writer& w, std::string& err) = 0;
};

class ZapServer
{
public:
    static void serve(int fd, VmBackend& backend)
    {
        std::mutex wmu;
        std::atomic<bool> shutting_down{false};
        std::atomic<int> in_flight{0};

        for (;;)
        {
            uint8_t msg_type_byte;
            std::vector<uint8_t> payload;
            if (!read_frame(fd, msg_type_byte, payload))
            {
                shutting_down.store(true);
                break;
            }

            if (payload.size() < 4)
            {
                continue;
            }

            uint32_t req_id = static_cast<uint32_t>(payload[0]) << 24 |
                              static_cast<uint32_t>(payload[1]) << 16 |
                              static_cast<uint32_t>(payload[2]) << 8 |
                              static_cast<uint32_t>(payload[3]);

            std::vector<uint8_t> body(payload.begin() + 4, payload.end());
            uint8_t raw_type = msg_type_byte & ~MSG_RESPONSE_FLAG;

            in_flight.fetch_add(1);
            std::thread([fd, &wmu, &backend, &shutting_down, &in_flight,
                         req_id, raw_type, body = std::move(body)]() mutable
            {
                Writer resp;
                resp.write_u32(req_id);

                bool ok = false;
                bool is_shutdown = false;
                std::string err_str;
                Reader r(body.data(), body.size());

                switch (raw_type)
                {
                case static_cast<uint8_t>(MsgType::Initialize):
                    ok = backend.initialize(r, resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::SetState):
                    ok = backend.set_state(r, resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::Shutdown):
                    ok = backend.shutdown(err_str);
                    is_shutdown = true;
                    break;
                case static_cast<uint8_t>(MsgType::BuildBlock):
                    ok = backend.build_block(r, resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::ParseBlock):
                    ok = backend.parse_block(r, resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::GetBlock):
                    ok = backend.get_block(r, resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::SetPreference):
                    ok = backend.set_preference(r, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::Health):
                    ok = backend.health(resp);
                    break;
                case static_cast<uint8_t>(MsgType::Version):
                    ok = backend.version(resp);
                    break;
                case static_cast<uint8_t>(MsgType::CreateHandlers):
                    ok = backend.create_handlers(resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::NewHTTPHandler):
                    resp.write_string("");
                    ok = true;
                    break;
                case static_cast<uint8_t>(MsgType::WaitForEvent):
                    ok = backend.wait_for_event(resp);
                    break;
                case static_cast<uint8_t>(MsgType::BlockVerify):
                    ok = backend.block_verify(r, resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::BlockAccept):
                    ok = backend.block_accept(r, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::BlockReject):
                    ok = backend.block_reject(r, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::Connected):
                case static_cast<uint8_t>(MsgType::Disconnected):
                    ok = true;
                    break;
                case static_cast<uint8_t>(MsgType::GetAncestors):
                    ok = backend.get_ancestors(r, resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::BatchedParseBlock):
                    ok = backend.batched_parse_block(r, resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::GetBlockIDAtHeight):
                    ok = backend.get_block_id_at_height(r, resp, err_str);
                    break;
                case static_cast<uint8_t>(MsgType::StateSyncEnabled):
                    resp.write_bool(false);
                    resp.write_u8(0);
                    ok = true;
                    break;
                case static_cast<uint8_t>(MsgType::GetOngoingSyncStateSummary):
                case static_cast<uint8_t>(MsgType::GetLastStateSummary):
                case static_cast<uint8_t>(MsgType::ParseStateSummary):
                case static_cast<uint8_t>(MsgType::GetStateSummary):
                case static_cast<uint8_t>(MsgType::StateSummaryAccept):
                    err_str = "state sync not implemented";
                    ok = false;
                    break;
                case static_cast<uint8_t>(MsgType::Request):
                case static_cast<uint8_t>(MsgType::RequestFailed):
                case static_cast<uint8_t>(MsgType::Response):
                case static_cast<uint8_t>(MsgType::Gossip):
                case static_cast<uint8_t>(MsgType::Gather):
                    ok = true;
                    break;
                default:
                    ok = true;
                    break;
                }

                uint8_t resp_type;
                if (ok)
                {
                    resp_type = raw_type | MSG_RESPONSE_FLAG;
                    write_frame_locked(fd, wmu, resp_type, resp.data(), resp.size());
                }
                else
                {
                    resp_type = raw_type | MSG_RESPONSE_FLAG | MSG_ERROR_FLAG;
                    Writer err_resp;
                    err_resp.write_u32(req_id);
                    err_resp.write_bytes(reinterpret_cast<const uint8_t*>(err_str.data()),
                                          err_str.size());
                    write_frame_locked(fd, wmu, resp_type, err_resp.data(), err_resp.size());
                }

                in_flight.fetch_sub(1);
                if (is_shutdown)
                {
                    shutting_down.store(true);
                }
            }).detach();

            if (shutting_down.load())
            {
                break;
            }
        }

        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (in_flight.load() > 0 && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
};

}  // namespace cevm
