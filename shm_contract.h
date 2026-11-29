#pragma once
#include <atomic>
#include <cstdint>
#include <cstddef>

constexpr uint32_t IMAGE_WIDTH    = 1440;
constexpr uint32_t IMAGE_HEIGHT   = 1080;
constexpr uint32_t IMAGE_CHANNELS = 3;

constexpr size_t IMAGE_SIZE = 
    static_cast<size_t>(IMAGE_WIDTH) * static_cast<size_t>(IMAGE_HEIGHT) * static_cast<size_t>(IMAGE_CHANNELS);
constexpr size_t IMAGE_POOL_SIZE =IMAGE_SIZE*3;


struct ShmHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t created_ns;
    uint32_t image_width;
    uint32_t image_height;
    uint32_t image_channels;
};


struct FrameMeta {
    uint64_t frame_id;
    uint64_t timestamp_us;
    uint32_t width;
    uint32_t height;
    uint8_t buffer_id;
    uint8_t format;//0=RGB8
    float    gimbal_quat[4];   // w, x, y, z
};

struct ControlCmd {
    uint64_t frame_id;
    uint8_t mode;           //0_NO 1_AIM 2_AIM&&SHOOT
    float    target_yaw;
    float    target_pitch;
};

struct FrameTripleBuffer {
    std::atomic<uint8_t> state;
    uint8_t write_idx;
    uint8_t read_idx;
    FrameMeta slots[3];
};

struct ControlTripleBuffer {
    std::atomic<uint8_t> state;
    uint8_t write_idx;
    uint8_t read_idx;
    ControlCmd slots[3];
};

struct ShmMetaRegion {
    ShmHeader header;
    FrameTripleBuffer frame;
    ControlTripleBuffer control;
};

auto consume_frame(FrameTripleBuffer& buffer,FrameMeta& out)->bool
    {
        uint8_t expected=buffer.state.load(std::memory_order_acquire);
        if((expected & 0x80)==0)
        {
            return false;
        }
        uint8_t ready = expected & 0x3;
        uint8_t desired = buffer.read_idx;

        if(!buffer.state.compare_exchange_weak(
            expected,
            desired,
            std::memory_order_acq_rel,
            std::memory_order_acquire
        )){
            return false;
        }

        buffer.read_idx=ready;
        out=buffer.slots[ready];
        return true;
    }

    auto publish_control(ControlTripleBuffer& buffer,const ControlCmd& cmd)->void
    {
        uint8_t index = buffer.write_idx;
        buffer.slots[index] = cmd;

        uint8_t old = buffer.state.exchange(
            index | 0x80,
            std::memory_order_acq_rel);

        buffer.write_idx = old & 0x03;
        
    }

