#pragma once
#include <cstdint>

// Per-game, same-machine snapshot. A wakeup is not an exclusive GPU grant.
struct alignas(8) FLegoGameAdmissionState
{
    uint32_t Magic, Version;
    int32_t Sequence;
    uint32_t OwnerPID;
    uint64_t HeartbeatQPC, QPCFrequency, Frames, GPUSubmissions;
    int32_t Flags, Policy, GPUPending, RHIPending;
    uint32_t Ready, Reserved;
};
static_assert(sizeof(FLegoGameAdmissionState) == 72, "Game admission ABI changed");
enum { LegoGameAdmissionMagic = 0x4c474131, LegoGameAdmissionVersion = 1,
       LegoGameAlive = 1, LegoGameInFrame = 2, LegoGameGPUActive = 4, LegoGameRHIActive = 8 };
