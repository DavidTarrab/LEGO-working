#include "..\Public\TaskDetector.h"
#include "HAL/RunnableThread.h"
#include "LegoGameAdmissionState.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Windows/WindowsHWrapper.h"

namespace {
std::mutex GameStateMutex;
HANDLE GameMapping = nullptr, GameWake = nullptr;
FLegoGameAdmissionState* GameState = nullptr;
int GamePolicy = 0;
}

DECLARE_STATS_GROUP(TEXT("Rendering"), STATGROUP_LLAMA, STATCAT_Advanced);
DECLARE_CYCLE_STAT_EXTERN(TEXT("Rendering Task time"), STAT_Rendering, STATGROUP_LLAMA, );
DEFINE_STAT(STAT_Rendering);

uint32 FRenderTaskDetector::Run()
{
	return 0;
}

FTaskDetector::FTaskDetector()
	: Detector(nullptr)
	, WaitForRenderingCompletionTaskCount(0)
	, bRHITaskIsRunning(false)
	, bRenderingTaskIsRunning(false)
	, bIsInFrameRendering(false)
	, bIsInInferring(false)
    , bIsPrefilling(false)
    , bActionIsRunning(false)
    , bTotalInferenceIsRunning(false)
	, bFirstDrawTask(true)
	, bIsInGraphComputing(false)
	, NodeCount(0)
	, ScheduledCount(0)
    , ActionCount(0)
{
	Detector = nullptr;

    FString Name;
    if (FParse::Value(FCommandLine::Get(), TEXT("LegoGameAdmission="), Name))
    {
        if (!Name.StartsWith(TEXT("Local\\LEGO-Dream-")) || Name.Len() > 128)
        {
            UE_LOG(LogTemp, Error, TEXT("Invalid LEGO Dream admission session name"));
            return;
        }
        FParse::Value(FCommandLine::Get(), TEXT("LegoDreamPolicy="), GamePolicy);
        if (GamePolicy < 0 || GamePolicy > 2) GamePolicy = 0;
        GameMapping = ::CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(FLegoGameAdmissionState), *Name);
        if (!GameMapping || ::GetLastError() == ERROR_ALREADY_EXISTS)
        {
            if (GameMapping) ::CloseHandle(GameMapping);
            GameMapping = nullptr;
            UE_LOG(LogTemp, Error, TEXT("Cannot create unique LEGO Dream admission mapping"));
            return;
        }
        GameState = static_cast<FLegoGameAdmissionState*>(::MapViewOfFile(GameMapping, FILE_MAP_WRITE, 0, 0, sizeof(FLegoGameAdmissionState)));
        GameWake = ::CreateEventW(nullptr, false, false, *(Name + TEXT("-wake")));
        if (!GameState || !GameWake) { CloseGameAdmission(); return; }
        FMemory::Memzero(GameState, sizeof(*GameState));
        GameState->Magic = LegoGameAdmissionMagic;
        GameState->Version = LegoGameAdmissionVersion;
        GameState->OwnerPID = ::GetCurrentProcessId();
        LARGE_INTEGER Frequency; ::QueryPerformanceFrequency(&Frequency);
        GameState->QPCFrequency = Frequency.QuadPart;
        PublishGameState();
        UE_LOG(LogTemp, Display, TEXT("LEGO Dream admission publisher ready: %s, policy=%d"), *Name, GamePolicy);
    }
	//FRunnableThread::Create(Detector, TEXT("RenderingTask"), 0, TPri_Normal);
}

FTaskDetector& FTaskDetector::GetInstance()
{
	static FTaskDetector Instance;
	return Instance;
}

bool FTaskDetector::GetRenderingTaskIsRunning()
{
	return bRenderingTaskIsRunning || PendingGPUWork.GetValue() > 0;
}

TAtomic<bool>& FTaskDetector::GetIsInFrameRendering()
{
	return bIsInFrameRendering;
}

TAtomic<bool>& FTaskDetector::GetIsInInferring()
{
	return bIsInInferring;
}

TAtomic<bool>& FTaskDetector::GetRHITaskIsRunning()
{
	return bRHITaskIsRunning;
}

TAtomic<bool>& FTaskDetector::GetIsPrefilling()
{
	return bIsPrefilling;
}

TAtomic<bool>& FTaskDetector::GetActionIsRunning()
{
	return bActionIsRunning;
}

TAtomic<bool>& FTaskDetector::GetTotalInferenceIsRunning()
{
	return bTotalInferenceIsRunning;
}

TAtomic<bool>& FTaskDetector::GetFirstDrawTask()
{
	return bFirstDrawTask;
}

void FTaskDetector::SetFirstDrawTask(const bool State)
{
	bFirstDrawTask = State;
}


void FTaskDetector::SetTotalInferenceIsRunning(const bool State)
{
	bTotalInferenceIsRunning = State;
}



void FTaskDetector::SetRenderingTaskIsRunning(const bool State)
{
	bRenderingTaskIsRunning = State;
    AdmissionSignal.Notify();
    PublishGameState();
}

void FTaskDetector::SetIsInFrameRendering(const bool State)
{
	if (State) TotalFrames.Increment();
	bIsInFrameRendering = State;
    AdmissionSignal.Notify();
    PublishGameState();
}

void FTaskDetector::SetIsInInferring(const bool State)
{
	bIsInInferring = State;
}

void FTaskDetector::SetRHITaskIsRunning(const bool State)
{
	bRHITaskIsRunning = State;
    AdmissionSignal.Notify();
    PublishGameState();
}

void FTaskDetector::SetIsPrefilling(const bool State)
{
	bIsPrefilling = State;
}


void FTaskDetector::SetActionIsRunning(const bool State)
{
	bActionIsRunning = State;
}

void FTaskDetector::SetNodeCount(const int State)
{
	NodeCount = State;
}

TAtomic<int>& FTaskDetector::GetNodeCount()
{
	return NodeCount;
}

void FTaskDetector::SetScheduledCount(const int State)
{
	ScheduledCount = State;
}

TAtomic<int>& FTaskDetector::GetScheduledCount()
{
	return ScheduledCount;
}

TAtomic<bool>& FTaskDetector::GetIsInGraphComputing()
{
	return bIsInGraphComputing;
}

void FTaskDetector::SetIsInGraphComputing(const bool State)
{
	bIsInGraphComputing = State;
}

TAtomic<int>& FTaskDetector::GetActionCount()
{
	return ActionCount;
}

void FTaskDetector::SetActionCount(const int State)
{
	ActionCount = State;
}

void FTaskDetector::PublishGameState()
{
    std::lock_guard<std::mutex> Lock(GameStateMutex);
    if (!GameState) return;
    FPlatformAtomics::InterlockedIncrement(&GameState->Sequence);
    LARGE_INTEGER Now; ::QueryPerformanceCounter(&Now);
    GameState->HeartbeatQPC = Now.QuadPart;
    GameState->Frames = TotalFrames.GetValue();
    GameState->GPUSubmissions = TotalGPUWork.GetValue();
    GameState->GPUPending = PendingGPUWork.GetValue();
    GameState->RHIPending = PendingRHIWork.GetValue();
    GameState->Flags = LegoGameAlive | (bIsInFrameRendering.Load() ? LegoGameInFrame : 0) |
        (GetRenderingTaskIsRunning() ? LegoGameGPUActive : 0) | (IsRHIWorkPending() ? LegoGameRHIActive : 0);
    GameState->Policy = GamePolicy;
    GameState->Ready = 1;
    FPlatformAtomics::InterlockedIncrement(&GameState->Sequence);
    ::SetEvent(GameWake);
}
void FTaskDetector::SetGameAdmissionPolicy(int Policy)
{
    {
        std::lock_guard<std::mutex> Lock(GameStateMutex);
        GamePolicy = Policy;
    }
    PublishGameState();
}
void FTaskDetector::CloseGameAdmission()
{
    std::lock_guard<std::mutex> Lock(GameStateMutex);
    if (GameState)
    {
        FPlatformAtomics::InterlockedIncrement(&GameState->Sequence);
        GameState->Flags = 0; GameState->Ready = 0;
        FPlatformAtomics::InterlockedIncrement(&GameState->Sequence);
        if (GameWake) ::SetEvent(GameWake);
        ::UnmapViewOfFile(GameState); GameState = nullptr;
    }
    if (GameWake) { ::CloseHandle(GameWake); GameWake = nullptr; }
    if (GameMapping) { ::CloseHandle(GameMapping); GameMapping = nullptr; }
}
































