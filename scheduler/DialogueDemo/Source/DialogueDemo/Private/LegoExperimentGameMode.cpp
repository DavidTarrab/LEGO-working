#include "LegoExperimentGameMode.h"
#include "LlamaDialogueWidget.h"
#include "LegoUpstreamModel.h"
#include "TaskDetector.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "HAL/PlatformTime.h"
#include "HAL/PlatformApplicationMisc.h"
#include "HAL/PlatformProcess.h"
#if PLATFORM_WINDOWS
#include "Windows/WindowsHWrapper.h"
#endif
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/DateTime.h"
#include "GameFramework/Pawn.h"
#include "Engine/World.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "TimerManager.h"
#include "UObject/ConstructorHelpers.h"

namespace
{
bool IsGameForegroundAndVisible()
{
#if PLATFORM_WINDOWS
    const HWND Window = ::GetForegroundWindow();
    if (!Window || !::IsWindowVisible(Window) || ::IsIconic(Window)) return false;
    DWORD Process = 0;
    ::GetWindowThreadProcessId(Window, &Process);
    return Process == FPlatformProcess::GetCurrentProcessId();
#else
    return FPlatformApplicationMisc::IsThisApplicationForeground();
#endif
}
}

ALegoExperimentGameMode::ALegoExperimentGameMode()
{
    PrimaryActorTick.bCanEverTick = true;
    static ConstructorHelpers::FClassFinder<APawn> Pawn(TEXT("/Game/ThirdPersonBP/Blueprints/ThirdPersonCharacter"));
    if (Pawn.Class) DefaultPawnClass = Pawn.Class;
}
void ALegoExperimentGameMode::BeginPlay()
{
    Super::BeginPlay();
    bQuitAfterRun = FParse::Param(FCommandLine::Get(), TEXT("LegoQuitAfterRun"));
    if (FParse::Param(FCommandLine::Get(), TEXT("LegoRenderOnly")))
    {
        bRequireStableFocus = FParse::Param(FCommandLine::Get(), TEXT("LegoRequireStableFocus"));
        float ParsedLeadIn = FocusLeadInSeconds, ParsedTimeout = FocusTimeoutSeconds;
        FParse::Value(FCommandLine::Get(), TEXT("LegoFocusLeadIn="), ParsedLeadIn);
        FParse::Value(FCommandLine::Get(), TEXT("LegoFocusTimeout="), ParsedTimeout);
        FocusLeadInSeconds = ParsedLeadIn;
        FocusTimeoutSeconds = ParsedTimeout;
        FocusLeadInSeconds = FMath::Clamp(FocusLeadInSeconds, 2.0, 30.0);
        FocusTimeoutSeconds = FMath::Clamp(FocusTimeoutSeconds, FocusLeadInSeconds + 1, 300.0);
        RenderOutput = FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("LEGO/render"));
        FParse::Value(FCommandLine::Get(), TEXT("LegoRenderOutput="), RenderOutput);
        RenderOutput = FPaths::ConvertRelativePathToFull(RenderOutput);
        IFileManager::Get().MakeDirectory(*RenderOutput, true);
        FocusWaitStartSeconds = FPlatformTime::Seconds();
        SaveRenderReadiness(TEXT("scene-warmup"));
        float FPS = 60;
        FParse::Value(FCommandLine::Get(), TEXT("LegoFPS="), FPS);
        if (auto* Cap = IConsoleManager::Get().FindConsoleVariable(TEXT("t.MaxFPS"))) Cap->Set(FPS);
        if (auto* VSync = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VSync"))) VSync->Set(0);
        GetWorldTimerManager().SetTimer(StartTimer, this, &ALegoExperimentGameMode::BeginRenderWindow, 5.0f, false);
        return;
    }
    if (FParse::Param(FCommandLine::Get(), TEXT("LegoAutoStart")))
        GetWorldTimerManager().SetTimer(StartTimer, this, &ALegoExperimentGameMode::StartExperiment, 3.0f, false);
}
void ALegoExperimentGameMode::StartExperiment()
{
    Widget = CreateWidget<ULlamaDialogueWidget>(GetWorld(), ULlamaDialogueWidget::StaticClass());
    if (Widget) { Widget->AddToViewport(); Widget->GetNextPrompt(); Widget->LlamaInference(); }
    bExperimentStarted = Widget && Widget->IsInferenceRunning();
    if (!bExperimentStarted && bQuitAfterRun) FPlatformMisc::RequestExit(false);
}
void ALegoExperimentGameMode::Tick(float DeltaSeconds)
{
    Super::Tick(DeltaSeconds);
    if (bRenderWindowRunning)
    {
        const bool Foreground = IsGameForegroundAndVisible();
        if (!Foreground && bLastForeground) FocusLossQPCs.Add(FPlatformTime::Cycles64());
        bLastForeground = Foreground;
    }
    if (bExperimentStarted && bQuitAfterRun && Widget && !Widget->IsInferenceRunning())
    {
        bExperimentStarted = false;
        FPlatformMisc::RequestExit(false);
    }
}
void ALegoExperimentGameMode::BeginRenderWindow()
{
    const double Now = FPlatformTime::Seconds();
    if (bRequireStableFocus)
    {
        if (Now - FocusWaitStartSeconds > FocusTimeoutSeconds)
        {
            SaveRenderReadiness(TEXT("failed-focus-timeout"));
            if (bQuitAfterRun) FPlatformMisc::RequestExit(false);
            return;
        }
        if (!IsGameForegroundAndVisible()) FocusedSinceSeconds = -1;
        else if (FocusedSinceSeconds < 0) FocusedSinceSeconds = Now;
        if (FocusedSinceSeconds < 0 || Now - FocusedSinceSeconds < FocusLeadInSeconds)
        {
            SaveRenderReadiness(TEXT("waiting-for-stable-foreground"));
            GetWorldTimerManager().SetTimer(StartTimer, this, &ALegoExperimentGameMode::BeginRenderWindow, .05f, false);
            return;
        }
    }
    FocusLossQPCs.Reset();
    bLastForeground = IsGameForegroundAndVisible();
    RenderStartQPC = FPlatformTime::Cycles64();
    if (!bLastForeground) FocusLossQPCs.Add(RenderStartQPC);
    RenderStartUtc = FDateTime::UtcNow().ToIso8601();
    bRenderWindowRunning = true;
    SaveRenderReadiness(TEXT("measuring"));
    SaveRenderWindow(false);
    float Seconds = 120;
    FParse::Value(FCommandLine::Get(), TEXT("LegoSeconds="), Seconds);
    GetWorldTimerManager().SetTimer(EndTimer, this, &ALegoExperimentGameMode::EndRenderWindow, FMath::Clamp(Seconds, 1.0f, 86400.0f), false);
}
void ALegoExperimentGameMode::EndRenderWindow()
{
    bRenderWindowRunning = false;
    SaveRenderWindow(true);
    if (bQuitAfterRun) FPlatformMisc::RequestExit(false);
}
void ALegoExperimentGameMode::SaveRenderWindow(bool Complete)
{
    auto Data = MakeShared<FJsonObject>();
    Data->SetNumberField(TEXT("schema_version"), 3);
    Data->SetBoolField(TEXT("focus_visibility_checked"), PLATFORM_WINDOWS != 0);
    Data->SetStringField(TEXT("start_utc"), RenderStartUtc);
    Data->SetBoolField(TEXT("focus_gate_satisfied"), bRequireStableFocus && FocusedSinceSeconds >= 0);
    Data->SetNumberField(TEXT("focus_lead_in_seconds"), FocusLeadInSeconds);
    TArray<TSharedPtr<FJsonValue>> Losses;
    for (uint64 Tick : FocusLossQPCs) Losses.Add(MakeShared<FJsonValueString>(FString::Printf(TEXT("%llu"), Tick)));
    Data->SetArrayField(TEXT("focus_loss_qpc_ticks"), Losses);
    Data->SetStringField(TEXT("start_qpc_ticks"), FString::Printf(TEXT("%llu"), RenderStartQPC));
    Data->SetNumberField(TEXT("qpc_frequency"), 1.0 / FPlatformTime::GetSecondsPerCycle64());
    Data->SetBoolField(TEXT("complete"), Complete);
    if (Complete) Data->SetStringField(TEXT("end_qpc_ticks"), FString::Printf(TEXT("%llu"), FPlatformTime::Cycles64()));
    FString Text;
    auto Writer = TJsonWriterFactory<>::Create(&Text);
    if (FJsonSerializer::Serialize(Data, Writer)) FFileHelper::SaveStringToFile(Text, *FPaths::Combine(RenderOutput, TEXT("measurement.json")));
}
void ALegoExperimentGameMode::SaveRenderReadiness(const FString& State)
{
    auto Data = MakeShared<FJsonObject>();
    Data->SetStringField(TEXT("state"), State);
    Data->SetBoolField(TEXT("requires_stable_foreground"), bRequireStableFocus);
    Data->SetNumberField(TEXT("focus_lead_in_seconds"), FocusLeadInSeconds);
    Data->SetNumberField(TEXT("wait_elapsed_seconds"), FPlatformTime::Seconds() - FocusWaitStartSeconds);
    FString Text;
    auto Writer = TJsonWriterFactory<>::Create(&Text);
    if (FJsonSerializer::Serialize(Data, Writer)) FFileHelper::SaveStringToFile(Text, *FPaths::Combine(RenderOutput, TEXT("readiness.json")));
}
void ALegoExperimentGameMode::EndPlay(const EEndPlayReason::Type Reason)
{
    GetWorldTimerManager().ClearTimer(StartTimer);
    GetWorldTimerManager().ClearTimer(EndTimer);
    if (Widget) { Widget->StopInference(); Widget->RemoveFromParent(); Widget = nullptr; }
    FTaskDetector::GetInstance().CloseGameAdmission();
    Super::EndPlay(Reason);
}
