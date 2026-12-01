#include "LegoCaptureSubsystem.h"
#include "Modules/ModuleManager.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "Engine/World.h"
#include "Engine/GameViewportClient.h"
#include "UnrealClient.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/GameStateBase.h"
#include "GameFramework/GameModeBase.h"
#include "HAL/PlatformProcess.h"
#include "HAL/PlatformTime.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/DateTime.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonSerializer.h"
#include "UObject/UnrealType.h"
#if PLATFORM_WINDOWS
#include "Windows/WindowsHWrapper.h"
#endif

IMPLEMENT_MODULE(FDefaultModuleImpl, LegoBenchmark)

namespace
{
bool VisibleForeground()
{
#if PLATFORM_WINDOWS
    const HWND Window = ::GetForegroundWindow();
    DWORD Process = 0;
    if (!Window || !::IsWindowVisible(Window) || ::IsIconic(Window)) return false;
    ::GetWindowThreadProcessId(Window, &Process);
    return Process == FPlatformProcess::GetCurrentProcessId();
#else
    return false;
#endif
}
void WriteJson(const FString& Path, const TSharedRef<FJsonObject>& Object)
{
    FString Text;
    const auto Writer = TJsonWriterFactory<>::Create(&Text);
    if (FJsonSerializer::Serialize(Object, Writer)) FFileHelper::SaveStringToFile(Text, *Path);
}
void SetFloat(UObject* Object, const FName Name, float Value)
{
    if (Object) if (auto* P = FindFProperty<FFloatProperty>(Object->GetClass(), Name)) P->SetPropertyValue_InContainer(Object, Value);
}
}

bool ULegoCaptureSubsystem::ShouldCreateSubsystem(UObject* Outer) const
{
    const UWorld* World = Cast<UWorld>(Outer);
    return World && World->WorldType == EWorldType::Game &&
        FParse::Param(FCommandLine::Get(), TEXT("LegoRenderOnly")) && Super::ShouldCreateSubsystem(Outer);
}
void ULegoCaptureSubsystem::Initialize(FSubsystemCollectionBase& Collection)
{
    Super::Initialize(Collection);
    const TCHAR* Cmd = FCommandLine::Get();
    Output = FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("LEGO/render"));
    FParse::Value(Cmd, TEXT("LegoRenderOutput="), Output);
    Output = FPaths::ConvertRelativePathToFull(Output);
    IFileManager::Get().MakeDirectory(*Output, true);
    FParse::Value(Cmd, TEXT("LegoSeconds="), Duration);
    FParse::Value(Cmd, TEXT("LegoWarmup="), Warmup);
    FParse::Value(Cmd, TEXT("LegoFocusTimeout="), FocusTimeout);
    FParse::Value(Cmd, TEXT("LegoFPS="), TargetFPS);
    FParse::Value(Cmd, TEXT("LegoSeed="), Seed);
    FParse::Value(Cmd, TEXT("LegoCameraYawRate="), YawRate);
    FParse::Value(Cmd, TEXT("LegoTimeOfDay="), Hour);
    FParse::Value(Cmd, TEXT("LegoScreenPercentage="), ScreenPercentage);
    Duration = FMath::Clamp(Duration, 1.f, 86400.f);
    Warmup = FMath::Clamp(Warmup, 5.f, 120.f);
    FocusTimeout = FMath::Clamp(FocusTimeout, 3.f, 300.f);
    FMath::RandInit(Seed);
    if (auto* C = IConsoleManager::Get().FindConsoleVariable(TEXT("t.MaxFPS"))) C->Set(FMath::Max(0.f, TargetFPS));
    if (auto* C = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VSync"))) C->Set(0);
    if (auto* C = IConsoleManager::Get().FindConsoleVariable(TEXT("r.ScreenPercentage"))) C->Set(FMath::Clamp(ScreenPercentage, 50.f, 200.f), ECVF_SetByCode);
    SaveReadiness(TEXT("waiting-for-world"));
}
TStatId ULegoCaptureSubsystem::GetStatId() const
{
    RETURN_QUICK_DECLARE_CYCLE_STAT(ULegoCaptureSubsystem, STATGROUP_Tickables);
}
void ULegoCaptureSubsystem::HoldGameState()
{
    // Explicit benchmark modifications: fixed clock and invulnerable player.
    if (auto* State = GetWorld()->GetGameState())
    {
        if (auto* P = FindFProperty<FIntProperty>(State->GetClass(), TEXT("ElapsedGameMinutes")))
            P->SetPropertyValue_InContainer(State, FMath::RoundToInt(Hour * 60));
        SetFloat(State, TEXT("TimeScale"), 0);
    }
    if (auto* PC = GetWorld()->GetFirstPlayerController())
    {
        if (!PC->IsMoveInputIgnored()) PC->SetIgnoreMoveInput(true);
        if (!PC->IsLookInputIgnored()) PC->SetIgnoreLookInput(true);
        if (auto* Pawn = PC->GetPawn())
        {
            Pawn->SetCanBeDamaged(false);
            SetFloat(Pawn, TEXT("Health"), 100);
        }
        if (Camera) PC->SetViewTarget(Camera);
    }
}
void ULegoCaptureSubsystem::Tick(float DeltaTime)
{
    Super::Tick(DeltaTime);
    if (bFinished || !GetWorld() || !GetWorld()->HasBegunPlay()) return;
    const double Now = FPlatformTime::Seconds();
    if (WorldReadyAt < 0) { WorldReadyAt = Now; SaveReadiness(TEXT("scene-warmup")); }
    HoldGameState();
    if (Now - WorldReadyAt < Warmup) return;
    if (StartSeconds < 0 && Now - WorldReadyAt > Warmup + FocusTimeout)
    {
        bFinished = true;
        SaveReadiness(Camera ? TEXT("failed-focus-timeout") : TEXT("failed-no-player-camera"));
        FPlatformMisc::RequestExit(false);
        return;
    }
    if (!Camera)
    {
        auto* PC = GetWorld()->GetFirstPlayerController();
        if (!PC || !PC->GetPawn()) return;
        PC->GetPlayerViewPoint(CameraLocation, CameraRotation);
        Camera = GetWorld()->SpawnActor<ACameraActor>(CameraLocation, CameraRotation);
        if (!Camera) return;
        PC->SetViewTarget(Camera);
    }
    const bool Foreground = VisibleForeground();
    if (StartSeconds < 0)
    {
        if (Now - WorldReadyAt > Warmup + FocusTimeout)
        {
            bFinished = true;
            SaveReadiness(TEXT("failed-focus-timeout"));
            FPlatformMisc::RequestExit(false);
            return;
        }
        if (!Foreground) FocusedAt = -1;
        else if (FocusedAt < 0) FocusedAt = Now;
        if (FocusedAt < 0 || Now - FocusedAt < 2) { SaveReadiness(TEXT("waiting-for-stable-foreground")); return; }
        StartQPC = FPlatformTime::Cycles64();
        StartUtc = FDateTime::UtcNow().ToIso8601();
        StartSeconds = Now;
        bLastForeground = Foreground;
        SaveWindow(false);
        SaveReadiness(TEXT("measuring"));
    }
    if (!Foreground && bLastForeground) FocusLosses.Add(FPlatformTime::Cycles64());
    bLastForeground = Foreground;
    Camera->SetActorRotation(CameraRotation + FRotator(0, YawRate * (Now - StartSeconds), 0));
    if (Now - StartSeconds >= Duration)
    {
        SaveWindow(true);
        bFinished = true;
        SaveReadiness(TEXT("complete"));
        if (FParse::Param(FCommandLine::Get(), TEXT("LegoQuitAfterRun"))) FPlatformMisc::RequestExit(false);
    }
}
void ULegoCaptureSubsystem::SaveReadiness(const FString& State)
{
    auto Data = MakeShared<FJsonObject>();
    Data->SetStringField(TEXT("state"), State);
    Data->SetBoolField(TEXT("requires_stable_foreground"), true);
    Data->SetNumberField(TEXT("focus_lead_in_seconds"), 2);
    WriteJson(FPaths::Combine(Output, TEXT("readiness.json")), Data);
}
void ULegoCaptureSubsystem::SaveWindow(bool Complete)
{
    auto Data = MakeShared<FJsonObject>();
    Data->SetNumberField(TEXT("schema_version"), 3);
    Data->SetBoolField(TEXT("focus_visibility_checked"), PLATFORM_WINDOWS != 0);
    Data->SetBoolField(TEXT("focus_gate_satisfied"), true);
    Data->SetNumberField(TEXT("focus_lead_in_seconds"), 2);
    Data->SetStringField(TEXT("start_utc"), StartUtc);
    Data->SetStringField(TEXT("start_qpc_ticks"), FString::Printf(TEXT("%llu"), StartQPC));
    Data->SetNumberField(TEXT("qpc_frequency"), 1.0 / FPlatformTime::GetSecondsPerCycle64());
    Data->SetBoolField(TEXT("complete"), Complete);
    if (Complete) Data->SetStringField(TEXT("end_qpc_ticks"), FString::Printf(TEXT("%llu"), FPlatformTime::Cycles64()));
    TArray<TSharedPtr<FJsonValue>> Losses;
    for (uint64 Tick : FocusLosses) Losses.Add(MakeShared<FJsonValueString>(FString::Printf(TEXT("%llu"), Tick)));
    Data->SetArrayField(TEXT("focus_loss_qpc_ticks"), Losses);
    Data->SetStringField(TEXT("map"), GetWorld()->GetMapName());
    Data->SetStringField(TEXT("game_mode"), GetWorld()->GetAuthGameMode() ? GetWorld()->GetAuthGameMode()->GetClass()->GetPathName() : TEXT("none"));
    Data->SetNumberField(TEXT("seed"), Seed);
    Data->SetNumberField(TEXT("warmup_seconds"), Warmup);
    Data->SetNumberField(TEXT("time_of_day_hours_held"), Hour);
    Data->SetStringField(TEXT("camera_initial_location"), CameraLocation.ToString());
    Data->SetStringField(TEXT("camera_initial_rotation"), CameraRotation.ToString());
    Data->SetNumberField(TEXT("camera_yaw_degrees_per_second"), YawRate);
    Data->SetBoolField(TEXT("player_input_locked"), true);
    Data->SetBoolField(TEXT("player_health_held"), true);
    if (auto* C = IConsoleManager::Get().FindConsoleVariable(TEXT("r.ScreenPercentage")))
        Data->SetNumberField(TEXT("screen_percentage"), C->GetFloat());
    if (GetWorld()->GetGameViewport() && GetWorld()->GetGameViewport()->Viewport)
    {
        const FIntPoint Size = GetWorld()->GetGameViewport()->Viewport->GetSizeXY();
        Data->SetNumberField(TEXT("viewport_width"), Size.X);
        Data->SetNumberField(TEXT("viewport_height"), Size.Y);
    }
    int32 Actors = 0, Pawns = 0;
    for (TActorIterator<AActor> It(GetWorld()); It; ++It) ++Actors;
    for (TActorIterator<APawn> It(GetWorld()); It; ++It) ++Pawns;
    Data->SetNumberField(TEXT("actor_count_at_write"), Actors);
    Data->SetNumberField(TEXT("pawn_count_at_write"), Pawns);
    WriteJson(FPaths::Combine(Output, TEXT("measurement.json")), Data);
}
