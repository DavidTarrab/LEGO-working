#include "LegoDreamSubsystem.h"
#include "LegoDreamController.h"
#include "TaskDetector.h"
#include "Engine/World.h"
#include "Engine/Engine.h"
#include "HAL/PlatformTime.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

bool ULegoDreamSubsystem::ShouldCreateSubsystem(UObject* Outer) const
{
    const UWorld* World = Cast<UWorld>(Outer);
    FString File;
    return World && World->WorldType == EWorldType::Game &&
        FParse::Value(FCommandLine::Get(), TEXT("LegoDreamRequest="), File) && Super::ShouldCreateSubsystem(Outer);
}
void ULegoDreamSubsystem::Initialize(FSubsystemCollectionBase& Collection)
{
    Super::Initialize(Collection);
    FParse::Value(FCommandLine::Get(), TEXT("LegoDreamRequest="), RequestFile);
}
TStatId ULegoDreamSubsystem::GetStatId() const
{
    RETURN_QUICK_DECLARE_CYCLE_STAT(ULegoDreamSubsystem, STATGROUP_Tickables);
}
void ULegoDreamSubsystem::Tick(float DeltaTime)
{
    Super::Tick(DeltaTime);
    if (!GetWorld() || !GetWorld()->HasBegunPlay()) return;
    const double Now = FPlatformTime::Seconds();
    if (WorldReady < 0) WorldReady = Now;
    if (!bStarted && Now - WorldReady >= 3)
    {
        bStarted = true;
        if (!FLegoDreamController::GetInstance().Start(RequestFile, [](const FString& Text)
        {
            if (GEngine) GEngine->AddOnScreenDebugMessage(7741, 60, FColor::White, Text);
        }))
        {
            UE_LOG(LogTemp, Error, TEXT("LEGO Dream dialogue event could not start"));
            if (FParse::Param(FCommandLine::Get(), TEXT("LegoQuitAfterRun"))) FPlatformMisc::RequestExit(false);
        }
    }
    if (bStarted && !FLegoDreamController::GetInstance().IsRunning())
    {
        if (Finished < 0) Finished = Now;
        if (Now - Finished > 2 && FParse::Param(FCommandLine::Get(), TEXT("LegoQuitAfterRun"))) FPlatformMisc::RequestExit(false);
    }
}
void ULegoDreamSubsystem::Deinitialize()
{
    FLegoDreamController::GetInstance().Stop();
    FTaskDetector::GetInstance().CloseGameAdmission();
    Super::Deinitialize();
}
