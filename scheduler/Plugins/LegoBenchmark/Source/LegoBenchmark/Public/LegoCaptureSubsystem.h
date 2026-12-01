#pragma once
#include "CoreMinimal.h"
#include "Subsystems/WorldSubsystem.h"
#include "LegoCaptureSubsystem.generated.h"
class ACameraActor;

UCLASS()
class LEGOBENCHMARK_API ULegoCaptureSubsystem : public UTickableWorldSubsystem
{
    GENERATED_BODY()
public:
    virtual bool ShouldCreateSubsystem(UObject* Outer) const override;
    virtual void Initialize(FSubsystemCollectionBase& Collection) override;
    virtual void Tick(float DeltaTime) override;
    virtual TStatId GetStatId() const override;
private:
    void SaveReadiness(const FString& State);
    void SaveWindow(bool Complete);
    void HoldGameState();
    FString Output, StartUtc;
    double WorldReadyAt = -1, FocusedAt = -1, StartSeconds = -1;
    float Warmup = 20, Duration = 120, FocusTimeout = 120, TargetFPS = 60, YawRate = 0, Hour = 16, ScreenPercentage = 100;
    int32 Seed = 1;
    bool bFinished = false, bLastForeground = true;
    uint64 StartQPC = 0;
    TArray<uint64> FocusLosses;
    FVector CameraLocation = FVector::ZeroVector;
    FRotator CameraRotation = FRotator::ZeroRotator;
    UPROPERTY(Transient) ACameraActor* Camera = nullptr;
    float CameraFOV = 90;
};
