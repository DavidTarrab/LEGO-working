#pragma once
#include "CoreMinimal.h"
#include "Subsystems/WorldSubsystem.h"
#include "LegoDreamSubsystem.generated.h"

// Optional fixed-budget dialogue event in the existing survival workload.
UCLASS()
class LEGOBENCHMARK_API ULegoDreamSubsystem : public UTickableWorldSubsystem
{
    GENERATED_BODY()
public:
    virtual bool ShouldCreateSubsystem(UObject* Outer) const override;
    virtual void Initialize(FSubsystemCollectionBase& Collection) override;
    virtual void Deinitialize() override;
    virtual void Tick(float DeltaTime) override;
    virtual TStatId GetStatId() const override;
private:
    FString RequestFile;
    double WorldReady = -1, Finished = -1;
    bool bStarted = false;
};
