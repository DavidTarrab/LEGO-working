#pragma once
#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "LegoExperimentGameMode.generated.h"
class ULlamaDialogueWidget;

UCLASS()
class DIALOGUEDEMO_API ALegoExperimentGameMode : public AGameModeBase
{
    GENERATED_BODY()
public:
    ALegoExperimentGameMode();
    virtual void Tick(float DeltaSeconds) override;
protected:
    virtual void BeginPlay() override;
    virtual void EndPlay(const EEndPlayReason::Type Reason) override;
private:
    void StartExperiment();
    void BeginRenderWindow();
    void EndRenderWindow();
    void SaveRenderWindow(bool Complete);
    void SaveRenderReadiness(const FString& State);
    FTimerHandle StartTimer;
    FTimerHandle EndTimer;
    bool bExperimentStarted = false, bQuitAfterRun = false;
    uint64 RenderStartQPC = 0;
    FString RenderOutput;
    FString RenderStartUtc;
    bool bRequireStableFocus = false, bRenderWindowRunning = false, bLastForeground = true;
    double FocusWaitStartSeconds = 0, FocusedSinceSeconds = -1, FocusLeadInSeconds = 2, FocusTimeoutSeconds = 120;
    TArray<uint64> FocusLossQPCs;
    UPROPERTY() ULlamaDialogueWidget* Widget = nullptr;
};
