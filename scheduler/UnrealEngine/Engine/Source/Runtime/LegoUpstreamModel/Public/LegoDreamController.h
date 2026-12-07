#pragma once
#include "CoreMinimal.h"
#include "Interfaces/IHttpRequest.h"

// One dialogue edit at a time; the model remains in its separate native worker.
class LEGOUPSTREAMMODEL_API FLegoDreamController
{
public:
    static FLegoDreamController& GetInstance();
    bool Start(const FString& RequestFile, TFunction<void(const FString&)> Update);
    void Stop();
    bool IsRunning() const { return bRunning; }
private:
    TSharedPtr<IHttpRequest, ESPMode::ThreadSafe> Active;
    FString Endpoint, Mapping, OutputFile, Original;
    TFunction<void(const FString&)> OnUpdate;
    bool bRunning = false;
    double Started = 0;
};
