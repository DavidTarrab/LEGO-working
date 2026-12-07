#include "LegoDreamController.h"
#include "TaskDetector.h"
#include "TaskScheduler.h"
#include "PerformanceDetector.h"
#include "HttpModule.h"
#include "Interfaces/IHttpResponse.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformProcess.h"
#include "HAL/PlatformTime.h"
#include "HAL/IConsoleManager.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

FLegoDreamController& FLegoDreamController::GetInstance()
{
    static FLegoDreamController* Controller = new FLegoDreamController();
    return *Controller;
}
bool FLegoDreamController::Start(const FString& RequestFile, TFunction<void(const FString&)> Update)
{
    if (bRunning) return false;
    FString Text, Session;
    TSharedPtr<FJsonObject> Bundle;
    if (!FFileHelper::LoadFileToString(Text, *RequestFile) ||
        !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Bundle) || !Bundle.IsValid() ||
        !Bundle->TryGetStringField(TEXT("endpoint"), Endpoint) || !Endpoint.StartsWith(TEXT("http://127.0.0.1:")) ||
        !Bundle->TryGetStringField(TEXT("game_admission_mapping"), Mapping) ||
        !Bundle->TryGetStringField(TEXT("output_file"), OutputFile) || !Bundle->HasTypedField<EJson::Object>(TEXT("request")) ||
        !FParse::Value(FCommandLine::Get(), TEXT("LegoGameAdmission="), Session) || Session != Mapping)
    {
        UE_LOG(LogTemp, Error, TEXT("Invalid Dream request bundle or mismatched game admission session"));
        return false;
    }
    const int Policy = Bundle->HasField(TEXT("policy")) ? Bundle->GetIntegerField(TEXT("policy")) : 0;
    if (Policy < 0 || Policy > 2) return false;
    const double FPS = Bundle->HasField(TEXT("fps")) ? Bundle->GetNumberField(TEXT("fps")) : 60;
    if (!FMath::IsFinite(FPS) || FPS <= 0) return false;
    Bundle->TryGetStringField(TEXT("original_dialogue"), Original);
    FTaskScheduler::GetInstance().SetOpPolicy(Policy);
    FPerformanceDetector::GetInstance().SetMaxFPS(FPS);
    if (auto* Cap = IConsoleManager::Get().FindConsoleVariable(TEXT("t.MaxFPS"))) Cap->Set(static_cast<float>(FPS));
    if (auto* VSync = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VSync"))) VSync->Set(0);
    FString Body;
    auto EditRequest = Bundle->GetObjectField(TEXT("request"));
    EditRequest->SetStringField(TEXT("game_admission_mapping"), Mapping);
    FJsonSerializer::Serialize(EditRequest.ToSharedRef(), TJsonWriterFactory<>::Create(&Body));
    OnUpdate = MoveTemp(Update);
    Started = FPlatformTime::Seconds();
    bRunning = true;
    Active = FHttpModule::Get().CreateRequest();
    Active->SetURL(Endpoint + TEXT("/completion"));
    Active->SetVerb(TEXT("POST"));
    Active->SetHeader(TEXT("Content-Type"), TEXT("application/json"));
    Active->SetContentAsString(Body);
    Active->SetTimeout(120);
    Active->OnProcessRequestComplete().BindLambda([this](FHttpRequestPtr, FHttpResponsePtr Response, bool Connected)
    {
        if (!bRunning) return;
        auto Record = MakeShared<FJsonObject>();
        Record->SetNumberField(TEXT("game_pid"), FPlatformProcess::GetCurrentProcessId());
        Record->SetNumberField(TEXT("controller_wall_ms"), 1000 * (FPlatformTime::Seconds() - Started));
        Record->SetStringField(TEXT("game_admission_mapping"), Mapping);
        Record->SetNumberField(TEXT("http_status"), Response.IsValid() ? Response->GetResponseCode() : 0);
        FString Result = TEXT("Dialogue edit failed. See saved response.");
        bool Success = false;
        TSharedPtr<FJsonObject> Reply;
        if (Connected && Response.IsValid() &&
            FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Response->GetContentAsString()), Reply) && Reply.IsValid())
        {
            Record->SetObjectField(TEXT("response"), Reply);
            if (Response->GetResponseCode() == 200 && Reply->HasTypedField<EJson::Object>(TEXT("diffusion")))
            {
                auto Diffusion = Reply->GetObjectField(TEXT("diffusion"));
                if (Diffusion->HasTypedField<EJson::Object>(TEXT("game_admission")))
                {
                    auto Admission = Diffusion->GetObjectField(TEXT("game_admission"));
                    Success = Admission->GetBoolField(TEXT("enabled")) && Admission->GetStringField(TEXT("mapping")) == Mapping &&
                        Admission->GetNumberField(TEXT("owner_pid")) == FPlatformProcess::GetCurrentProcessId() &&
                        Admission->GetIntegerField(TEXT("admitted_forwards")) == Diffusion->GetIntegerField(TEXT("executed_forwards"));
                    if (Success) Result = Reply->GetStringField(TEXT("content"));
                    if (Result.TrimStartAndEnd().IsEmpty()) { Success = false; Result = TEXT("Model returned empty dialogue."); }
                }
            }
        }
        Record->SetBoolField(TEXT("success"), Success);
        FString Saved;
        FJsonSerializer::Serialize(Record, TJsonWriterFactory<>::Create(&Saved));
        IFileManager::Get().MakeDirectory(*FPaths::GetPath(OutputFile), true);
        FFileHelper::SaveStringToFile(Saved, *OutputFile);
        UE_LOG(LogTemp, Display, TEXT("LEGO Dream request completed: success=%d, %.2fms"), Success, 1000 * (FPlatformTime::Seconds() - Started));
        bRunning = false;
        Active.Reset();
        if (OnUpdate) OnUpdate(FString::Printf(TEXT("Original: %s\nEdited: %s"), *Original, *Result));
    });
    if (!Active->ProcessRequest()) { bRunning = false; Active.Reset(); return false; }
    return true;
}
void FLegoDreamController::Stop()
{
    if (!bRunning) return;
    bRunning = false;
    if (Active.IsValid()) { Active->OnProcessRequestComplete().Unbind(); Active->CancelRequest(); Active.Reset(); }
    auto Stop = FHttpModule::Get().CreateRequest();
    Stop->SetURL(Endpoint + TEXT("/control")); Stop->SetVerb(TEXT("POST"));
    Stop->SetHeader(TEXT("Content-Type"), TEXT("application/json"));
    Stop->SetContentAsString(TEXT("{\"action\":\"stop\"}")); Stop->SetTimeout(5); Stop->ProcessRequest();
    OnUpdate = nullptr;
}
