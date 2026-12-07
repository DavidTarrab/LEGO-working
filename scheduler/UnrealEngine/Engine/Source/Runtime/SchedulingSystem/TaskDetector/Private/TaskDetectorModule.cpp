#include "Modules/ModuleManager.h"
#include "TaskDetector.h"
class FLegoTaskDetectorModule : public FDefaultModuleImpl
{
    void ShutdownModule() override { FTaskDetector::GetInstance().CloseGameAdmission(); }
};
IMPLEMENT_MODULE(FLegoTaskDetectorModule, TaskDetector);
