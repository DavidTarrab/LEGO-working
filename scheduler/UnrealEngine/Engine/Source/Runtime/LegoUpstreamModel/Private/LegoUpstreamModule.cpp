#include "LegoUpstreamModel.h"
#include "LegoDreamController.h"
#include "Modules/ModuleManager.h"
class FLegoUpstreamModule : public FDefaultModuleImpl
{
    void ShutdownModule() override { FLegoDreamController::GetInstance().Stop(); FLegoUpstreamModel::GetInstance().Exit(); }
};
IMPLEMENT_MODULE(FLegoUpstreamModule, LegoUpstreamModel);
