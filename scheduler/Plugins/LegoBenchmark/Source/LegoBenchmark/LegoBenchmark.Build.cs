using UnrealBuildTool;
public class LegoBenchmark : ModuleRules
{
    public LegoBenchmark(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine" });
        PrivateDependencyModuleNames.AddRange(new string[] { "ApplicationCore", "Json" });
        if (Target.bBuildEditor)
        {
            PrivateDependencyModuleNames.Add("NavigationSystem");
        }
    }
}
