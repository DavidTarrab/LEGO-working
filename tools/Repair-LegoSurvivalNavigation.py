"""UE4 PythonScript commandlet: retain four foliage navigation objects in client cooks.

Only run against a prepared private SurvivalBenchmark project. Set
LEGO_NAV_REPAIR_OUTPUT to a NEW private evidence directory, and enable the
PythonScriptPlugin for this commandlet. Saving uses UnrealEd's built-in API.
Backups, exact input/output hashes and terminal status are mandatory. This repairs
client stripping, not navigation geometry or the map's baked navigation mesh.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil

import unreal


ASSETS = (
    'Environment/Foliage/HillTree_Tall_02/HillTree_Tall_02',
    'Environment/Foliage/HillTree_01/HillTree_02',
    'Environment/Foliage/HillTreeBush_01/SM_HillTree_Bush_002',
    'Environment/Foliage/HillTreeBush_01/SM_HillTree_Bush_001',
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    project = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())).resolve()
    output = Path(os.environ['LEGO_NAV_REPAIR_OUTPUT']).resolve()
    manifest = json.loads((project / 'lego-source.json').read_text(encoding='utf-8-sig'))
    if manifest['source_repository'] != 'https://github.com/tomlooman/EpicSurvivalGame' or manifest['source_revision'] != '3532ed5dd0720d8c9f0f7751b0f5cd4d81e4ecd6':
        raise ValueError('Require the reviewed prepared survival sample; do not modify arbitrary assets')
    output.mkdir(parents=True, exist_ok=False)
    status = {'success': None, 'kind': 'retain-existing-foliage-navigation-in-client-cook',
              'script_sha256': sha(Path(__file__)), 'assets': [], 'project': str(project)}
    pending = []
    try:
        unreal.get_default_object(unreal.load_class(None, '/Script/NavigationSystem.NavCollision'))
        for relative in ASSETS:
            file = project / 'Content' / (relative + '.uasset')
            mesh = unreal.load_asset('/Game/' + relative)
            if mesh is None or mesh.get_editor_property('has_navigation_data') is not True:
                raise ValueError('Missing reviewed navigation-enabled mesh: ' + relative)
            nav = mesh.get_editor_property('nav_collision')
            if nav is None or nav.get_class().get_path_name() != '/Script/NavigationSystem.NavCollision':
                raise ValueError('Missing existing navigation object: ' + relative)
            # These assets intentionally use their existing shapes/fallback;
            # enabling convex gathering would change the navigation workload.
            if nav.get_editor_property('bGatherConvexGeometry') is not False:
                raise ValueError('Unexpected geometry setting; inspect rather than overwrite: ' + relative)
            backup = output / 'asset-backups' / (relative + '.uasset')
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(file), str(backup))
            before = sha(file)
            if sha(backup) != before:
                raise ValueError('Backup mismatch: ' + relative)
            row = {'asset': '/Game/' + relative, 'before_sha256': before,
                   'create_on_client_before': nav.get_editor_property('bCreateOnClient'),
                   'gather_convex_geometry': False}
            status['assets'].append(row)
            pending.append((relative, file, mesh, nav, row))
        # Validate and back up every target before the first asset mutation.
        for relative, file, mesh, nav, row in pending:
            nav.set_editor_property('bCreateOnClient', True)
            if not unreal.EditorLoadingAndSavingUtils.save_packages([mesh.get_outermost()], only_dirty=False):
                raise ValueError('Save failed: ' + relative)
            if nav.get_editor_property('bCreateOnClient') is not True or nav.get_editor_property('bGatherConvexGeometry') is not False:
                raise ValueError('Post-save navigation settings differ: ' + relative)
            row.update(after_sha256=sha(file), create_on_client_after=True, saved=True)
        status['success'] = True
        (project / 'lego-navigation-repair.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
    except BaseException as exc:
        status.update(success=False, error=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        (output / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
