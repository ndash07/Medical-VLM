"""Amend the failed v2 placement audit only; preserve its frozen source bytes."""
import run_path1_dev120_gpu_v2 as driver
from medgemma_gpu_only_v3 import GPUOnlyMedGemmaSession

driver.AMENDMENT = 'outputs/path1_dev120_gpu_v3_20261011'
driver.SOURCES = (*driver.SOURCES, 'scripts/medgemma_gpu_only_v3.py',
    'scripts/run_path1_dev120_gpu_v3.py', 'scripts/launch_path1_dev120_gpu_v3.sh',
    'tests/test_path1_dev120_gpu_v3.py')
driver.GPUOnlyMedGemmaSession = GPUOnlyMedGemmaSession

_prepare = driver.prepare


def prepare(study, amendment, cpu_study):
    _prepare(study, amendment, cpu_study)
    manifest = driver.frozen.read(amendment / 'runtime_amendment.json')
    manifest['id'] = 'path1_dev120_gpu_v3_20261011'
    manifest['compatibility_amendment'] = 'verify actual CUDA tensor devices; legacy hf_device_map may be absent'
    manifest['preserved_v2_preflight_amendment_sha256'] = driver.frozen.sha256_file(
        driver.ROOT / 'outputs/path1_dev120_gpu_v2_20261011/runtime_amendment.json')
    driver.frozen.write(amendment / 'runtime_amendment.json', manifest)


driver.prepare = prepare

if __name__ == '__main__':
    driver.main()
