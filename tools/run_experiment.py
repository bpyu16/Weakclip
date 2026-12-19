"""Train one MUSeg configuration in the original three optimizer stages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from mmcv import Config

ROOT = Path(__file__).resolve().parents[1]
STEPS = (20000, 25000, 30000)


def stage_config(config, folder, target, previous):
    cfg = Config.fromfile(str(config))
    cfg.work_dir = str(folder)
    cfg.runner.max_iters = target
    if previous:
        step = previous['step']
        cfg.resume_from = str(folder / ('iter_%d.pth' % step))
        cfg.custom_imports.imports.append('resume_hooks')
        cfg.custom_hooks.extend([
            dict(type='AlignResumeIterationHook', completed_step=step, priority='HIGHEST'),
            dict(type='CarryBestInWorkDirHook', checkpoint_name=previous['checkpoint'],
                 miou=previous['miou'], priority='HIGHEST'),
        ])
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--port', type=int, default=29760)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = args.config.resolve()
    os.chdir(ROOT)
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               MKL_NUM_THREADS='4', PYTHONPATH=os.pathsep.join([str(ROOT / 'tools'), str(ROOT)]))
    folder = ROOT / 'work_dirs/minebar' / config.stem
    if args.dry_run:
        cfg = stage_config(config, folder, STEPS[0], None)
        print(config.stem, STEPS, cfg.data.train.split, cfg.data.train.ann_dir)
        return
    folder.mkdir(parents=True, exist_ok=False)
    previous = None
    for target in STEPS:
        cfg = stage_config(config, folder, target, previous)
        path = folder / ('stage_%d.py' % target)
        cfg.dump(str(path))
        cmd = [sys.executable, '-m', 'torch.distributed.launch', '--nproc_per_node=1',
               '--master_port=%d' % args.port, 'tools/train.py', str(path),
               '--launcher', 'pytorch', '--seed', str(cfg.seed)]
        subprocess.run(cmd, env=env, check=True)
        if not (folder / ('iter_%d.pth' % target)).is_file():
            raise RuntimeError('Missing optimizer checkpoint at %d' % target)
        scores = [row['mIoU'] for log in folder.glob('*.log.json')
                  for row in map(json.loads, log.read_text().splitlines())
                  if row.get('mode') == 'val' and 'mIoU' in row]
        best, = folder.glob('best_mIoU_iter_*.pth')
        previous = dict(step=target, checkpoint=best.name, miou=max(scores))
        (folder / 'best.json').write_text(json.dumps(previous, indent=2))
        print(previous, flush=True)


if __name__ == '__main__':
    main()
