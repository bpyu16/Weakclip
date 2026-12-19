"""Keep the iteration counter and best-score state across schedule extensions."""
from pathlib import Path
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class AlignResumeIterationHook(Hook):
    def __init__(self, completed_step):
        self.completed_step = completed_step

    def before_run(self, runner):
        # MMCV saves after the update, but before incrementing its zero-based counter.
        if runner.iter == self.completed_step - 1:
            runner._iter = runner._inner_iter = self.completed_step
        if runner.iter != self.completed_step:
            raise ValueError(f"Expected step {self.completed_step}, restored {runner.iter}")
        runner.logger.info("Restored %d completed optimizer steps; target is %d",
                           runner.iter, runner.max_iters)


@HOOKS.register_module()
class CarryBestInWorkDirHook(Hook):
    def __init__(self, checkpoint_name, miou):
        self.checkpoint_name = checkpoint_name
        self.miou = miou

    def before_run(self, runner):
        checkpoint = Path(runner.work_dir) / self.checkpoint_name
        if checkpoint.parent != Path(runner.work_dir) or not checkpoint.is_file():
            raise RuntimeError(f"Expected local best checkpoint: {checkpoint}")
        runner.meta.setdefault("hook_msgs", {}).update(
            best_ckpt=str(checkpoint), best_score=self.miou)
