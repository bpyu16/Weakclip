"""Keep resume checkpoints complete, but omit optimizer from best-model copies."""
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class BestWeightsOnlyHook(Hook):
    def before_run(self, runner):
        original = runner.save_checkpoint

        def save_checkpoint(*args, **kwargs):
            filename = kwargs.get('filename_tmpl', args[1] if len(args)>1 else '')
            if str(filename).startswith('best_'):
                if len(args)>2:
                    args=list(args);args[2]=False;args=tuple(args)
                else:
                    kwargs['save_optimizer']=False
            return original(*args, **kwargs)

        runner.save_checkpoint=save_checkpoint


def self_test():
    class FakeRunner:
        def save_checkpoint(self, out_dir, filename_tmpl='epoch_{}.pth', save_optimizer=True, **kwargs):
            return save_optimizer
    runner=FakeRunner();BestWeightsOnlyHook().before_run(runner)
    assert runner.save_checkpoint('/tmp','iter_500.pth') is True
    assert runner.save_checkpoint('/tmp','best_mIoU_iter_500.pth') is False
    assert runner.save_checkpoint('/tmp',filename_tmpl='best_mIoU_iter_1000.pth') is False
    assert runner.save_checkpoint('/tmp','best_mIoU_iter_1500.pth',True) is False
    print('PASS: best model has no optimizer; rolling recovery retains optimizer.',flush=True)


if __name__=='__main__':self_test()
