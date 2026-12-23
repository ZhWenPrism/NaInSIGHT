import torch

from nainsight.train.trainer import _param_groups


def test_shared_parameters_can_be_owned_by_the_model_and_loss():
    model=torch.nn.Linear(2,2)
    loss=torch.nn.Module()
    loss.register_parameter("bias_alias",model.weight)
    groups=_param_groups([model,loss],.1)
    parameters=[p for group in groups for p in group["params"]]
    assert len(parameters)==len({id(p) for p in parameters})==2
    optimizer=torch.optim.AdamW(groups,lr=.001)
    assert sum(len(group["params"]) for group in optimizer.param_groups)==2


def test_repeated_modules_and_frozen_parameters_keep_existing_decay_rules():
    model=torch.nn.Linear(2,2)
    model.bias.requires_grad_(False)
    groups=_param_groups([model,model],.2)
    assert [id(p) for p in groups[0]["params"]]==[id(model.weight)]
    assert not groups[1]["params"]


def test_gradient_clipping_receives_each_shared_parameter_once(tmp_path,monkeypatch):
    from prediction_helpers import trainer
    model_trainer=trainer(tmp_path)
    class SharedLoss(torch.nn.Module):
        def forward(self,out,targets):
            return model_trainer.model.anchor.sum(),{}
    objective=SharedLoss()
    objective.register_parameter("alias",model_trainer.model.anchor)
    model_trainer.loss_fn=objective
    seen=[]
    original=torch.nn.utils.clip_grad_norm_
    def clip(parameters,*args,**kwargs):
        parameters=list(parameters)
        seen.extend(id(p) for p in parameters)
        return original(parameters,*args,**kwargs)
    monkeypatch.setattr(torch.nn.utils,"clip_grad_norm_",clip)
    model_trainer.train_epoch([{"lmk_index":torch.tensor([0]),"targets":{}}],type("Schedule",(),{"step":lambda self:None})())
    assert len(seen)==len(set(seen))==1
