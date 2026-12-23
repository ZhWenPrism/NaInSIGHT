import logging

import numpy as np
import torch

from test_pack_offsets import pack_data
from nainsight.train.trainer import Trainer


class PredictionModel(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.anchor=torch.nn.Parameter(torch.zeros(()))
        self.dtype=dtype

    def forward(self, batch):
        n=batch["lmk_index"].numel()
        def fill(shape,value):
            return torch.full(shape,value,dtype=self.dtype,device=self.anchor.device)
        return {"risk_logit":fill((n,1),-20.),
                "sev_logits":torch.stack([fill((n,1),-1.),fill((n,1),-2.)],-1),
                "nadir_mu":fill((n,1),135.),"nadir_sigma":fill((n,1),.5),
                "knowledge_gate":fill((n,),.25)}


def prediction_pack():
    pack=pack_data()
    pack["y_risk_24"]=np.array([0,1])
    pack["y_sev_24"]=np.array([0,1])
    pack["y_nadir_24"]=np.array([136.,133.])
    pack["lmk_mode"]=np.array([0,1])
    return pack


def trainer(tmp_path,dtype=torch.float32):
    config={"train":{"epochs":1,"patience":1,"lr":.001,"weight_decay":.01,"grad_clip":1.}}
    return Trainer(PredictionModel(dtype),torch.nn.Identity(),config,torch.device("cpu"),
                   tmp_path,logging.getLogger("prediction-test"),[24])


def loader(rows=(0,1)):
    return [{"lmk_index":torch.tensor(rows,dtype=torch.long)}]
