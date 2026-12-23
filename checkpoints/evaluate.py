from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from omegaconf import OmegaConf
from torch.distributions import Categorical
from torch.nn.modules import module
from tqdm.auto import tqdm

from src import utils
from train import SequenceLightningModule


@hydra.main(config_path="../configs", config_name="generate.yaml")
def main(config: OmegaConf):
    # Load train config from existing Hydra experiment
    if config.experiment_path is not None:
        config.experiment_path = hydra.utils.to_absolute_path(config.experiment_path)
        experiment_config = OmegaConf.load(
            os.path.join(config.experiment_path, ".hydra", "config.yaml")
        )
        config.model = experiment_config.model
        config.task = experiment_config.task
        config.encoder = experiment_config.encoder
        config.decoder = experiment_config.decoder
        config.dataset = experiment_config.dataset
        config.loader = experiment_config.loader

    config = utils.train.process_config(config)
    utils.train.print_config(config, resolve=True)

    if config.train.seed is not None:
        pl.seed_everything(config.train.seed, workers=True)

    # Define checkpoint path smartly
    if not config.experiment_path:
        ckpt_path = hydra.utils.to_absolute_path(config.checkpoint_path)
    else:
        ckpt_path = os.path.join(config.experiment_path, config.checkpoint_path)
    print("Full checkpoint path:", ckpt_path)

    # Load model
    if ckpt_path.endswith(".ckpt"):
        model = SequenceLightningModule.load_from_checkpoint(ckpt_path, config=config)
        model.to("cuda")
    elif ckpt_path.endswith(".pt"):
        model = SequenceLightningModule(config)
        model.to("cuda")

        # Load checkpoint
        state_dict = torch.load(ckpt_path, map_location="cuda")
        model.load_state_dict(state_dict)
        model.eval()

    ## Test single batch
    debug = False
    if debug:
        val_dataloaders = model.val_dataloader()
        loader = (
            val_dataloaders[0] if isinstance(val_dataloaders, list) else val_dataloaders
        )

        model = model.to("cuda")
        model.eval()
        batch = next(iter(loader))
        batch = (batch[0].cuda(), batch[1].cuda(), batch[2])
        model.model.layers[0].layer.kernel()
        with torch.no_grad():
            x, y, *w = model.forward(batch)
            loss = model.loss_val(x, y, *w)
            print("Single batch loss:", loss)

    ## Use PL test to calculate final metrics
    from train import create_trainer

    trainer = create_trainer(config)
    trainer.test(model)


if __name__ == "__main__":
    main()
