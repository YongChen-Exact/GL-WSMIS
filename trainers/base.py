import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from torch.cuda.amp import GradScaler, autocast

import copy
import numpy as np



class BaseTrainer(object):
    def __init__(
        self,
        args,
        logger,
        model,
        optimizer,
        criterion,
        train_dataloader=None,
        test_dataloader=None,
    ):
        self.args = args
        self.logger = logger

        self.device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
        if args.fp16 and self.device.type != "cuda":
            raise ValueError("--fp16 requires a CUDA device")
        self.model = model
        for network in self.model if isinstance(self.model, list) else [self.model]:
            network.to(self.device)
        self.optimizer = optimizer

        self.train_dataloader = train_dataloader
        self.test_dataloader = test_dataloader

        self.criterion = criterion

        self.init_metrics()

        self.epoch = 1
        self.iteration = 1

        self.total_epoch = self.args.max_ite // len(train_dataloader) + 1 if train_dataloader is not None else 0

        if args.fp16:
            self.scaler = GradScaler()

        if args.resume:
            self.resume_configure(os.path.join(args.ckpt_path, "model_latest.pth"))

        if args.wandb:
            import wandb
            self.wandb = wandb
            wandb.init(project=args.method, reinit=True, name=args.run_id)
            for report_mode in ["train", "val", "test"]:
                wandb.define_metric(f"{report_mode}/iteration")
                wandb.define_metric(f"{report_mode}/*", step_metric=f"{report_mode}/iteration")

    def _update(self, minibatch):
        x, y = minibatch["image"].to(self.device), minibatch["label"].to(self.device)

        loss_dict = {}

        self.model.train()

        for param in self.model.parameters():
            param.grad = None

        with autocast(enabled=self.args.fp16):
            logits = self.model(x)["logits"]
            loss = self.criterion(logits, y.float())

        loss_dict["loss"] = loss.item()

        if self.args.fp16:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()

        return loss_dict

    def validate(self, dataloader, model=None, save_pred=False, save_root=None):
        self.model.eval()

    def run(self):
        if self.args.test:
            self.load(self.args.ckpt_path)
            metrics = self.validate(self.test_dataloader, save_pred=self.args.save_pred,
                                    save_root=os.path.join(self.args.exp_path, "predictions"))
            self.report_progress(metrics, "test")
            return
        dataloader_iter = iter(self.train_dataloader)
        self._epoch_begin_hook()
        while self.iteration <= self.args.max_ite:
            try:
                minibatch = next(dataloader_iter)
            except StopIteration:
                self._epoch_end_hook()
                self._epoch_begin_hook()

                dataloader_iter = iter(self.train_dataloader)
                minibatch = next(dataloader_iter)
                self.epoch += 1

            loss = self._update(minibatch)

            if self.iteration % self.args.log_step == 0:
                self.report_progress(progress_dict=loss, mode="train", use_wandb=self.args.wandb)

            if self.iteration % self.args.save_step == 0:
                self.save(os.path.join(self.args.exp_path, f"model_ite{self.iteration}.pth"))

            if self.test_dataloader and self.iteration % self.args.val_step == 0:
                performance_dict = self.validate(
                    self.test_dataloader,
                    save_pred=self.args.save_pred,
                    save_root=os.path.join(self.args.exp_path, f"pred_ite{self.iteration}"),
                )
                self.report_progress(
                    progress_dict=performance_dict,
                    mode="test",
                    use_wandb=self.args.wandb,
                )

                if (self.main_metric is not None) and (performance_dict[self.main_metric] > self.best_performance):
                    self.best_iteration = self.iteration
                    self.best_performance = performance_dict[self.main_metric]
                    self.best_performance_dict = performance_dict

                    self.save(os.path.join(self.args.exp_path, f"model_best.pth"))

                self.save(os.path.join(self.args.exp_path, f"model_latest.pth"))

                if self.best_performance_dict is not None:
                    self.report_progress(
                        progress_dict=self.best_performance_dict,
                        mode="best",
                        use_wandb=False,
                    )

            self.iteration += 1

        if self.args.max_ite % self.args.val_step:
            self.iteration = self.args.max_ite
            self.save(os.path.join(self.args.exp_path, "model_latest.pth"))
        if self.test_dataloader:
            performance_dict = self.validate(self.test_dataloader)
            self.report_progress(progress_dict=performance_dict, mode="latest", use_wandb=False)
            if self.best_performance_dict is not None:
                self.report_progress(
                    progress_dict=self.best_performance_dict,
                    mode="best",
                    use_wandb=False,
                )

    def report_progress(self, progress_dict, mode, use_wandb=False):
        self.logger.info(
            "[{} | Epoch {} Ite {}] {}".format(
                mode,
                self.epoch,
                self.iteration,
                ", ".join("{}: {}".format(k, v) for k, v in progress_dict.items()),
            )
        )

        if use_wandb:
            wandb_dict = {f"{mode}/iteration": self.iteration}

            for k, v in progress_dict.items():
                wandb_dict[f"{mode}/{k}"] = v

            self.wandb.log(wandb_dict)

    def init_metrics(self):
        self.best_performance = float("-inf")
        self.best_iteration = None
        self.best_performance_dict = None

        self.main_metric = None

    def resume_configure(self, ckpt_path):
        ckpt = self.load(ckpt_path)
        optimizers = self.optimizer if isinstance(self.optimizer, list) else [self.optimizer]
        states = ckpt.get("opt_state_dicts") or [ckpt["opt"]]
        if len(optimizers) != len(states):
            raise ValueError("Optimizer count does not match checkpoint")
        for optimizer, state in zip(optimizers, states):
            optimizer.load_state_dict(state)
        self.epoch = ckpt["epoch"]
        self.iteration = ckpt["iteration"] + 1
        self.best_performance = ckpt["best_performance"]
        self.best_iteration = ckpt["best_iteration"]

    def load(self, ckpt_path, target_model=None):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model = self.model if target_model is None else target_model
        models = model if isinstance(model, list) else [model]
        states = ckpt.get("model_state_dicts") or [ckpt["state_dict"]]
        if len(models) != len(states):
            raise ValueError("Model count does not match checkpoint")
        for network, state in zip(models, states):
            network.load_state_dict(state)
        self.logger.info(f"Loaded checkpoint {ckpt_path}")
        return ckpt

    def save(self, path, model=None):
        if model is None:
            net = self.model
            opt = self.optimizer
        else:
            net = model
            opt = self.optimizer

        # Extract model state dicts
        if isinstance(net, list):
            model_state_dicts = []
            for sub_net in net:
                if isinstance(sub_net, nn.DataParallel):
                    model_state_dicts.append(sub_net.module.state_dict())
                else:
                    model_state_dicts.append(sub_net.state_dict())
        else:
            if isinstance(net, nn.DataParallel):
                model_state_dicts = [net.module.state_dict()]
            else:
                model_state_dicts = [net.state_dict()]

        # Extract optimizer state dicts
        if isinstance(opt, list):
            opt_state_dicts = [o.state_dict() for o in opt]
        else:
            opt_state_dicts = [opt.state_dict()]

        torch.save(
            {
                "model_state_dicts": model_state_dicts,
                "opt_state_dicts": opt_state_dicts,
                "epoch": self.epoch,
                "iteration": self.iteration,
                "best_performance": float(self.best_performance),
                "best_iteration": self.best_iteration,
            },
            path,
        )
        self.logger.info(f"Saved checkpoint to {path}")

    def _epoch_begin_hook(self):
        pass

    def _epoch_end_hook(self):
        pass
