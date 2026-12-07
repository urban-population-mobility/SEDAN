from copy import deepcopy

from utils.tool import *

import os
import json

class Logger():
    def __init__(self, config):
        self.config = config

        # records
        self.training_losses = []
        self.valid_losses = []
        self.valid_metrics = []
        self.best_once_valid_record_gen_cpc = 0
        self.best_valid_gen_cpc = 0
        self.best_valid_comp_cpc = 0
        self.best_valid_missgen_cpc = 0
        self.best_valid_misscomp_cpc = 0
        self.pre_train_losses = []
        self.pre_train_metrics = {}
        self.best_model = None

        # early stopping
        self.overfit_flag = 0
        
        # log dicts
        self.train_log = {
            "num_epochs" : 0,

            "train_loss" : self.training_losses,
            "valid_loss" : self.valid_losses,

            "best_valid_gen_cpc" : self.best_valid_gen_cpc,
            "best_valid_comp_cpc" : self.best_valid_comp_cpc,
            "best_valid_missgen_cpc" : self.best_valid_missgen_cpc,
            "best_valid_misscomp_cpc" : self.best_valid_misscomp_cpc,

            "valid_metrics" : self.valid_metrics
        }

        self.exp_log = {
                         "config" : self.config,
                         "train_log" : self.train_log
        }


    # valid log
    def once_valid_record(self, epoch, loss, metrics, model, min_save_epoch=50, save_dir="./exp/saved_models"):
        # log
        self.valid_losses.append({epoch: float(loss)})
        self.valid_metrics.append({epoch: metrics})

        self.overfit_flag += 1


        if epoch >= min_save_epoch and metrics["gen"]["all"]["CPC"] > self.best_valid_gen_cpc:
            self.best_valid_gen_cpc = metrics["gen"]["all"]["CPC"]
            self.best_model = deepcopy(model)
            self.overfit_flag = 0


            os.makedirs(save_dir, exist_ok=True)


            model_save_path = os.path.join(save_dir, f"best_model_epoch.pth")

            torch.save(model.state_dict(), model_save_path)
            with open(os.path.join(save_dir, "best_epoch.txt"), "w") as f:
                f.write(f"Best model saved at epoch: {epoch}\n")
                f.write(f"CPC: {metrics['gen']['all']['CPC']}\n")
            print(f"Best model saved at {model_save_path} with CPC: {metrics['gen']['all']['CPC']}")

#     def once_valid_record(self, epoch, loss, metrics, model):
#         # log
#         self.valid_losses.append({epoch : float(loss)})
#         self.valid_metrics.append({epoch : metrics})

#         self.overfit_flag = self.overfit_flag + 1
#         # saving model optm
#         if metrics["gen"]["all"]["CPC"] > self.best_valid_gen_cpc:
#             self.best_valid_gen_cpc = metrics["gen"]["all"]["CPC"]
#             self.best_model = deepcopy(model)
#             self.overfit_flag = 0


    def save_eval_metrics(self, eval_metrics, file_path=None):
        # Save eval_metrics into exp_log
        self.exp_log["eval_metrics"] = eval_metrics
        print("Evaluation metrics added to log.")

        if file_path:

            absolute_path = os.path.abspath(file_path)
            # print(f"Absolute file path: {absolute_path}")


            os.makedirs(os.path.dirname(absolute_path), exist_ok=True)


            with open(absolute_path, "w") as f:
                json.dump(eval_metrics, f, indent=4)
            # print(f"Evaluation metrics saved to {absolute_path}")

    def save_train_log(self, file_path=None):
        if file_path:

            absolute_path = os.path.abspath(file_path)


            os.makedirs(os.path.dirname(absolute_path), exist_ok=True)


            def remove_device(obj):
                if isinstance(obj, dict):
                    return {k: remove_device(v) for k, v in obj.items() if not isinstance(v, torch.device)}
                elif isinstance(obj, list):
                    return [remove_device(v) for v in obj if not isinstance(v, torch.device)]
                else:
                    return obj


            cleaned_log = remove_device(self.exp_log)


            try:
                with open(absolute_path, "w") as f:
                    json.dump(cleaned_log, f, indent=4)
            except Exception as e:
                print(f"Failed to save training log: {e}")