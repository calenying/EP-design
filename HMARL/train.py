import os
import gym
import numpy as np
import pandas as pd
import tensorflow as tf
import torch
from numpy import ndarray
import ray
from ray.rllib.agents.ppo import ppo, PPOTrainer
from ray.rllib.agents.callbacks import DefaultCallbacks
from ray.tune.logger import UnifiedLogger
import copy
import random
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from mordred import Calculator, descriptors
import time
from datetime import datetime
import math
import sympy
from sympy import *
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
import sklearn.metrics.pairwise
import joblib
from tqdm import tqdm
import pickle
import tempfile
from pathlib import Path
import gzip
from pandas.errors import EmptyDataError
from benchmarks import Benchmark


def one_hot_encode(number, num_classes=4):
    return np.eye(num_classes)[number]

#high env
class EPEnvValue_high(gym.Env):
    def __init__(self, env_config):
        super().__init__()
        EP_data=pd.read_csv('HMARL/smiles_ep.csv')
        AN_data=pd.read_csv('HMARL/smiles_cure.csv')
        self.epoxys_category_list = EP_data["category"].values.tolist()
        self.amines_category_list = AN_data["category"].values.tolist()
        self.epoxys_list = EP_data["smiles_epoxy"].values.tolist()
        self.amines_list = AN_data["smiles_cure"].values.tolist()
        self.scoring_function = Benchmark
        self.action_space_epoxy_category=gym.spaces.Discrete(len(set(self.epoxys_category_list)))
        self.action_space_amine_category=gym.spaces.Discrete(len(set(self.amines_category_list)))
        self.action_space = gym.spaces.Tuple([self.action_space_epoxy_category, self.action_space_amine_category])
        high = np.array([np.finfo(np.float32).max for _ in range(8)]) 
        self.observation_space = gym.spaces.Box(-high, high, dtype=np.float32)
        self.epoxy_category = np.zeros(4)
        self.amine_category = np.zeros(4)
        self.epoxy = np.zeros(1024)
        self.amine = np.zeros(1024)
        self.Tg = 0.0
        self.P = 0.0
        self.tanD = 0.0
        self.SAscore_1 = 0.0
        self.SAscore_2 = 0.0
        self.epoch=0
        #self.reset()

    def reset(self):
        self.epoxy_category = np.zeros(4)
        self.amine_category = np.zeros(4)
        self.epoxy = np.zeros(1024)
        self.amine = np.zeros(1024)
        self.Tg = 0.0
        self.P = 0.0
        self.tanD = 0.0
        self.SAscore_1 = 0.0
        self.SAscore_2 = 0.0
        vec=np.concatenate((self.epoxy_category, self.amine_category))
        return vec

    def step(self, action_dict):        
        self.epoch=ray.get(Policy_restore.get_epoch.remote())

        if self.epoch==0: #initialize
            self.epoxy_category=action_dict[0]
            self.amine_category=action_dict[1]
            action_high=action_dict
            low_action_list=pd.read_csv(f"Action_EP{self.epoxy_category}_AN{self.amine_category}.csv")
            low_action_list=low_action_list.values.tolist()
            action_low=random.choice(low_action_list)
            
        elif self.epoch==1:
            action_high=ray.get(Policy_restore.get_high_action.remote())
            self.epoxy_category=action_high[0]
            self.amine_category=action_high[1]
            action_low=ray.get(Policy_restore.get_low_action.remote(self.epoxy_category,self.amine_category))
            
        else:
            action_high=action_dict
            self.epoxy_category=action_high[0]
            self.amine_category=action_high[1]
            action_low=ray.get(Policy_restore.get_low_action.remote(self.epoxy_category,self.amine_category))
        
        epoxy=self.epoxys_list[action_low[0]]
        amine=self.amines_list[action_low[1]]
        Tg, P, tanD, SAscore_1, SAscore_2, reward = self.compute_score(action_low[0], epoxy, action_low[1], amine)
        reward = float(reward)

        infos = {"high_level": {"select_epoxy_category": self.epoxy_category,
                                "select_amine_category": self.amine_category,
                                "high_action": action_high},
                }

        category_1=one_hot_encode(self.epoxy_category, 4)
        category_2=one_hot_encode(self.amine_category, 4)
        obs = np.concatenate((category_1, category_2))

        return obs, reward, True, infos
        
    def compute_score(self, nums_1, smiles_1, nums_2, smile_2) -> ndarray:
        calculate=self.scoring_function([nums_1],[smiles_1],[nums_2],[smile_2])
        Tgs=np.array([c for c in calculate.Tg])
        Ps=np.array([c for c in calculate.P])
        tanDs=np.array([c for c in calculate.tanD])
        SAscores_1=np.array([c for c in calculate.SAscore_1])
        SAscores_2=np.array([c for c in calculate.SAscore_2])
        scores=np.array([c for c in calculate.Score])
        return Tgs, Ps, tanDs, SAscores_1, SAscores_2, scores

    def set_state(self, state):
        self.running_reward = state[1]
        self.env = copy.deepcopy(state[0])
        obs = np.array(list(self.env.unwrapped.state))
        return obs.flatten()


#low env
class EPEnvValue_low(gym.Env):
    def __init__(self, env_config):
        super().__init__()
        EP_data=pd.read_csv('HMARL/smiles_ep.csv')
        AN_data=pd.read_csv('HMARL/smiles_cure.csv')
        self.epoxys_category_list = EP_data["category"].values.tolist()
        self.amines_category_list = AN_data["category"].values.tolist()
        self.epoxys_list = EP_data["smiles_epoxy"].values.tolist()
        self.amines_list = AN_data["smiles_cure"].values.tolist()
        self.scoring_function = Benchmark
        self.action_space_epoxy=gym.spaces.Discrete(len(set(self.epoxys_list)))
        self.action_space_amine=gym.spaces.Discrete(len(set(self.amines_list)))
        self.action_space = gym.spaces.Tuple([self.action_space_epoxy, self.action_space_amine])
        high = np.array([np.finfo(np.float32).max for _ in range(2056)]) 
        self.observation_space = gym.spaces.Box(-high, high, dtype=np.float32)
        self.epoxy_category = np.zeros(4)
        self.amine_category = np.zeros(4)
        self.epoxy = np.zeros(1024)
        self.amine = np.zeros(1024)
        self.action_mask_epoxy = np.ones(len(self.epoxys_list))
        self.action_mask_amine = np.ones(len(self.amines_list))
        self.Tg = 0.0
        self.P = 0.0
        self.tanD = 0.0
        self.SAscore_1 = 0.0
        self.SAscore_2 = 0.0
        self.epoch = 0
        #self.reset()

    def reset(self):
        self.epoxy_category = np.zeros(4)
        self.amine_category = np.zeros(4)
        self.epoxy = np.zeros(1024)
        self.amine = np.zeros(1024)
        self.Tg = 0.0
        self.P = 0.0
        self.tanD = 0.0
        self.SAscore_1 = 0.0
        self.SAscore_2 = 0.0
        self.high_rewards=0.0
        vec=np.concatenate((self.epoxy_category, self.epoxy, self.amine_category, self.amine))
        return vec

    def step(self, action_dict):
        if_init = ray.get(Policy_restore.if_init.remote())
        if if_init==True:
            reselect=False
            a0=action_dict[0]
            a1=action_dict[1]
            self.epoxy_category=self.epoxys_category_list[a0]
            self.amine_category=self.amines_category_list[a1]
            epoxy=self.epoxys_list[a0]
            amine=self.amines_list[a1]
            infos = {"low_level": {"select_epoxy": epoxy,
                                    "select_amine": amine,
                                    "low_action": action_dict},
                    }
            
        else:
            action_high=self.get_high_action()
            self.epoxy_category=action_high[0]
            self.amine_category=action_high[1]
        
            reselect=True
            action_new=ray.get(Policy_restore.get_low_action.remote(self.epoxy_category,self.amine_category))
            a0=action_new[0]
            a1=action_new[1]
            epoxy=self.epoxys_list[a0]
            amine=self.amines_list[a1]


        if reselect==True:
            infos = {"high_level": {"select_epoxy_category": self.epoxy_category,
                                        "select_amine_category": self.amine_category,
                                        "high_action": action_high},
                    "low_level": {"select_epoxy": epoxy,
                                       "select_amine": amine,
                                       "low_action": action_new},
                    "fixed_action": (a0, a1),
                    }
        else:
            infos = {"high_level": {"select_epoxy_category": self.epoxy_category,
                                        "select_amine_category": self.amine_category,
                                        "high_action": action_high},
                    "low_level": {"select_epoxy": epoxy,
                                       "select_amine": amine,
                                       "low_action": action_dict},
                    }
        
        Tg, P, tanD, SAscore_1, SAscore_2, reward = self.compute_score(a0, epoxy, a1, amine)
        self.reward = float(reward)
        
        self.epoxy=epoxy
        self.amine=amine
        self.Tg = Tg
        self.P = P
        self.tanD = tanD
        self.SAscore_1 = SAscore_1
        self.SAscore_2 = SAscore_2
        
        category_1=one_hot_encode(self.epoxy_category, 4)
        mols_1 = Chem.MolFromSmiles(epoxy)
        obs_epoxy = AllChem.GetMorganFingerprintAsBitVect(mols_1, radius=3, nBits=1024)
        category_2=one_hot_encode(self.amine_category, 4)
        mols_2 = Chem.MolFromSmiles(amine)
        obs_amine = AllChem.GetMorganFingerprintAsBitVect(mols_2, radius=3, nBits=1024)
        self.obs = np.concatenate((category_1, obs_epoxy, category_2, obs_amine))
        
        return self.obs, self.reward, True, infos
        
    def compute_score(self, nums_1, smiles_1, nums_2, smile_2) -> ndarray:
        calculate=self.scoring_function([nums_1],[smiles_1],[nums_2],[smile_2])
        Tgs=np.array([c for c in calculate.Tg])
        Ps=np.array([c for c in calculate.P])
        tanDs=np.array([c for c in calculate.tanD])
        SAscores_1=np.array([c for c in calculate.SAscore_1])
        SAscores_2=np.array([c for c in calculate.SAscore_2])
        scores=np.array([c for c in calculate.Score])
        return Tgs, Ps, tanDs, SAscores_1, SAscores_2, scores

    def set_state(self, state):
        self.running_reward = state[1]
        self.env = copy.deepcopy(state[0])
        obs = np.array(list(self.env.unwrapped.state))
        return obs.flatten()
    
    def get_high_action(self):
        self.epoch = ray.get(Policy_restore.get_epoch.remote())
        action_high=ray.get(Policy_restore.get_high_action.remote())
        return action_high
    

class MaskedTupleCallback(DefaultCallbacks):
    def on_postprocess_trajectory(
        self, *, worker, episode, agent_id, policy_id, policies,
        postprocessed_batch, original_batches, **kwargs
    ):
        infos = postprocessed_batch.get("infos", [])
        if not infos:
            return
        
        fixed_actions = []
        fixed = False
        for i, info in enumerate(infos):
            if info and "fixed_action" in info:
                fixed=True
                fixed_actions.append(info["fixed_action"])
            else:
                fixed_actions.append(postprocessed_batch["actions"][i])
        postprocessed_batch["actions"] = np.array(fixed_actions)
        
        if fixed==True:
            policy=policies[policy_id]
            dist_inputs = postprocessed_batch["action_dist_inputs"]
            action_dist = policy.dist_class(dist_inputs, policy.model)
            
            a1 = torch.as_tensor([a[0] for a in fixed_actions], dtype=torch.long)
            a2 = torch.as_tensor([a[1] for a in fixed_actions], dtype=torch.long)
            actions_tensor = [a1, a2]   # list of tensors
            logp_tensor = action_dist.logp(actions_tensor)
            action_logps=logp_tensor.cpu().numpy()
            
            min_logp=-30.0
            clipped_logps = np.clip(action_logps, min_logp, None)
            postprocessed_batch["action_logp"] = clipped_logps
            

def set_initial_probs_tuple(trainer):
    # Adjust the initial action probability based on the functional ratio
    
    first_dim_probs = torch.tensor([0.729676401, 0.146803473, 0.123520126])
    second_dim_probs = torch.tensor([0.905882353, 0.014532872, 0.071972318, 0.007612457]) 
    
    policy = trainer.get_policy()
    if policy is None:
        print("Strategy not found")
        return trainer
    
    model = policy.model
    
    print("search output layer")

    # find 7d output layer
    found_logits_layer = False
    for name, module in model.named_modules():
        print(f"examine: {name}, type: {type(module).__name__}")
        
        if isinstance(module, torch.nn.Linear) and module.out_features == 7:
            print(f"find 7d output layer: {name}")
            
            first_logits = torch.log(first_dim_probs + 1e-10)
            second_logits = torch.log(second_dim_probs + 1e-10)
            combined_logits = torch.cat([first_logits, second_logits])
            
            with torch.no_grad():
                module.bias.data = combined_logits
                module.weight.data.zero_()
            
            print(f"merged output layer has been configured: '{name}'")
            print(f"first 3 dimension logits: {first_logits}")
            print(f"latter 3 dimension logits (第二个动作): {second_logits}")
            found_logits_layer = True
            break
    
    # 7d output layer not found
    if not found_logits_layer:
        if hasattr(model, '_logits'):
            logits_layer = model._logits
            if isinstance(logits_layer, torch.nn.Linear) and logits_layer.out_features == 7:
                print("find the output layer through the _logits attribute")
                
                first_logits = torch.log(first_dim_probs + 1e-10)
                second_logits = torch.log(second_dim_probs + 1e-10)
                combined_logits = torch.cat([first_logits, second_logits])
                
                with torch.no_grad():
                    logits_layer.bias.data = combined_logits
                    logits_layer.weight.data.zero_()
                
                print("initial probability has been set through _logits attribute")
                found_logits_layer = True
        
        # _logits._model
        elif hasattr(model, '_logits'):
            if hasattr(model._logits, '_model'):
                print(f"_logits._model: {model._logits._model}")
                
                if isinstance(model._logits._model, torch.nn.ModuleList):
                    for i, layer in enumerate(model._logits._model):
                        if isinstance(layer, torch.nn.Linear) and layer.out_features == 7:
                            print(f"find 7d layer in _logits._model[{i}]")
                            
                            first_logits = torch.log(first_dim_probs + 1e-10)
                            second_logits = torch.log(second_dim_probs + 1e-10)
                            combined_logits = torch.cat([first_logits, second_logits])
                            
                            with torch.no_grad():
                                layer.bias.data = combined_logits
                                layer.weight.data.zero_()
                            
                            print("The output layer has been set in _logits._model")
                            found_logits_layer = True
                            break
    
    if found_logits_layer:
        # Verify if the settings are correct
        verify_initial_probs(trainer, first_dim_probs, second_dim_probs)
    else:
        print("Warning: Output layer not found! Print the complete model structure:")
        print_full_model_structure(model)
    
    return trainer

def verify_initial_probs(trainer, target_first_probs, target_second_probs):
    # Verify if the initial probability settings are correct
    policy = trainer.get_policy()
    model = policy.model
    
    test_obs = torch.randn(1, model.obs_space.shape[0])
    
    with torch.no_grad():
        logits, _ = model({"obs": test_obs}, [], None)
        
        print("\n=== Verify the initial probability settings ===")
        print(f"logits shhpe: {logits.shape}")
        print(f"logits value: {logits.numpy()}")
        
        if logits.shape[1] == 7:  # 3+4
            first_logits = logits[:, :3]
            second_logits = logits[:, 3:]
            
            first_probs = torch.softmax(first_logits, dim=-1)
            second_probs = torch.softmax(second_logits, dim=-1)
            
            print(f"\nfirst (target: {target_first_probs.numpy()}):")
            print(f"  real: {first_probs.numpy().flatten()}")
            
            print(f"\nsecond (target: {target_second_probs.numpy()}):")
            print(f"  real: {second_probs.numpy().flatten()}")
            
            diff_first = torch.abs(first_probs - target_first_probs).mean()
            diff_second = torch.abs(second_probs - target_second_probs).mean()
            
            print(f"\nDifference -first: {diff_first.item():.6f}")
            print(f"Difference - second: {diff_second.item():.6f}")
            
            if diff_first < 0.01 and diff_second < 0.01:
                print("Initial probability set successfully")
            else:
                print("The initial probability setting may have deviations")
        else:
            print(f"The output dimension is {logits.shape[1]}, not the expected 7")

def print_full_model_structure(model, indent=0):
    # complete model structure
    prefix = "  " * indent
    for name, module in model.named_modules():
        if name == "":
            print(f"{prefix}Model: {type(model).__name__}")
            continue
            
        if isinstance(module, torch.nn.Linear):
            print(f"{prefix}{name}: Linear(in={module.in_features}, out={module.out_features})")
        elif isinstance(module, torch.nn.ModuleList):
            print(f"{prefix}{name}: ModuleList(length={len(module)})")
            for i, submodule in enumerate(module):
                if isinstance(submodule, torch.nn.Linear):
                    print(f"{prefix}  [{i}]: Linear(in={submodule.in_features}, out={submodule.out_features})")
        elif isinstance(module, torch.nn.Sequential):
            print(f"{prefix}{name}: Sequential")
            for i, submodule in enumerate(module):
                if isinstance(submodule, torch.nn.Linear):
                    print(f"{prefix}  [{i}]: Linear(in={submodule.in_features}, out={submodule.out_features})")
        else:
            print(f"{prefix}{name}: {type(module).__name__}")


def reset_output_prob(policy,mask_0,mask_1):
    # reset the output probability of models to implement masking
    model = policy.model
    epoxy_category = np.zeros(4)
    amine_category = np.zeros(4)
    epoxy = np.zeros(1024)
    amine = np.zeros(1024)
    vec_0=np.concatenate((epoxy_category, epoxy, amine_category, amine))
    vec=torch.from_numpy(vec_0).float().unsqueeze(0)

    with torch.no_grad():
        model_out = model({"obs": vec})[0]

        results = []
        start_idx = 0

        for subspace in policy.action_space.spaces:
            if hasattr(subspace, 'n'):
                end_idx = start_idx + subspace.n
                sub_logits = model_out[:, start_idx:end_idx]
                probs = torch.softmax(sub_logits, dim=-1)[0]
                results.append(probs.cpu().numpy())
                start_idx = end_idx

    new_probs_0=results[0]*mask_0
    new_probs_1=results[1]*mask_1
    total_prob_0 = np.sum(new_probs_0)
    new_probs_0 = new_probs_0 / total_prob_0
    total_prob_1 = np.sum(new_probs_1)
    new_probs_1 = new_probs_1 / total_prob_1

    first_prob = torch.tensor(new_probs_0, dtype=torch.float32)
    first_logits = torch.log(first_prob + 1e-10)
    second_prob = torch.tensor(new_probs_1, dtype=torch.float32)
    second_logits = torch.log(second_prob + 1e-10)
    new_logits=torch.cat([first_logits, second_logits])

    found_logits_layer = False

    for name, module in model.named_modules():

            if isinstance(module, torch.nn.Linear) and module.out_features == 2534+1445:
                print(f"find 7d output layer: {name}")

                with torch.no_grad():
                    module.bias.data = new_logits
                    module.weight.data.zero_()

                found_logits_layer = True
                break
                
    return policy


def save(fpath, obj):
    if not isinstance(fpath, Path):
        fpath = Path(fpath)
    if not fpath.is_dir():
        fpath.parent.mkdir(parents=True, exist_ok=True)
    with fpath.open("wb") as f:
        pickle.dump(obj, f)

def custom_log_creator(custom_path, custom_str):
    timestr = datetime.today().strftime("%Y-%m-%d_%H-%M-%S")
    logdir_prefix = f"{custom_str}_{timestr}"

    def logger_creator(config):
        if not os.path.exists(custom_path):
            os.makedirs(custom_path)
        logdir = tempfile.mkdtemp(prefix=logdir_prefix, dir=custom_path)
        return UnifiedLogger(config, logdir, loggers=None)

    return logger_creator


def get_mask(catagory,file):
    mask=np.ones(len(file))
    for i in range(len(file)):
        if file[i]!=catagory:
            mask[i]=0
    return mask


@ray.remote
class PolicyManager:
    def __init__(self):
        self.policy_high = None
        self.env_high=None
        self.config_high=None
        self.policy_low = None
        self.env_low=None
        self.config_low=None

        self.policy_low_00=None
        self.policy_low_01=None
        self.policy_low_02=None
        self.policy_low_03=None
        self.policy_low_10=None
        self.policy_low_11=None
        self.policy_low_12=None
        self.policy_low_13=None
        self.policy_low_20=None
        self.policy_low_21=None
        self.policy_low_22=None
        self.policy_low_23=None

        self.initialization=True
        self.epoch=0
        
    def update_high_env(self,env):
        self.env_high=env
    def update_high_config(self,config):
        self.config_high=config

    def create_trainer_high(self,load_path):
        trainer_high_1 = PPOTrainer(
                env = self.env_high,
                config = self.config_high,
            )
        new_policy = trainer_high_1.get_policy()
        weights = np.load(load_path, allow_pickle=True).item()
        new_policy.set_weights(weights)
        self.policy_high=new_policy
        trainer_high_1.stop()

    def get_high_action(self):
        env_high = self.env_high(self.config_high)
        obs_high = env_high.reset()
        action_high=self.policy_high.compute_single_action(obs_high)[0]
        return action_high


    def update_low_env(self,env):
        self.env_low=env
    def update_low_config(self,config):
        self.config_low=config

    def create_trainer_low(self,load_path):
        trainer_low_1 = PPOTrainer(
                env = self.env_low,
                config = self.config_low,
            )
        new_policy = trainer_low_1.get_policy()
        weights = np.load(load_path, allow_pickle=True).item()
        new_policy.set_weights(weights)
        self.policy_low=new_policy
        trainer_low_1.stop()
    
    # reset the output probability of models to implement masking
    def create_trainer_low_00(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_00=reset_output_prob(self.policy_low,mask_EP,mask_AN)
    def create_trainer_low_01(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_01=reset_output_prob(self.policy_low,mask_EP,mask_AN)
    def create_trainer_low_02(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_02=reset_output_prob(self.policy_low,mask_EP,mask_AN)
    def create_trainer_low_03(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_03=reset_output_prob(self.policy_low,mask_EP,mask_AN)

    def create_trainer_low_10(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_10=reset_output_prob(self.policy_low,mask_EP,mask_AN)
    def create_trainer_low_11(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_11=reset_output_prob(self.policy_low,mask_EP,mask_AN)
    def create_trainer_low_12(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_12=reset_output_prob(self.policy_low,mask_EP,mask_AN)
    def create_trainer_low_13(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_13=reset_output_prob(self.policy_low,mask_EP,mask_AN)

    def create_trainer_low_20(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_20=reset_output_prob(self.policy_low,mask_EP,mask_AN)
    def create_trainer_low_21(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_21=reset_output_prob(self.policy_low,mask_EP,mask_AN)
    def create_trainer_low_22(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_22=reset_output_prob(self.policy_low,mask_EP,mask_AN)
    def create_trainer_low_23(self,load_path,mask_EP,mask_AN):
        self.create_trainer_low(load_path)
        self.policy_low_23=reset_output_prob(self.policy_low,mask_EP,mask_AN)

    def get_low_action(self,cata_EP,cata_EP_AN):
        env_low = self.env_low(self.config_low)
        obs_low = env_low.reset()

        if cata_EP==0 and cata_EP_AN==0:
            action_low=self.policy_low_00.compute_single_action(obs_low)[0]
        elif cata_EP==0 and cata_EP_AN==1:
            action_low=self.policy_low_01.compute_single_action(obs_low)[0]
        elif cata_EP==0 and cata_EP_AN==2:
            action_low=self.policy_low_02.compute_single_action(obs_low)[0]
        elif cata_EP==0 and cata_EP_AN==3:
            action_low=self.policy_low_03.compute_single_action(obs_low)[0]

        elif cata_EP==1 and cata_EP_AN==0:
            action_low=self.policy_low_10.compute_single_action(obs_low)[0]
        elif cata_EP==1 and cata_EP_AN==1:
            action_low=self.policy_low_11.compute_single_action(obs_low)[0]
        elif cata_EP==1 and cata_EP_AN==2:
            action_low=self.policy_low_12.compute_single_action(obs_low)[0]
        elif cata_EP==1 and cata_EP_AN==3:
            action_low=self.policy_low_13.compute_single_action(obs_low)[0]

        elif cata_EP==2 and cata_EP_AN==0:
            action_low=self.policy_low_20.compute_single_action(obs_low)[0]
        elif cata_EP==2 and cata_EP_AN==1:
            action_low=self.policy_low_21.compute_single_action(obs_low)[0]
        elif cata_EP==2 and cata_EP_AN==2:
            action_low=self.policy_low_22.compute_single_action(obs_low)[0]
        elif cata_EP==2 and cata_EP_AN==3:
            action_low=self.policy_low_23.compute_single_action(obs_low)[0]

        return action_low
        
    def update_epoch(self,new):
        self.epoch=new
    def get_epoch(self):
        return self.epoch
    
    def update_if_init(self,new):
        self.initialization=new
    def if_init(self):
        return self.initialization



if __name__ == "__main__":
    EP_data=pd.read_csv('HMARL/smiles_ep.csv')
    AN_data=pd.read_csv('HMARL/smiles_cure.csv')
    epoxys_category_list = EP_data["category"].values.tolist()
    amines_category_list = AN_data["category"].values.tolist()
    epoxys_list = EP_data["smiles_epoxy"].values.tolist()
    amines_list = AN_data["smiles_cure"].values.tolist()

    # Mask for each functionality
    mask_EP_g0=get_mask(0,epoxys_category_list)
    mask_EP_g1=get_mask(1,epoxys_category_list)
    mask_EP_g2=get_mask(2,epoxys_category_list)
    mask_AN_g0=get_mask(0,amines_category_list)
    mask_AN_g1=get_mask(1,amines_category_list)
    mask_AN_g2=get_mask(2,amines_category_list)
    mask_AN_g3=get_mask(3,amines_category_list)

    timeLog = pd.DataFrame(data=None, columns=['Epoch', 'RunTime'])
    _time = datetime.today().strftime("%Y-%m-%d_%H-%M-%S")

    ray.init()
    path_0='HMARL/Results'
    Policy_restore = PolicyManager.remote()
    epoch = ray.get(Policy_restore.get_epoch.remote())
    if_init = ray.get(Policy_restore.if_init.remote())

    config_high={"env": EPEnvValue_high,
                "model": {
                    "fcnet_hiddens": [64, 64], 
                    "fcnet_activation": "relu",
                    },
                "framework": "torch",
                "num_workers": 10,
                "horizon": 1,
                "soft_horizon": False,
                "train_batch_size": 5000,
                "lr": 8e-5, 
                "lr_schedule": [[0, 8e-5], [1.5e4, 8e-5], [8.5e4, 1e-5], [9.5e4, 1e-5]], 
                "entropy_coeff" : 0.02,
                "entropy_coeff_schedule" : [[0, 0.02], [1.5e4, 0.02], [8.5e4, 0.005], [9.5e4, 0.005]], 
                "callbacks": MaskedTupleCallback,
                }

    config_high_reload={"env": EPEnvValue_high,
                "model": {
                    "fcnet_hiddens": [64, 64],
                    "fcnet_activation": "relu",
                    },
                "framework": "torch",
                "num_workers": 1,
                "horizon": 1,
                "soft_horizon": False,
                "train_batch_size": 5000,
                "lr": 8e-5,
                "lr_schedule": [[0, 8e-5], [1.5e4, 8e-5], [8.5e4, 1e-5], [9.5e4, 1e-5]],
                "entropy_coeff" : 0.02,
                "entropy_coeff_schedule" : [[0, 0.02], [1.5e4, 0.02], [8.5e4, 0.005], [9.5e4, 0.005]],
                }

    config_low={"env": EPEnvValue_low,
                    "model": {
                        "fcnet_hiddens": [256, 256, 128],
                        "fcnet_activation": "relu",
                        },
                    "framework": "torch",
                    "num_workers": 40,
                    "horizon": 1,
                    "soft_horizon": False,
                    "train_batch_size": 5000,
                    "lr": 1e-4,
                    "lr_schedule": [[0, 1e-4], [7.5e4, 1e-4], [4.25e5, 2e-5], [5e5, 2e-5]],
                    "entropy_coeff" : 0.05,
                    "entropy_coeff_schedule" : [[0, 0.05], [7.5e4, 0.05], [4.25e5, 0.008],  [5e5, 0.008]],
                    "callbacks": MaskedTupleCallback,
                    }

    config_low_reload={"env": EPEnvValue_low,
                    "model": {
                        "fcnet_hiddens": [256, 256, 128],
                        "fcnet_activation": "relu",
                        },
                    "framework": "torch",
                    "num_workers": 2,
                    "horizon": 1,
                    "soft_horizon": False,
                    "train_batch_size": 5000,
                    "lr": 1e-4,
                    "lr_schedule": [[0, 1e-4], [7.5e4, 1e-4], [4.25e5, 2e-5], [5e5, 2e-5]],
                    "entropy_coeff" : 0.05,
                    "entropy_coeff_schedule" : [[0, 0.05], [7.5e4, 0.05], [4.25e5, 0.008],  [5e5, 0.008]],
                    }

    save_path_high = path_0 + f"/{_time}/config_high.pkl"
    save_path_low = path_0 + f"/{_time}/config_low.pkl"
    save(save_path_high, config_high)
    save(save_path_low, config_low)
    custom_path = path_0 + f"/{_time}"

    ray.get(Policy_restore.update_high_env.remote(EPEnvValue_high))
    ray.get(Policy_restore.update_high_config.remote(config_high_reload))
    ray.get(Policy_restore.update_low_env.remote(EPEnvValue_low))
    ray.get(Policy_restore.update_low_config.remote(config_low_reload))

    #high trainer
    trainer_high = PPOTrainer(
        env = EPEnvValue_high,
        config = config_high,
        logger_creator=custom_log_creator(custom_path, "EP_high"),
    )
    trainer_high=set_initial_probs_tuple(trainer_high) #Reset initial distribution of high trainer

    policy_high=trainer_high.get_policy()
    weights_high = policy_high.get_weights()
    save_path_high=path_0 + f'/{_time}/High/Epoch_{0}'
    if not os.path.exists(save_path_high):
        os.makedirs(save_path_high)
    np.save(save_path_high+'/policy_weights', weights_high, allow_pickle=True) #保存
    ray.get(Policy_restore.create_trainer_high.remote(save_path_high+'/policy_weights.npy')) 


    #low trainer
    trainer_low = PPOTrainer(
            env = EPEnvValue_low,
            config = config_low,
            logger_creator=custom_log_creator(custom_path, "EP_low"),
        )
    ray.get(Policy_restore.update_if_init.remote(False))

    policy_low=trainer_low.get_policy()
    weights_low = policy_low.get_weights()
    save_path_low=path_0 + f'/{_time}/Low/Epoch_{0}'
    if not os.path.exists(save_path_low):
        os.makedirs(save_path_low)
    np.save(save_path_low+'/policy_weights', weights_low, allow_pickle=True) #保存
    ray.get(Policy_restore.create_trainer_low_00.remote(save_path_low+'/policy_weights.npy',mask_EP_g0,mask_AN_g0))
    ray.get(Policy_restore.create_trainer_low_01.remote(save_path_low+'/policy_weights.npy',mask_EP_g0,mask_AN_g1))
    ray.get(Policy_restore.create_trainer_low_02.remote(save_path_low+'/policy_weights.npy',mask_EP_g0,mask_AN_g2))
    ray.get(Policy_restore.create_trainer_low_03.remote(save_path_low+'/policy_weights.npy',mask_EP_g0,mask_AN_g3))
    ray.get(Policy_restore.create_trainer_low_10.remote(save_path_low+'/policy_weights.npy',mask_EP_g1,mask_AN_g0))
    ray.get(Policy_restore.create_trainer_low_11.remote(save_path_low+'/policy_weights.npy',mask_EP_g1,mask_AN_g1))
    ray.get(Policy_restore.create_trainer_low_12.remote(save_path_low+'/policy_weights.npy',mask_EP_g1,mask_AN_g2))
    ray.get(Policy_restore.create_trainer_low_13.remote(save_path_low+'/policy_weights.npy',mask_EP_g1,mask_AN_g3))
    ray.get(Policy_restore.create_trainer_low_20.remote(save_path_low+'/policy_weights.npy',mask_EP_g2,mask_AN_g0))
    ray.get(Policy_restore.create_trainer_low_21.remote(save_path_low+'/policy_weights.npy',mask_EP_g2,mask_AN_g1))
    ray.get(Policy_restore.create_trainer_low_22.remote(save_path_low+'/policy_weights.npy',mask_EP_g2,mask_AN_g2))
    ray.get(Policy_restore.create_trainer_low_23.remote(save_path_low+'/policy_weights.npy',mask_EP_g2,mask_AN_g3))


    policy_low = trainer_low.get_policy()
    env_low = EPEnvValue_low(config_low)
    A_high_1, A_high_2, A_low_1, A_low_2, epoxys, amines, Tg, P, tanD, SAscore_1, SAscore_2, reward_l  =  list(), list(), list(), list(), list(), list(), list(), list(), list(), list(), list(), list()
    for k in range(10000):
        obs_low = env_low.reset()
        action_low = policy_low.compute_single_action(obs_low)[0]
        obs, reward, done, info = env_low.step(action_low)
        A_high_1.append(info['high_level']['high_action'][0])
        A_high_2.append(info['high_level']['high_action'][1])
        A_low_1.append(info['low_level']['low_action'][0])
        A_low_2.append(info['low_level']['low_action'][1])
        epoxys.append(info['low_level']['select_epoxy'])
        amines.append(info['low_level']['select_amine'])
        Tg.append(np.around(env_low.Tg[0], 1))
        P.append(np.around(env_low.P[0], 2))
        tanD.append(np.around(env_low.tanD[0], 4))
        SAscore_1.append(np.around(env_low.SAscore_1[0], 2))
        SAscore_2.append(np.around(env_low.SAscore_2[0], 2))
        reward_l.append(np.around(reward, 4))
    pd.DataFrame({
        'A_high_1': A_high_1,
        'A_high_2': A_high_2,
        'A_low_1': A_low_1,
        'A_low_2': A_low_2,
        'epoxys': epoxys,
        'amines': amines,
        'Tg': Tg,
        'P': P,
        'tanD': tanD,
        'SAscore_1': SAscore_1,
        'SAscore_2': SAscore_2,
        'reward': reward_l
        }).to_csv(path_0 + f"/{_time}/generate_0.csv", index=False)

    for i in tqdm(range(1, 21)):
        print('epoch', i)
        startTime = time.time()
        ray.get(Policy_restore.update_epoch.remote(i))

        for j in tqdm(range(1, 6)):
            trainer_low.train()

            policy_low=trainer_low.get_policy()
            weights_low = policy_low.get_weights()
            save_path_low=path_0 + f'/{_time}/Low/Epoch_{i}{j}'
            if not os.path.exists(save_path_low):
                os.makedirs(save_path_low)
            np.save(save_path_low+'/policy_weights', weights_low, allow_pickle=True)

            ray.get(Policy_restore.create_trainer_low_00.remote(save_path_low+'/policy_weights.npy',mask_EP_g0,mask_AN_g0))
            ray.get(Policy_restore.create_trainer_low_01.remote(save_path_low+'/policy_weights.npy',mask_EP_g0,mask_AN_g1))
            ray.get(Policy_restore.create_trainer_low_02.remote(save_path_low+'/policy_weights.npy',mask_EP_g0,mask_AN_g2))
            ray.get(Policy_restore.create_trainer_low_03.remote(save_path_low+'/policy_weights.npy',mask_EP_g0,mask_AN_g3))
            ray.get(Policy_restore.create_trainer_low_10.remote(save_path_low+'/policy_weights.npy',mask_EP_g1,mask_AN_g0))
            ray.get(Policy_restore.create_trainer_low_11.remote(save_path_low+'/policy_weights.npy',mask_EP_g1,mask_AN_g1))
            ray.get(Policy_restore.create_trainer_low_12.remote(save_path_low+'/policy_weights.npy',mask_EP_g1,mask_AN_g2))
            ray.get(Policy_restore.create_trainer_low_13.remote(save_path_low+'/policy_weights.npy',mask_EP_g1,mask_AN_g3))
            ray.get(Policy_restore.create_trainer_low_20.remote(save_path_low+'/policy_weights.npy',mask_EP_g2,mask_AN_g0))
            ray.get(Policy_restore.create_trainer_low_21.remote(save_path_low+'/policy_weights.npy',mask_EP_g2,mask_AN_g1))
            ray.get(Policy_restore.create_trainer_low_22.remote(save_path_low+'/policy_weights.npy',mask_EP_g2,mask_AN_g2))
            ray.get(Policy_restore.create_trainer_low_23.remote(save_path_low+'/policy_weights.npy',mask_EP_g2,mask_AN_g3))

        if i % 5 == 0:
            policy_low = trainer_low.get_policy()
            env_low = EPEnvValue_low(config_low)
            A_high_1, A_high_2, A_low_1, A_low_2, epoxys, amines, Tg, P, tanD, SAscore_1, SAscore_2, reward_l  =  list(), list(), list(), list(), list(), list(), list(), list(), list(), list(), list(), list()
            for k in range(10000):
                obs_low = env_low.reset()
                action_low = policy_low.compute_single_action(obs_low)[0]
                obs, reward, done, info = env_low.step(action_low)
                A_high_1.append(info['high_level']['high_action'][0])
                A_high_2.append(info['high_level']['high_action'][1])
                A_low_1.append(info['low_level']['low_action'][0])
                A_low_2.append(info['low_level']['low_action'][1])
                epoxys.append(info['low_level']['select_epoxy'])
                amines.append(info['low_level']['select_amine'])
                Tg.append(np.around(env_low.Tg[0], 1))
                P.append(np.around(env_low.P[0], 2))
                tanD.append(np.around(env_low.tanD[0], 4))
                SAscore_1.append(np.around(env_low.SAscore_1[0], 2))
                SAscore_2.append(np.around(env_low.SAscore_2[0], 2))
                reward_l.append(np.around(reward, 4))
            pd.DataFrame({
                'A_high_1': A_high_1,
                'A_high_2': A_high_2,
                'A_low_1': A_low_1,
                'A_low_2': A_low_2,
                'epoxys': epoxys,
                'amines': amines,
                'Tg': Tg,
                'P': P,
                'tanD': tanD,
                'SAscore_1': SAscore_1,
                'SAscore_2': SAscore_2,
                'reward': reward_l
            }).to_csv(path_0 + f"/{_time}/generate_{i}.csv", index=False)


        if i!=20:
            trainer_high.train()

            policy_high=trainer_high.get_policy()
            weights_high = policy_high.get_weights()
            save_path_high=path_0 + f'/{_time}/High/Epoch_{i}'
            if not os.path.exists(save_path_high):
                os.makedirs(save_path_high)
            np.save(save_path_high+'/policy_weights', weights_high, allow_pickle=True)
            ray.get(Policy_restore.create_trainer_high.remote(save_path_high+'/policy_weights.npy')) 

        print(f'epoch_{i} has completed.')

        
        endTime = time.time()
        runTime = endTime - startTime
        log_temp = pd.DataFrame(data=np.array([i, runTime]).reshape(1, -1), columns=['Epoch', 'RunTime'])
        timeLog = timeLog.append(log_temp, ignore_index=True)
        timeLog.to_csv(path_0 + f"/{_time}/log.csv", index=False)

    ray.shutdown()