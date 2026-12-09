"""Single-environment inference with the published HSSD CLIP/LSTM actor."""
import hashlib
import importlib.util
from functools import partial
import os
import pickle
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/hssd_pretrained_to_hm3d_best.pth"
DIGEST = "a2767cec67cdbd53f7641a5230cfec1797fe1bbcad06f0b1d095e79b0f2db638"

def import_inference_modules():
    # The distribution initializer imports unrelated VQA/IL and distributed trainers.
    # The actor, config schemas, model and transforms are imported from the actual package.
    if "habitat_baselines" not in sys.modules:
        spec = importlib.util.find_spec("habitat_baselines")
        if spec is None: raise ImportError("Source official-run/runtime.sh first")
        package = ModuleType("habitat_baselines")
        package.__path__ = list(spec.submodule_search_locations)
        package.__spec__ = spec
        sys.modules["habitat_baselines"] = package


class ConfigUnpickler(pickle.Unpickler):
    """The missing class occurs only as OmegaConf type metadata in this checkpoint."""
    def find_class(self, module, name):
        if module == "habitat_baselines.config.default_structured_configs" and name == "HierarchicalPolicy":
            return dict
        return super().find_class(module, name)


def load_training():
    import_inference_modules()
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("HSSD checkpoint checksum mismatch")
    compat = ModuleType("hssd_config_pickle")
    for key in ("load", "loads", "dump", "dumps", "Pickler", "HIGHEST_PROTOCOL"):
        setattr(compat, key, getattr(pickle, key))
    compat.Unpickler = ConfigUnpickler
    ckpt = torch.load(WEIGHTS, map_location="cpu", pickle_module=compat)
    config = OmegaConf.create(OmegaConf.to_container(ckpt["config"], resolve=False))
    return config, ckpt["state_dict"]


class OfficialActor:
    def __init__(self, cfg, env, device):
        training, state = load_training()
        from gym import spaces
        from habitat_baselines.rl.ddppo.policy.resnet_policy import PointNavResNetPolicy
        from habitat_baselines.common.obs_transformers import get_active_obs_transforms, apply_obs_transforms_obs_space
        import clip
        self.device = torch.device(device)
        lab = training.habitat_baselines
        expected_actions = list(training.habitat.task.actions)
        if list(env.task.actions) != expected_actions:
            raise ValueError(f"Action ordering differs from the checkpoint: {list(env.task.actions)}, {expected_actions}")
        self.inputs = ("rgb", "compass", "gps", "objectgoal")
        selected = spaces.Dict({k:env.observation_space.spaces[k] for k in self.inputs})
        trained_agent = training.habitat.simulator.agents.main_agent
        current_agent = cfg.habitat.simulator.agents.main_agent
        for key in ("height", "width", "hfov", "position", "orientation"):
            if current_agent.sim_sensors.rgb_sensor[key] != trained_agent.sim_sensors.rgb_sensor[key]:
                raise ValueError(f"RGB sensor differs from training on {key}")
        if selected["rgb"].shape != (256,256,3) or selected["gps"].shape != (2,) or selected["compass"].shape != (1,):
            raise ValueError(f"Observation shape mismatch: {selected}")
        if int(selected["objectgoal"].high[0])+1 != state["actor_critic.net.obj_categories_embedding.weight"].shape[0]:
            raise ValueError("Mismatch between evaluation goal vocabulary size and trained embedding")
        self.transforms = get_active_obs_transforms(training)
        selected = apply_obs_transforms_obs_space(selected, self.transforms)
        # Point the unchanged OpenAI model loader at the verified local RN50 cache.
        cache = Path(os.environ["W"]) / "incoming"
        if not (cache/"RN50.pt").is_file():
            raise FileNotFoundError(cache/"RN50.pt")
        with patch.object(clip, "load", partial(clip.load, device=self.device, download_root=str(cache))):
            self.policy = PointNavResNetPolicy(
                observation_space=selected, action_space=spaces.Discrete(len(expected_actions)),
                hidden_size=lab.rl.ppo.hidden_size, num_recurrent_layers=lab.rl.ddppo.num_recurrent_layers,
                rnn_type=lab.rl.ddppo.rnn_type, backbone=lab.rl.ddppo.backbone, normalize_visual_inputs=True,
                force_blind_policy=lab.force_blind_policy, policy_config=lab.rl.policy, aux_loss_config=lab.rl.auxiliary_losses)
        if any(not k.startswith("actor_critic.") for k in state):
            raise ValueError("Unexpected tensors outside the release actor")
        matched = self.policy.load_state_dict({k[len("actor_critic."):]:v for k,v in state.items()},strict=True)
        assert not matched.missing_keys and not matched.unexpected_keys
        self.policy.to(self.device).eval()
        self.reset()
        print(f"HSSD checkpoint strict load: {len(state)} tensors, recurrent {tuple(self.hidden.shape)}, sampling categorical",flush=True)

    def reset(self):
        self.hidden = torch.zeros(1,self.policy.num_recurrent_layers,self.policy.recurrent_hidden_size,device=self.device)
        self.previous = torch.zeros((1,1),dtype=torch.long,device=self.device)
        self.mask = torch.zeros((1,1),dtype=torch.bool,device=self.device)

    @torch.inference_mode()
    def act(self, obs):
        from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch
        from habitat_baselines.utils.common import batch_obs
        batch = batch_obs([{k:obs[k] for k in self.inputs}], device=self.device)
        batch = apply_obs_transforms_batch(batch, self.transforms)
        data = self.policy.act(batch, self.hidden, self.previous, self.mask, deterministic=False)
        self.hidden = data.rnn_hidden_states
        self.previous.copy_(data.actions)
        self.mask.fill_(True)
        return int(data.actions.item())


if __name__ == "__main__":
    import json
    cfg, sd = load_training()
    sim = cfg.habitat.simulator
    print(json.dumps(dict(policy=OmegaConf.to_container(cfg.habitat_baselines.rl.policy),
        sensors=OmegaConf.to_container(cfg.habitat.task.lab_sensors),
        agents=OmegaConf.to_container(sim.agents),actions=list(cfg.habitat.task.actions),
        gym=OmegaConf.to_container(cfg.habitat.gym), hidden=cfg.habitat_baselines.rl.ppo.hidden_size,
        recurrent_layers=cfg.habitat_baselines.rl.ddppo.num_recurrent_layers,
        backbone=cfg.habitat_baselines.rl.ddppo.backbone, rnn=cfg.habitat_baselines.rl.ddppo.rnn_type,
        n_state_keys=len(sd), non_actor_keys=[k for k in sd if not k.startswith("actor_critic.")],
        weights={k:list(v.shape) for k,v in sd.items() if not k.startswith("actor_critic.net.visual_encoder")}),
        default=str,indent=2))
