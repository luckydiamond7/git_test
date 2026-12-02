"""Use the original YAMLConfig interfaces with a fresh include-merge dictionary."""
import copy
from src.core import YAMLConfig, yaml_utils
from src.core._config import BaseConfig


class JointYAMLConfig(YAMLConfig):
    def __init__(self, cfg_path, **kwargs):
        BaseConfig.__init__(self)
        cfg = yaml_utils.merge_dict(yaml_utils.load_config(cfg_path, {}), kwargs)
        self.yaml_cfg = copy.deepcopy(cfg)
        for key in self.__dict__:
            if not key.startswith('_') and key in cfg:
                self.__dict__[key] = cfg[key]
