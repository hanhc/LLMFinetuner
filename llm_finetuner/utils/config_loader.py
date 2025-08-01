import yaml
from pathlib import Path
from typing import Dict, Any
from llm_finetuner.utils.logging import log

class AttrDict(dict):
    """
    一个允许通过属性访问的字典，例如 d.key 代替 d['key']。
    """
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = AttrDict(value)

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as e:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'") from e

    def __setattr__(self, key, value):
        self[key] = value

def load_config(config_path: str) -> AttrDict:
    """
    加载并解析YAML配置文件。

    Args:
        config_path (str): YAML配置文件的路径。

    Returns:
        AttrDict: 一个可以通过属性访问的配置字典。
    """
    log.info(f"Loading configuration from: {config_path}")
    path = Path(config_path)
    if not path.is_file():
        log.error(f"Config file not found at: {config_path}")
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    try:
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        return AttrDict(config_dict)
    except Exception as e:
        log.error(f"Error loading or parsing config file: {e}")
        raise