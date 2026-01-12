import yaml
import os

class ConfigParser:
    def __init__(self, config_path):
        self.config = self._load_config(config_path)

    def _load_config(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, 'r') as f:
            return yaml.safe_load(f)

    def get(self, key, default=None):
        return self.config.get(key, default)

    def merge(self, other_config_dict):
        """用字典覆盖当前配置 (通常用于命令行参数覆盖配置文件)"""
        self.config.update(other_config_dict)

    def __getitem__(self, key):
        return self.config[key]

if __name__ == "__main__":
    # 创建一个伪造的 yaml 用于测试
    with open("test_config.yaml", "w") as f:
        f.write("lr: 0.01\nepochs: 10")
    
    parser = ConfigParser("test_config.yaml")
    print(f"LR: {parser['lr']}")
    parser.merge({'lr': 0.02})
    print(f"Updated LR: {parser['lr']}")
    
    os.remove("test_config.yaml")