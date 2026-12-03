import yaml


def load_configuration(config_path):
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)

    required_keys = ["model_path", "conf_threshold", "class_names"]
    for key in required_keys:
        if key not in config:
            raise KeyError("Missing required config key:", key)

    return config