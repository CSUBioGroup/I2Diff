"""Configuration merging used by the training entry point."""

from argparse import Namespace
import warnings


def merge_args_and_yaml(args, config_dict, cli_overrides=None):
    """Merge YAML values without hiding explicitly provided CLI arguments."""
    arg_dict = args.__dict__
    cli_overrides = set() if cli_overrides is None else set(cli_overrides)
    for key, value in config_dict.items():
        if key in cli_overrides:
            continue
        if key in arg_dict:
            warnings.warn(
                f"Argument '{key}' (value: {arg_dict[key]}) will be "
                f"overwritten with {value} from the config file.")
        arg_dict[key] = Namespace(**value) if isinstance(value, dict) else value
    return args


def merge_configs(config, resume_config, protected_keys=None):
    """Merge checkpoint hyperparameters while preserving selected YAML keys."""
    protected_keys = set(protected_keys or ())
    for key, value in resume_config.items():
        if key in protected_keys:
            continue
        if isinstance(value, Namespace):
            value = vars(value)
        if key in config and config[key] != value:
            warnings.warn(
                f"Config parameter '{key}' (value: {config[key]}) will be "
                f"overwritten with {value} from the checkpoint.")
        config[key] = value
    return config
