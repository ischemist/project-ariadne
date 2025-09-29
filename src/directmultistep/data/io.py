from importlib import resources

import yaml
from pydantic import ValidationError

from directmultistep.configs import VocabConfig
from directmultistep.exceptions import ConfigurationError


def load_vocab_config(version: str) -> VocabConfig:
    """
    loads and validates a vocabulary configuration file bundled with the package.
    """
    resource_path = f"{version}_vocab.yaml"
    try:
        with resources.files("directmultistep.assets.vocabulary").joinpath(resource_path).open("r") as f:
            raw_config = yaml.safe_load(f)
            # here is the magic: parse the raw dict into our validated pydantic model
            return VocabConfig.model_validate(raw_config)

    except FileNotFoundError as e:
        raise ConfigurationError(f"vocab config '{resource_path}' not found.") from e
    except ValidationError as e:
        # pydantic raises a ValidationError with beautiful, human-readable error messages
        raise ConfigurationError(f"vocab config '{resource_path}' is invalid:\n{e}") from e


if __name__ == "__main__":
    print(load_vocab_config("v1_dms"))
