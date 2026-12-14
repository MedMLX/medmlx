"""nnU-Net v2.8.1 predictor surface used by medmlx-convert."""

import torch

class ConfigurationManager:
    patch_size: list[int] | tuple[int, ...]

class nnUNetPredictor:
    plans_manager: object
    configuration_manager: ConfigurationManager
    dataset_json: dict[str, object]
    network: torch.nn.Module
    def __init__(
        self,
        tile_step_size: float = 0.5,
        use_gaussian: bool = True,
        use_mirroring: bool = True,
        perform_everything_on_device: bool = True,
        device: torch.device = ...,
        verbose: bool = False,
        verbose_preprocessing: bool = False,
        allow_tqdm: bool = True,
    ) -> None: ...
    def initialize_from_trained_model_folder(
        self,
        model_training_output_dir: str,
        use_folds: tuple[int | str, ...] | None,
        checkpoint_name: str = "checkpoint_final.pth",
    ) -> None: ...
