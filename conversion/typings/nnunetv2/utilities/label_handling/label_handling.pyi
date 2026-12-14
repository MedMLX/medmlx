"""nnU-Net v2.8.1 label-handling helper used by medmlx-convert."""

def determine_num_input_channels(
    plans_manager: object,
    configuration_or_config_manager: object,
    dataset_json: dict[str, object],
) -> int: ...
