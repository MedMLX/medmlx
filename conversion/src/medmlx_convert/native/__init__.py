"""Source-model capture and translation to the portable MLX graph contract.

Import ``capture.convert`` in the Torch conversion environment and
``medmlx_convert.graph.runtime.Session`` in the MLX inference environment.
``medmlx_convert.graph`` owns the graph format and execution; no converter is
required for inference.
"""
