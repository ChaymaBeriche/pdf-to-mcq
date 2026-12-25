"""Make Hugging Face libraries load models from the local cache only, never from the network.

Importing this module sets the variables, once, unless already set (so ``HF_HUB_OFFLINE=0``
still allows a download). It must run before ``transformers``, ``sentence_transformers`` or
``huggingface_hub`` is first imported, since they read the variables at import time:
``mcqgen.pipeline`` imports it before anything else.
"""

import os

OFFLINE_VARIABLES = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}

for _name, _value in OFFLINE_VARIABLES.items():
    os.environ.setdefault(_name, _value)
