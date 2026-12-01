import sys

import gamma_v3_custom_env

sys.modules["custom_env"] = gamma_v3_custom_env

import gamma_v3_dataset
import gamma_v3_evaluation

sys.modules["custom_dataset"] = gamma_v3_dataset
sys.modules["evaluation"] = gamma_v3_evaluation

from train_td3bc_machine import main


if __name__ == "__main__":
    main()
