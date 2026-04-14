import logging
import os

import h5py
import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
from robomimic import DATASET_REGISTRY, HF_REPO_ID as ROBOMIMIC_HF_REPO_ID
from robomimic.scripts.dataset_states_to_obs import extract_trajectory

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from robomimic_to_lerobot.datasets_utils import PANDA_COMMON_FEATURES

logger = logging.getLogger(__name__)

PUSH_TO_HUB = True
REPO_ID = "pzal/robosuite_lift_ph"

# Check out DATASET_REGISTRY to see what is available
TASK_NAME = "lift"
DATASET_TYPE = "ph"
TASK = "Lift the red cube."

FPS = 20
IMAGE_SIZE = 224

IMAGE_KEYS = [
    "frontview_image",
    "birdview_image",
    "agentview_image",
    "sideview_image",
    "robot0_robotview_image",
    "robot0_eye_in_hand_image",
]
STATE_KEYS = [
    "robot0_joint_pos",
    "robot0_eef_pos",
    "robot0_eef_quat_site",
    "robot0_gripper_qpos",
]
CAMERA_NAMES = [
    "frontview",
    "birdview",
    "agentview",
    "sideview",
    "robot0_robotview",
    "robot0_eye_in_hand",
]


def download_raw_dataset(task_name, dataset_type, download_dir):
    hf_filename = DATASET_REGISTRY[task_name][dataset_type]["raw"]["url"]
    fname = os.path.basename(hf_filename)
    dest_dir = os.path.join(download_dir, task_name, dataset_type)
    fpath = os.path.join(dest_dir, fname)
    if os.path.exists(fpath):
        logger.info("Dataset already exists at %s, skipping download", fpath)
        return fpath
    os.makedirs(dest_dir, exist_ok=True)
    logger.info(
        "Downloading %s from HF repo %s to %s",
        hf_filename,
        ROBOMIMIC_HF_REPO_ID,
        dest_dir,
    )
    FileUtils.download_file_from_hf(
        repo_id=ROBOMIMIC_HF_REPO_ID,
        filename=hf_filename,
        download_dir=dest_dir,
        check_overwrite=False,
    )
    return fpath


if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s %(message)s")

    # Step 1: Download
    raw_hdf5_path = download_raw_dataset(TASK_NAME, DATASET_TYPE, "robomimic_datasets")

    # Step 2: Load env metadata and validate FPS
    env_meta = FileUtils.get_env_metadata_from_dataset(raw_hdf5_path)
    control_freq = env_meta["env_kwargs"].get("control_freq")
    assert control_freq == FPS, (
        f"Dataset control_freq ({control_freq}) does not match FPS ({FPS}). "
        f"Update the FPS variable to match the dataset."
    )

    # Step 3: Create environment for data processing
    env = EnvUtils.create_env_for_data_processing(
        env_meta=env_meta,
        camera_names=CAMERA_NAMES,
        camera_height=IMAGE_SIZE,
        camera_width=IMAGE_SIZE,
        reward_shaping=False,
    )

    # Step 4: Create LeRobotDataset
    # Filter out robot0_proprio-state (robomimic's EnvRobosuite excludes it from observations)
    features_subset = {
        k: v for k, v in PANDA_COMMON_FEATURES.items() if k != "robot0_proprio-state"
    }
    features = features_subset | {
        "action": {
            "dtype": "float64",
            "shape": (7,),
            "names": ["x", "y", "z", "rx", "ry", "rz", "gripper"],
        },
        "reward": {"dtype": "float64", "shape": (1,), "names": ["reward"]},
        "done": {"dtype": "bool", "shape": (1,), "names": ["done"]},
    }
    ds = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=FPS,
        root=f"lerobot_datasets/{REPO_ID}",
        features=features,
        streaming_encoding=True,
        encoder_threads=5,
        encoder_queue_maxsize=512,
    )

    # Step 5: Convert each demo
    with h5py.File(raw_hdf5_path, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda x: int(x[5:]))

        for demo_key in tqdm(f["data"], desc="Demos"):
            demo_grp = f["data"][demo_key]
            states = demo_grp["states"][()]
            actions = demo_grp["actions"][()]

            # Build initial_state matching extract_trajectory's expected format
            model_xml = demo_grp.attrs["model_file"]
            if isinstance(model_xml, bytes):
                model_xml = model_xml.decode("utf-8")
            initial_state = {
                "model": model_xml,
                "states": states[0],  # First state only (shape: state_dim,)
            }

            traj, _ = extract_trajectory(
                env=env,
                initial_state=initial_state,
                states=states,
                actions=actions,
                actions_abs=None,
                done_mode=2,  # Done at trajectory end OR task success
            )

            traj_len = traj["actions"].shape[0]
            for t in range(traj_len):
                frame = {
                    "task": TASK,
                    "action": traj["actions"][t],
                    "reward": np.array([traj["rewards"][t]]),
                    "done": np.array([bool(traj["dones"][t])]),
                }

                for key in STATE_KEYS:
                    frame[key] = traj["obs"][key][t]

                for key in IMAGE_KEYS:
                    # robomimic already flipped them, transpose HWC to CHW and normalize
                    frame[key] = (
                        traj["obs"][key][t].transpose(2, 0, 1).astype(np.float32)
                        / 255.0
                    )

                ds.add_frame(frame)
            ds.save_episode()

    ds.finalize()
    logger.info(f"Dataset saved at {ds.root}")
    if PUSH_TO_HUB:
        ds.push_to_hub(private=True, upload_large_folder=True)
