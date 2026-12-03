# EXPO-FT for LIBERO-90 Task 1

This repository snapshot contains the EXPO-FT and OpenPI author source checkouts and Task 1 SFT, evaluation, and synchronous online RL integration as executed on the original server. Exact upstream revisions are recorded in UPSTREAM_VERSIONS.txt. Source changes are included directly in both trees.

The runtime scripts currently use absolute paths under /root/disk/Residual-RL/EXPO-FT-libero90-task1 and the existing simulator environment under /root/host/sdg. Adjust paths for another machine. Install the EXPO-FT/OpenPI dependencies from expo-ft/pyproject.toml and uv.lock and use a separate compatible LIBERO simulator environment.

The raw HDF5 demonstration file, SFT checkpoints, rollout replay data, and Python environments are intentionally not included. The task uses the source dataset revision f13aa24a3da8c43c7225569f28c562979fa0e35a and the task HDF5 SHA256 a2c70d561c0a4e88528a97e8fe2d402add7e5d17a225cc7c877f883431c764ce. Obtain the pi05_base weights from gs://openpi-assets/checkpoints/pi05_base. Normalization statistics for the task are in assets/.

train_sft.sh launches JAX SFT. train_online_task1.sh and run_online_task1_sim.sh launch the synchronous learner and simulator client. They use the SFT 26000 checkpoint and 10 expert demos. The LIBERO camera images are rotated 180 degrees once, and expert observation[t] is paired with action[t+1]. Evaluation scripts are in evaluation/. The saved online transitions and checkpoints are not included.
