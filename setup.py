import os

from setuptools import find_packages, setup

package_name = "mono_semantic_slam"


def _walk_data(src_dir, dst_dir):
    files = []
    for root, _dirs, names in os.walk(src_dir):
        for name in names:
            files.append(
                (os.path.join(dst_dir, os.path.relpath(root, src_dir)),
                 [os.path.join(root, name)]))
    return files


setup(
    name=package_name,
    version="0.3.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", [
            "launch/structural_edge_usb.launch.py",
        ]),
        ("share/" + package_name + "/config", [
            "config/class_priors.yaml",
            "config/coco_names.yaml",
            "config/structural_edge_v8.yaml",
        ]),
    ]
    + _walk_data("config/model_cards", "share/" + package_name + "/config/model_cards")
    + _walk_data("models", "share/" + package_name + "/models"),
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="dev",
    maintainer_email="dev@example.com",
    description="USB 结构边缘 SLAM(v8): yolov8s-seg 120类 + 真实/神经深度 + IMU "
                "→ 结构扫描/结构里程计/稳定边缘地图(docs/usb_v8_structural_edge_slam_plan.md)",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "seg_backend_node = mono_semantic_slam.seg_backend_node:main",
            "structural_edge_node = mono_semantic_slam.structural_edge_node:main",
        ],
    },
)
