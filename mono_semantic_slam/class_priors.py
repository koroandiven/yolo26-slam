"""类别先验(P1): building / dynamic / movable 三类, 按类别名匹配。

先验表 config/class_priors.yaml 只列 building 与 dynamic 两类名字, 其余一律
movable。名字与 seg 模型的类别表(classes yaml)一致即可, 换模型(yolo26
COCO80 / yolov8s 120 类)同一表通用——不存在的名字静默跳过。
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import yaml

from mono_semantic_slam.seg_infer import load_class_names

PRIOR_BUILDING = "building"
PRIOR_DYNAMIC = "dynamic"
PRIOR_MOVABLE = "movable"


def load_priors(path: str) -> Dict[str, str]:
    """读取先验表 -> {class_name: prior}。文件缺失/为空返回 {}。"""
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except OSError:
        return {}
    priors: Dict[str, str] = {}
    for name in data.get("building") or []:
        priors[str(name)] = PRIOR_BUILDING
    for name in data.get("dynamic") or []:
        priors[str(name)] = PRIOR_DYNAMIC
    return priors


def prior_of(priors: Dict[str, str], class_name: str) -> str:
    return priors.get(str(class_name), PRIOR_MOVABLE)


def class_ids_by_prior(priors: Dict[str, str], classes: Sequence[str],
                       prior: str) -> Tuple[int, ...]:
    """类别表中先验为 prior 的 class_id 升序元组。"""
    return tuple(i for i, name in enumerate(classes) if priors.get(name) == prior)


def resolve_names_file(default_share_relative: str) -> str:
    """空串 -> 本包 share 下的默认先验/类别表路径。"""
    from ament_index_python.packages import get_package_share_directory

    return get_package_share_directory("mono_semantic_slam") + "/" + default_share_relative


def load_names(path: Optional[str]) -> Tuple[str, ...]:
    """读类别表; 路径为空/读失败返回空元组(调用方走 fallback)。"""
    if not path:
        return ()
    try:
        return load_class_names(path)
    except Exception:
        return ()
