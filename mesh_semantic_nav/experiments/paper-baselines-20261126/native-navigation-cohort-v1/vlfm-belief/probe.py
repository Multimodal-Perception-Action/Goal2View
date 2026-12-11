"""Inspect exact public policy imports and record prerequisite failures without changing defaults."""
import importlib,os,sys,json,traceback
from pathlib import Path
names = ("torch","torchvision","habitat","habitat_baselines","open3d","cv2","scipy","depth_camera_filtering","frontier_exploration.base_explorer","vlfm.policy.habitat_policies","lavis","groundingdino","mobile_sam")
for name in names:
    try:
        m = importlib.import_module(name)
        print(name, getattr(m,"__version__","OK"),getattr(m,"__file__",None),flush=True)
    except Exception as e:
        print(name,"FAILED",repr(e),flush=True)
        if name.endswith("habitat_policies"):
            traceback.print_exc()
