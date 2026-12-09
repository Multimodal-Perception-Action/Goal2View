from lavis.models import load_model_and_preprocess
from lavis.models.blip2_models.blip2_image_text_matching import Blip2ITM
from lavis.common.registry import registry
assert registry.get_model_class("blip2_image_text_matching") is Blip2ITM
print("native LAVIS BLIP2 ITM registered",flush=True)
