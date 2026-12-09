import sys
import importlib
import traceback
for name in sys.argv[1:]:
 try:
  m=importlib.import_module(name)
  print("READY",name,getattr(m,"__file__",""),flush=True)
 except Exception:
  traceback.print_exc()
