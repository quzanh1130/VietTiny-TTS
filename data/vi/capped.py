"""Run a training script with a hard cap on GPU memory: capped.py <GB> script.py args..."""
import runpy, sys
import torch

gb = float(sys.argv[1])
torch.cuda.set_per_process_memory_fraction(gb / (torch.cuda.get_device_properties(0).total_memory / 2**30))
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
