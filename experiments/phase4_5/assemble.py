"""Assemble final deliverables after all per-pool tables and the GPU release check."""
import os,sys,subprocess
from paths import CODE,ROOT
STEPS=('coverage','contrasts','item_bootstrap','repeated_inputs','accounting','protocol','figures','checks','file_inventory','report','final_validate')
if __name__=='__main__':
    for name in STEPS:
        print(name,flush=True)
        subprocess.run([sys.executable,'-B',CODE/(name+'.py')],cwd=ROOT,check=True)
