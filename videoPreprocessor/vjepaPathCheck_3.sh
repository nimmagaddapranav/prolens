# 1. What's inside the models directory
ls -la /home/ubuntu/vjepa2/vjepa2/models/

# 2. All python files in vjepa2 package
find /home/ubuntu/vjepa2/vjepa2 -name "*.py" | head -20

# 3. Try importing the package
python3 -c "
try:
    import vjepa2
    print('vjepa2 imported OK')
    print(dir(vjepa2))
except Exception as e:
    print('Import error:', e)
"

# 4. Look at what's in the models folder
python3 -c "
try:
    from vjepa2 import models
    print('models imported OK')
    print(dir(models))
except Exception as e:
    print('Error:', e)
"

# 5. Check the encoder weight file structure
python3 -c "
import torch
ckpt = torch.load('/home/ubuntu/vjepa2/checkpoints/vitl.pt', map_location='cpu')
if isinstance(ckpt, dict):
    print('Keys:', list(ckpt.keys())[:20])
    for k in ckpt.keys():
        v = ckpt[k]
        if hasattr(v, 'shape'):
            print(f'  {k}: {v.shape}')
            break
else:
    print('Type:', type(ckpt))
"
