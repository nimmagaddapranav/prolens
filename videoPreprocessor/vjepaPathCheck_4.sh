# Find the actual source
find /home/ubuntu/vjepa2 -name "vision_transformer.py" -o -name "vit.py" 2>/dev/null | head -5

# Find models directory
find /home/ubuntu/vjepa2 -type d -name "models" 2>/dev/null | head -5

# Where was the earlier ls showing models/hub/etc?
ls /home/ubuntu/vjepa2/src/

# Check the encoder shape
python3 -c "
import torch
ckpt = torch.load('/home/ubuntu/vjepa2/checkpoints/vitl.pt', map_location='cpu', weights_only=False)
enc = ckpt['encoder']
print('Encoder keys (first 10):')
for i, k in enumerate(enc.keys()):
    print(f'  {k}: {enc[k].shape}')
    if i >= 10: break
print(f'Total keys: {len(enc)}')
"
